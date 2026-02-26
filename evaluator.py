from typing import NamedTuple, List, Any, Optional, Dict
from dataclasses import dataclass
import os
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import numpy as np
from matplotlib import pyplot as plt

from schedulers import Scheduler, LRSchedule
from model import Prober, build_mlp
from configs import ConfigBase

from dataset import WallDataset
from normalizer import Normalizer


@dataclass
class ProbingConfig(ConfigBase):
    probe_targets: str = "locations"
    lr: float = 0.0002
    epochs: int = 20
    schedule: LRSchedule = LRSchedule.Cosine
    sample_timesteps: int = 30
    prober_arch: str = "256"


class ProbeResult(NamedTuple):
    model: torch.nn.Module
    average_eval_loss: float
    eval_losses_per_step: List[float]
    plots: List[Any]


default_config = ProbingConfig()


def location_losses(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    assert pred.shape == target.shape
    mse = (pred - target).pow(2).mean(dim=0)
    return mse


class ProbingEvaluator:
    def __init__(
        self,
        device: "cuda",
        model: torch.nn.Module,
        probe_train_ds,
        probe_val_ds: dict,
        config: ProbingConfig = default_config,
        quick_debug: bool = False,
    ):
        self.device = device
        self.config = config

        self.model = model
        self.model.eval()

        self.quick_debug = quick_debug

        self.ds = probe_train_ds
        self.val_ds = probe_val_ds

        self.normalizer = Normalizer()

    def train_pred_prober(self):
        """
        Probes whether the predicted embeddings capture the future locations
        """
        repr_dim = self.model.repr_dim
        dataset = self.ds
        model = self.model

        config = self.config
        epochs = config.epochs

        if self.quick_debug:
            epochs = 1
        test_batch = next(iter(dataset))

        prober_output_shape = getattr(test_batch, "locations")[0, 0].shape
        prober = Prober(
            repr_dim,
            config.prober_arch,
            output_shape=prober_output_shape,
        ).to(self.device)

        all_parameters = []
        all_parameters += list(prober.parameters())

        optimizer_pred_prober = torch.optim.Adam(all_parameters, config.lr)

        step = 0

        batch_size = dataset.batch_size
        batch_steps = None

        scheduler = Scheduler(
            schedule=self.config.schedule,
            base_lr=config.lr,
            data_loader=dataset,
            epochs=epochs,
            optimizer=optimizer_pred_prober,
            batch_steps=batch_steps,
            batch_size=batch_size,
        )

        for epoch in tqdm(range(epochs), desc=f"Probe prediction epochs"):
            for batch in tqdm(dataset, desc="Probe prediction step"):
                ################################################################################
                # Forward pass through model
                init_states = batch.states[:, 0:1].to(self.device, non_blocking=True)
                actions = batch.actions.to(self.device, non_blocking=True)
                pred_encs = model(states=init_states, actions=actions)
                pred_encs = pred_encs.transpose(0, 1)  # BS, T, D --> T, BS, D
                ################################################################################

                pred_encs = pred_encs.detach()

                n_steps = pred_encs.shape[0]
                bs = pred_encs.shape[1]

                target = batch.locations.to(self.device, non_blocking=True)
                target = self.normalizer.normalize_location(target)

                if (
                    config.sample_timesteps is not None
                    and config.sample_timesteps < n_steps
                ):
                    # Vectorized random timestep sampling: use argsort on random
                    # values instead of per-sample torch.randperm loop
                    indices = torch.rand(bs, n_steps, device=pred_encs.device).argsort(dim=1)[
                        :, : config.sample_timesteps
                    ]  # (bs, sample_timesteps)
                    batch_idx = torch.arange(bs, device=pred_encs.device).unsqueeze(1)

                    # (bs, sample_timesteps, D) → (sample_timesteps, bs, D)
                    pred_encs = pred_encs.permute(1, 0, 2)[batch_idx, indices].permute(1, 0, 2)
                    target = target[batch_idx, indices]

                # Batched prober forward: reshape (T, BS, D) → (T*BS, D), run once
                T, BS, D = pred_encs.shape
                pred_locs = prober(pred_encs.reshape(T * BS, D)).reshape(T, BS, -1).transpose(0, 1)

                loss = location_losses(pred_locs, target).mean()

                if step % 100 == 0:
                    print(f"normalized pred locations loss {loss.item()}")

                optimizer_pred_prober.zero_grad(set_to_none=True)
                loss.backward()
                optimizer_pred_prober.step()

                lr = scheduler.adjust_learning_rate(step)

                step += 1

                if self.quick_debug and step > 2:
                    break

        return prober

    @torch.no_grad()
    def evaluate_all(
        self,
        prober,
    ):
        """
        Evaluates on all the different validation datasets
        """
        avg_losses = {}

        for prefix, val_ds in self.val_ds.items():
            avg_losses[prefix] = self.evaluate_pred_prober(
                prober=prober,
                val_ds=val_ds,
                prefix=prefix,
            )

        return avg_losses

    @torch.no_grad()
    def evaluate_pred_prober(
        self,
        prober,
        val_ds,
        prefix="",
    ):
        quick_debug = self.quick_debug
        config = self.config

        model = self.model
        probing_losses = []
        prober.eval()

        for idx, batch in enumerate(tqdm(val_ds, desc="Eval probe pred")):
            ################################################################################
            # Forward pass through model
            init_states = batch.states[:, 0:1].to(self.device, non_blocking=True)
            actions = batch.actions.to(self.device, non_blocking=True)
            pred_encs = model(states=init_states, actions=actions)
            pred_encs = pred_encs.transpose(0, 1)  # BS, T, D --> T, BS, D
            ################################################################################

            target = batch.locations.to(self.device, non_blocking=True)
            target = self.normalizer.normalize_location(target)

            # Batched prober forward: reshape (T, BS, D) → (T*BS, D), run once
            T, BS, D = pred_encs.shape
            pred_locs = prober(pred_encs.reshape(T * BS, D)).reshape(T, BS, -1).transpose(0, 1)

            losses = location_losses(pred_locs, target)
            probing_losses.append(losses.cpu())

        losses_t = torch.stack(probing_losses, dim=0).mean(dim=0)
        losses_t = self.normalizer.unnormalize_mse(losses_t)

        losses_t = losses_t.mean(dim=-1)
        average_eval_loss = losses_t.mean().item()

        return average_eval_loss
