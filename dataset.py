from typing import NamedTuple, Optional
import torch
import numpy as np


class WallSample(NamedTuple):
    states: torch.Tensor
    locations: torch.Tensor
    actions: torch.Tensor


class WallDataset:
    def __init__(
        self,
        data_path,
        probing=False,
        device="cuda",
    ):
        self.device = device
        # Use memory mapping for all arrays to reduce memory footprint
        self.states = np.load(f"{data_path}/states.npy", mmap_mode="r")
        self.actions = np.load(f"{data_path}/actions.npy", mmap_mode="r")

        if probing:
            self.locations = np.load(f"{data_path}/locations.npy", mmap_mode="r")
        else:
            self.locations = None

    def __len__(self):
        return len(self.states)

    def __getitem__(self, i):
        # Keep data on CPU; batch transfer to GPU happens after DataLoader collation
        # via pin_memory + .to(device) at the call site. This avoids many tiny
        # per-item CUDA transfers and enables num_workers > 0.
        states = torch.from_numpy(np.array(self.states[i])).float()
        actions = torch.from_numpy(np.array(self.actions[i])).float()

        if self.locations is not None:
            locations = torch.from_numpy(np.array(self.locations[i])).float()
        else:
            locations = torch.empty(0)

        return WallSample(states=states, locations=locations, actions=actions)


def create_wall_dataloader(
    data_path,
    probing=False,
    device="cuda",
    batch_size=64,
    train=True,
    num_workers=4,
):
    ds = WallDataset(
        data_path=data_path,
        probing=probing,
        device=device,
    )

    # pin_memory=True enables fast async CPU→GPU transfer when combined with
    # .to(device, non_blocking=True) at the call site. num_workers > 0
    # parallelizes data loading across subprocesses.
    use_cuda = device != "cpu" and str(device) != "cpu"
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size,
        shuffle=train,
        drop_last=True,
        pin_memory=use_cuda,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    return loader
