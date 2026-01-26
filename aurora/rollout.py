"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from typing import Generator, List

import torch

from aurora.batch import Batch
from aurora.model.aurora import Aurora

__all__ = ["rollout", "ensemble_rollout"]


def rollout(model: Aurora, batch: Batch, steps: int) -> Generator[Batch, None, None]:
    """Perform a roll-out to make long-term predictions.

    Args:
        model (:class:`aurora.model.aurora.Aurora`): The model to roll out.
        batch (:class:`aurora.batch.Batch`): The batch to start the roll-out from.
        steps (int): The number of roll-out steps.

    Yields:
        :class:`aurora.batch.Batch`: The prediction after every step.
    """
    # We will need to concatenate data, so ensure that everything is already of the right form.
    batch = model.batch_transform_hook(batch)  # This might modify the available variables.
    # Use an arbitary parameter of the model to derive the data type and device.
    p: torch.nn.Parameter = next(model.parameters())
    batch = batch.type(p.dtype)
    batch = batch.crop(model.patch_size)
    batch = batch.to(p.device)

    for _ in range(steps):
        pred: Batch = model.forward(batch)

        yield pred

        # Add the appropriate history so the model can be run on the prediction.
        batch = dataclasses.replace(
            pred,
            surf_vars={
                k: torch.cat([batch.surf_vars[k][:, 1:], v], dim=1)
                for k, v in pred.surf_vars.items()
            },
            atmos_vars={
            print(f"DEBUG: cat {k} shapes: {batch.surf_vars[k][:, 1:].shape} and {v.shape}")
            # print(f"DEBUG: cat {k} shapes: {batch.surf_vars[k][:, 1:].shape} and {v.shape}")
                k: torch.cat([batch.atmos_vars[k][:, 1:], v], dim=1)
                for k, v in pred.atmos_vars.items()
            },
        )


def ensemble_rollout(
    model: Aurora,
    batch: Batch,
    steps: int,
    n: int = 5,
    noise_std: float = 0.01,
) -> Generator[List[Batch], None, None]:
    """Perform an ensemble roll-out to estimate forecast uncertainty.

    Args:
        model (:class:`aurora.model.aurora.Aurora`): The model to roll out.
        batch (:class:`aurora.batch.Batch`): The batch to start the roll-out from.
        steps (int): The number of roll-out steps.
        n (int, optional): Number of ensemble members. Defaults to 5.
        noise_std (float, optional): Standard deviation of Gaussian noise added to the
            initial condition for each ensemble member. Defaults to 0.01.

    Yields:
        list[:class:`aurora.batch.Batch`]: The predictions of all ensemble members after every step.
    """
    # Initialize ensemble members with slight noise.
    members = []
    for _ in range(n):
        # Deep copy batch by creating a new one with noisy data.
        noisy_surf = {
            k: v + torch.randn_like(v) * noise_std for k, v in batch.surf_vars.items()
        }
        noisy_atmos = {
            k: v + torch.randn_like(v) * noise_std for k, v in batch.atmos_vars.items()
        }
        member_batch = Batch(
            surf_vars=noisy_surf,
            static_vars=batch.static_vars,
            atmos_vars=noisy_atmos,
            metadata=batch.metadata,
        )
        members.append(rollout(model, member_batch, steps))

    for _ in range(steps):
        yield [next(m) for m in members]
