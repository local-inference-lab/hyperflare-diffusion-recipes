# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-ordered prediction and sampling exchange for serialized Cosmos3-Super graphs."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .recipe import PATCH_LATENT_DIM


@dataclass(frozen=True)
class CFGBranch:
    """Rank zero predicts with the prompt, rank one with the unconditional prefix."""

    rank: int
    gather: Callable[[torch.Tensor], torch.Tensor]

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank not in (0, 1):
            raise ValueError("CFG branch rank must be 0 or 1")

    def broadcast_sample(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Commit rank zero's token, validity, maximum and probability mass on both replicas."""
        # One patch holds all four rows of sampling results. Treat BF16 lanes as bytes,
        # not numbers, so integer decisions and FP32 bit patterns survive the exchange.
        packet = tensors[0].new_zeros((1, 1, PATCH_LATENT_DIM), dtype=torch.bfloat16)
        fields = [t.view(torch.uint8).view(-1) for t in tensors]
        offsets = [t.numel() for t in fields]
        size = sum(offsets)
        payload = packet.view(torch.uint8).view(-1)[:size]
        torch.cat(fields, out=payload)
        root = self.gather(packet)[0].view(torch.uint8).view(-1)[:size]
        for field, value in zip(fields, root.split(offsets), strict=True):
            field.copy_(value)


class PredictionGather:
    """One peer channel shared by the text graphs and every denoising bucket."""

    def __init__(self, group, device, storage, max_patches):
        from b12x.comm.pcie import DcpAllToAll
        from ignition.preparation.collectives import CollectivePreparation

        self.coordinator = CollectivePreparation(group)
        if self.coordinator.spans_hosts:
            raise ValueError("Cosmos3-Super CFG requires two local GPUs")
        self.runtime = DcpAllToAll.from_exchange_group(
            exchange_group=group,
            device=device,
            max_batch_size=max_patches,
            total_heads=2,
            head_dim=PATCH_LATENT_DIM,
            stream_affine=False,
            ipc=None if storage is None else storage.peer_storage,
        )

    def declare(self, session, patch_counts):
        sizes = sorted({1, *patch_counts})
        source = torch.zeros((sizes[-1], 1, PATCH_LATENT_DIM), dtype=torch.bfloat16, device=self.runtime.device)
        output = source.new_empty((sizes[-1], 2, PATCH_LATENT_DIM))
        self.plans = {n: self._plan(session, source[:n], output[:n]) for n in sizes}

    def _plan(self, session, source, output):
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall

        query = pcie.query_from_runtime(
            self.runtime,
            surface="DcpAllToAll.all_gather_heads",
            call={"local_input": source, "out": output, "rank_major_out": True},
        )
        plan = pcie.plan(query, runtime=self.runtime)
        name = f"cosmos3_gather_p{source.shape[0]}"
        request = plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(local_input=source, out=output), output=output, owners=(self.runtime,)
            ),
            collective=CollectiveRequirement(key=name, ranks=self.coordinator.ranks),
        )
        session.declare((request,), coordinator=self.coordinator)
        return plan

    def __call__(self, prediction: torch.Tensor) -> torch.Tensor:
        patches = prediction.shape[1]
        source = prediction.view(patches, 1, PATCH_LATENT_DIM)
        output = prediction.new_empty((patches, 2, PATCH_LATENT_DIM))
        self.runtime.all_gather_heads(source, out=output, plan=self.plans[patches])
        return output.view(2, patches, PATCH_LATENT_DIM)
