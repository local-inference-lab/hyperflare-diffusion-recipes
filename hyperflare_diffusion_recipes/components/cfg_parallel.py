# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-ordered BF16 prediction exchange for two local CFG branches."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
import torch.distributed as dist


class PredictionGather:
    """Share a PCIe channel across serialized denoise graphs of different sizes."""

    def __init__(self, config, group, storage, owners: ExitStack, *, sizes: set[int], patch_dim: int):
        from b12x.comm.pcie import DcpAllToAll
        from ignition.preparation.collectives import CollectivePreparation
        from ignition.preparation.tuning import RecordedPreparationSession

        self.coordinator = CollectivePreparation(group)
        if self.coordinator.spans_hosts or len(self.coordinator.ranks) != 2:
            raise ValueError("CFG prediction exchange requires two local GPUs")
        self.rank = dist.get_rank(group)
        device = torch.device("cuda", config.device)
        capacity = max(sizes)
        self.runtime = DcpAllToAll.from_exchange_group(
            exchange_group=group,
            device=device,
            max_batch_size=capacity,
            total_heads=2,
            head_dim=patch_dim,
            stream_affine=False,
            ipc=None if storage is None else storage.peer_storage,
        )
        owners.callback(self.runtime.close)
        self.session = owners.enter_context(RecordedPreparationSession(
            device=device,
            checkpoint=config.revision,
            workload_schema="cfg_prediction_gather",
            numerical_policy="bf16",
            coordinator=self.coordinator,
            benchmark_storage=storage,
            headroom_bytes=config.headroom_bytes,
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
        ))
        source = torch.zeros((capacity, 1, patch_dim), dtype=torch.bfloat16, device=device)
        output = source.new_empty((capacity, 2, patch_dim))
        self.plans = {n: self._declare(source[:n], output[:n]) for n in sorted(sizes)}
        self.session.tune()

    def _declare(self, source, output):
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall

        query = pcie.query_from_runtime(
            self.runtime,
            surface="DcpAllToAll.all_gather_heads",
            call={"local_input": source, "out": output, "rank_major_out": True},
        )
        plan = pcie.plan(query, runtime=self.runtime)
        name = f"cfg_predictions_p{source.shape[0]}"
        request = plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(local_input=source, out=output), output=output, owners=(self.runtime,)
            ),
            collective=CollectiveRequirement(key=name, ranks=self.coordinator.ranks),
        )
        self.session.declare((request,), coordinator=self.coordinator)
        return plan

    def __call__(self, prediction: torch.Tensor) -> torch.Tensor:
        # Each patch contributes one head. Rank-major storage keeps both predictions contiguous.
        _, patches, channels = prediction.shape
        source = prediction.view(patches, 1, channels)
        output = prediction.new_empty((patches, 2, channels))
        self.runtime.all_gather_heads(source, out=output, plan=self.plans[patches])
        return output.view(2, patches, channels)

    def barrier(self, name: str) -> None:
        self.coordinator.barrier(name, self.coordinator.ranks)

    @contextmanager
    def capture(self, name: str):
        from b12x._lib.utils.device import track_capture_min_compute_sms

        self.barrier(f"capture {name}")
        with self.session.capture(), track_capture_min_compute_sms() as tracker:
            yield tracker
