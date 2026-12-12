# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One prepared PCIe channel for the serialized Qwen-Image-Edit denoising graphs."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch

from .recipe import PACKED_LATENT_DIM, PATCH_STRIDE


def _declare(runtime, session, coordinator, source, output):
    from b12x.comm import pcie
    from b12x.preparation import CollectiveRequirement, PreparedCall

    # One head per rank per patch. Rank-major order preserves contiguous [1, patches, 64] views.
    query = pcie.query_from_runtime(
        runtime,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": source, "out": output, "rank_major_out": True},
    )
    plan = pcie.plan(query, runtime=runtime)
    name = f"cfg_predictions_p{source.shape[0]}"
    request = plan.request(
        name=name,
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(local_input=source, out=output), output=output, owners=(runtime,)
        ),
        collective=CollectiveRequirement(key=name, ranks=coordinator.ranks),
    )
    session.declare((request,), coordinator=coordinator)
    return plan


class PredictionGather:
    """Bind all canvas sizes before warmup and retain the transport until native drain."""

    def __init__(self, config, group, storage, owners: ExitStack):
        from b12x.comm.pcie import DcpAllToAll
        from ignition.preparation.collectives import CollectivePreparation
        from ignition.preparation.tuning import RecordedPreparationSession

        self.coordinator = CollectivePreparation(group)
        if self.coordinator.spans_hosts:
            raise ValueError("CFG prediction exchange requires two local GPUs")
        device = torch.device("cuda", config.device)
        sizes = sorted({r.area // PATCH_STRIDE**2 for r in config.parameters.resolutions.parsed()})
        self.runtime = DcpAllToAll.from_exchange_group(
            exchange_group=group,
            device=device,
            max_batch_size=sizes[-1],
            total_heads=2,
            head_dim=PACKED_LATENT_DIM,
            stream_affine=False,
            ipc=None if storage is None else storage.peer_storage,
        )
        owners.callback(self.runtime.close)
        self.session = owners.enter_context(RecordedPreparationSession(
            device=device,
            checkpoint=config.revision,
            workload_schema="qwen_image_edit_cfg",
            numerical_policy="bf16",
            coordinator=self.coordinator,
            benchmark_storage=storage,
            headroom_bytes=config.headroom_bytes,
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
        ))
        source = torch.zeros((sizes[-1], 1, PACKED_LATENT_DIM), dtype=torch.bfloat16, device=device)
        output = source.new_empty((sizes[-1], 2, PACKED_LATENT_DIM))
        self.plans = {
            n: _declare(self.runtime, self.session, self.coordinator, source[:n], output[:n]) for n in sizes
        }
        self.session.tune()

    def __call__(self, prediction: torch.Tensor) -> torch.Tensor:
        patches = prediction.shape[1]
        source = prediction.view(patches, 1, PACKED_LATENT_DIM)
        output = prediction.new_empty((patches, 2, PACKED_LATENT_DIM))
        self.runtime.all_gather_heads(source, out=output, plan=self.plans[patches])
        return output.view(2, patches, PACKED_LATENT_DIM)

    def barrier(self, name: str) -> None:
        self.coordinator.barrier(name, self.coordinator.ranks)

    @contextmanager
    def capture(self, name: str):
        from b12x._lib.utils.device import track_capture_min_compute_sms

        self.barrier(f"capture {name}")
        with self.session.capture(), track_capture_min_compute_sms() as tracker:
            yield tracker
