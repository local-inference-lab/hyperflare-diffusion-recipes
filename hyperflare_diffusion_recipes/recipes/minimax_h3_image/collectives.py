# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 reductions shared by the serialized MiniMax denoise graphs."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MINIMAX_H3_MODALITY_NUM,
)


def reduction_rows(transformer, resolutions, text_tokens: int) -> tuple[int, ...]:
    """Express every row-parallel output as a matrix of residual-width rows."""
    rows = {text_tokens + spec.patch_tokens for spec in resolutions}
    if transformer.token_refiner.refiner_blocks:
        rows.add(text_tokens)
    # One shared timestep, with six AdaLN vectors per modality.
    rows.add(6 * MINIMAX_H3_MODALITY_NUM)
    return tuple(sorted(rows))


def _declare(runtime, session, coordinator, source, output):
    from b12x.comm import pcie
    from b12x.preparation import CollectiveRequirement, PreparedCall

    if coordinator.spans_hosts:
        from ignition.components import roce

        query = roce.query_from_runtime(
            runtime, surface="AllReduce.all_reduce", call={"dtypes": ("bfloat16",)},
            topology="roce_rdma", peer_hosts=coordinator.hosts,
        )
        plan = roce.plan(query, runtime=runtime)

        def prepare(state):
            return PreparedCall(run=lambda: state.all_reduce(source, out=output), output=output, owners=(runtime,))
    else:
        plan = runtime.plan(source, out=output)

        def prepare(state):
            if state.query.surface == "PCIeTwoShotBF16.all_reduce":
                return pcie.twoshot_prepared_call(state, payload=source, out=output)
            state.bind_input(source)
            return PreparedCall(run=lambda: state.run_plain(source, output), output=output, owners=(runtime,))

    name = f"denoise_reduce_{source.shape[0]}x{source.shape[1]}"
    request = plan.request(
        name=name, prepare_call=prepare, collective=CollectiveRequirement(key=name, ranks=coordinator.ranks)
    )
    session.declare((request,), coordinator=coordinator)
    return plan


class DenoiseReductions:
    """Own the transport and tuned plans until PreparedModel drains its graphs."""

    def __init__(self, transformer, resolutions, text_tokens):
        self.width = transformer.config.hidden_size
        self.rows = reduction_rows(transformer, resolutions, text_tokens)
        if self.width % 8:
            raise ValueError("MiniMax-H3-Image BF16 reductions require 16-byte row alignment")

    def all_reduce(self, partial: torch.Tensor) -> torch.Tensor:
        source = partial.view(-1, self.width)
        output = torch.empty_like(source)
        self.runtime.all_reduce(source, out=output, plan=self.plans[source.shape[0]])
        return output.view_as(partial)

    def _prepare(self, owners, config, group, device, core_storage):
        from b12x.comm.pcie import AllReduce
        from ignition.preparation.collectives import (
            CollectivePreparation,
            create_roce_runtime,
        )
        from ignition.preparation.tuning import RecordedPreparationSession

        coordinator = CollectivePreparation(group)
        if coordinator.spans_hosts:
            self.runtime = create_roce_runtime(
                group, device, max_tokens=self.rows[0], pipe_tokens=self.rows[-1], hidden_size=self.width,
                gather_bytes=16, core_storage=core_storage, ring=config.roce_ring, ring_open=config.roce_chain,
            )
        else:
            capacity = self.rows[-1] * self.width * torch.bfloat16.itemsize
            self.runtime = AllReduce.from_exchange_group(
                exchange_group=group, device=device, single_channel=True, max_size=capacity,
                eager_buffer_bytes=capacity, ipc=None if core_storage is None else core_storage.peer_storage,
            )
        owners.callback(self.runtime.close)
        session = owners.enter_context(RecordedPreparationSession(
            device=device, checkpoint=config.revision, workload_schema="minimax_h3_image",
            numerical_policy="bf16", coordinator=coordinator, benchmark_storage=core_storage,
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            lock_gpu_clocks=config.lock_gpu_clocks, tuning_replica=config.tuning_replica,
            headroom_bytes=config.headroom_bytes,
        ))
        source = torch.zeros((self.rows[-1], self.width), dtype=torch.bfloat16, device=device)
        output = torch.empty_like(source)
        self.plans = {
            rows: _declare(self.runtime, session, coordinator, source[:rows], output[:rows]) for rows in self.rows
        }
        session.tune()
        coordinator.barrier("denoise graph warmup", coordinator.ranks)
        return session

    @contextmanager
    def capture(self, config, group, device, core_storage):
        from b12x._lib.utils.device import track_capture_min_compute_sms
        from b12x.preparation import autotune_effort
        from ignition.preparation.graphs import capture_capabilities

        with (
            autotune_effort(config.autotune_effort),
            capture_capabilities(config.preparation_capabilities),
            ExitStack() as owners,
        ):
            session = self._prepare(owners, config, group, device, core_storage)
            # All variants use one stream and one staged channel. Retain the
            # largest co-residency requirement across denoising resolutions.
            with self.runtime.capture(), session.capture(), track_capture_min_compute_sms() as sms:
                yield
            session.freeze()
            self.min_compute_sms = sms["min_compute_sms"]
            self.owners = owners.pop_all()

    def attach(self, prepared):
        for name, signature in prepared.signatures.items():
            if signature.kind == "diffusion_denoise" and self.min_compute_sms:
                prepared.graphs[name]._flare_min_compute_sms = self.min_compute_sms
        # PreparedModel closes its session after graph reset and before closing
        # CoreStorage, whose peer mappings back the transport.
        self.owners.callback(prepared.session.close)
        prepared.session = self.owners
