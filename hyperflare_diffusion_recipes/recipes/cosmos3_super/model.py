# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Undistilled CFG denoiser and table-driven CUDA-graph-safe UniPC-BH2 flow solver for Cosmos3-Super.

Reuses `Cosmos3VelocityPredictor`, `Cosmos3TextDecoder`, `Cosmos3TextPrefixEncoder`, and
`Cosmos3WanDecoder` from `cosmos3_t2i.model` and adds:

- `build_unipc_bh2_tables`: precomputes exact FP32 timestep, sigma, UniC-BH2 corrector,
  and UniP-BH2 predictor coefficient tables for every `total_steps` in `1..=max_steps`,
  matching `diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction",
  use_flow_sigmas=True, use_karras_sigmas=True, flow_shift=1.0, solver_order=2,
  solver_type="bh2", lower_order_final=True, final_sigmas_type="zero")`.
- `Cosmos3SuperDenoiser`: executes conditional and unconditional generation passes over
  shared `Cosmos3OmniTransformer` weights, applies classifier-free guidance
  `v = v_uncond + guidance_scale * (v_cond - v_uncond)`, and updates `(latents, last_sample,
  model_output_0, model_output_1)` with zero dynamic branching or host-device sync.
"""

from __future__ import annotations

from dataclasses import dataclass

from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
import numpy as np
import torch

from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import (
    DEFAULT_GUIDANCE_SCALE,
    MAX_STEPS,
    VAE_SPATIAL_COMPRESSION,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.model import (
    Cosmos3TextDecoder,
    Cosmos3TextPrefixEncoder,
    Cosmos3VelocityPredictor,
    Cosmos3WanDecoder,
    _normalize_step_index,
    patchify_cosmos3_latents,
    unpatchify_cosmos3_latents,
)

DEFAULT_UNIPC_SIGMA_MIN = 0.147
DEFAULT_UNIPC_SIGMA_MAX = 200.0
DEFAULT_UNIPC_RHO = 7.0
DEFAULT_NUM_TRAIN_TIMESTEPS = 1000


@dataclass(frozen=True)
class UniPCBH2Tables:
    """Precomputed FP32 lookup tables indexed by `[total_steps, step_index]`."""

    model_timesteps: torch.Tensor
    sigmas: torch.Tensor
    use_corrector: torch.Tensor
    corr_x: torch.Tensor
    corr_m2: torch.Tensor
    corr_m1: torch.Tensor
    corr_m0: torch.Tensor
    pred_x: torch.Tensor
    pred_m1: torch.Tensor
    pred_m0: torch.Tensor


def build_unipc_bh2_tables(
    *,
    max_steps: int = MAX_STEPS,
    num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
    sigma_min: float = DEFAULT_UNIPC_SIGMA_MIN,
    sigma_max: float = DEFAULT_UNIPC_SIGMA_MAX,
    rho: float = DEFAULT_UNIPC_RHO,
    timestep_scale: float = 0.001,
    lower_order_final: bool = True,
) -> UniPCBH2Tables:
    """Precompute exact UniPC-BH2 order-2 flow-prediction tables for `total_steps` in `1..=max_steps`.

    Reproduces `UniPCMultistepScheduler` configured with `prediction_type="flow_prediction"`,
    `use_flow_sigmas=True`, `use_karras_sigmas=True`, `final_sigmas_type="zero"`,
    `solver_order=2`, `solver_type="bh2"`, `predict_x0=True`, and `lower_order_final=True`.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    shape = (max_steps + 1, max_steps)
    model_timesteps = torch.zeros(shape, dtype=torch.float32)
    sigmas_tbl = torch.zeros(shape, dtype=torch.float32)
    use_corrector = torch.zeros(shape, dtype=torch.bool)
    corr_x = torch.zeros(shape, dtype=torch.float32)
    corr_m2 = torch.zeros(shape, dtype=torch.float32)
    corr_m1 = torch.zeros(shape, dtype=torch.float32)
    corr_m0 = torch.zeros(shape, dtype=torch.float32)
    pred_x = torch.zeros(shape, dtype=torch.float32)
    pred_m1 = torch.zeros(shape, dtype=torch.float32)
    pred_m0 = torch.zeros(shape, dtype=torch.float32)

    min_inv_rho = float(sigma_min) ** (1.0 / float(rho))
    max_inv_rho = float(sigma_max) ** (1.0 / float(rho))

    for n in range(1, max_steps + 1):
        ramp = np.linspace(0.0, 1.0, n)
        karras = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** float(rho)
        flow_sigmas = karras / (karras + 1.0)
        timesteps_i64 = (flow_sigmas * float(num_train_timesteps)).astype(np.int64)
        sigs = torch.from_numpy(np.concatenate([flow_sigmas, [0.0]]).astype(np.float32))
        ts_scaled = torch.from_numpy(timesteps_i64.astype(np.float32) * float(timestep_scale))

        prev_order = 0
        lower_order_nums = 0
        for i in range(n):
            model_timesteps[n, i] = ts_scaled[i]
            sigmas_tbl[n, i] = sigs[i]

            if i > 0:
                use_corrector[n, i] = True
                sigma_t = sigs[i]
                sigma_s0 = sigs[i - 1]
                alpha_t = 1.0 - sigma_t
                alpha_s0 = 1.0 - sigma_s0
                lam_t = torch.log(alpha_t) - torch.log(sigma_t)
                lam_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
                h = lam_t - lam_s0
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)

                if prev_order == 1:
                    rho_last = 0.5
                    corr_x[n, i] = sigma_t / sigma_s0
                    corr_m2[n, i] = 0.0
                    corr_m1[n, i] = -alpha_t * h_phi_1 + alpha_t * b_h * rho_last
                    corr_m0[n, i] = -alpha_t * b_h * rho_last
                else:
                    sigma_s1 = sigs[i - 2]
                    alpha_s1 = 1.0 - sigma_s1
                    lam_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
                    r1 = (lam_s1 - lam_s0) / h
                    rks = torch.stack((r1, torch.ones(())))
                    r_rows = []
                    b_vals = []
                    h_phi_k = h_phi_1 / hh - 1.0
                    fact = 1
                    for k in range(1, prev_order + 1):
                        r_rows.append(torch.pow(rks, k - 1))
                        b_vals.append(h_phi_k * fact / b_h)
                        fact *= k + 1
                        h_phi_k = h_phi_k / hh - 1.0 / fact
                    rhos_c = torch.linalg.solve(torch.stack(r_rows), torch.stack(b_vals))
                    rho0, rho1 = rhos_c[0], rhos_c[1]
                    c_m2_val = -alpha_t * b_h * (rho0 / r1)
                    c_m0_val = -alpha_t * b_h * rho1
                    c_m1_val = -alpha_t * h_phi_1 - c_m2_val - c_m0_val
                    corr_x[n, i] = sigma_t / sigma_s0
                    corr_m2[n, i] = c_m2_val
                    corr_m1[n, i] = c_m1_val
                    corr_m0[n, i] = c_m0_val

            this_order = min(2, n - i) if lower_order_final else 2
            this_order = min(this_order, lower_order_nums + 1)
            prev_order = this_order

            sigma_next = sigs[i + 1]
            sigma_cur = sigs[i]
            alpha_next = 1.0 - sigma_next
            alpha_cur = 1.0 - sigma_cur
            if float(sigma_next.item()) == 0.0:
                pred_x[n, i] = 0.0
                pred_m1[n, i] = 1.0
                pred_m0[n, i] = 0.0
            else:
                lam_next = torch.log(alpha_next) - torch.log(sigma_next)
                lam_cur = torch.log(alpha_cur) - torch.log(sigma_cur)
                h = lam_next - lam_cur
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)
                if this_order == 1:
                    pred_x[n, i] = sigma_next / sigma_cur
                    pred_m1[n, i] = -alpha_next * h_phi_1
                    pred_m0[n, i] = 0.0
                else:
                    sigma_prev = sigs[i - 1]
                    alpha_prev = 1.0 - sigma_prev
                    lam_prev = torch.log(alpha_prev) - torch.log(sigma_prev)
                    r1 = (lam_prev - lam_cur) / h
                    p_m0_val = -alpha_next * b_h * (0.5 / r1)
                    p_m1_val = -alpha_next * h_phi_1 - p_m0_val
                    pred_x[n, i] = sigma_next / sigma_cur
                    pred_m1[n, i] = p_m1_val
                    pred_m0[n, i] = p_m0_val

            if lower_order_nums < 2:
                lower_order_nums += 1

    return UniPCBH2Tables(
        model_timesteps=model_timesteps.contiguous(),
        sigmas=sigmas_tbl.contiguous(),
        use_corrector=use_corrector.contiguous(),
        corr_x=corr_x.contiguous(),
        corr_m2=corr_m2.contiguous(),
        corr_m1=corr_m1.contiguous(),
        corr_m0=corr_m0.contiguous(),
        pred_x=pred_x.contiguous(),
        pred_m1=pred_m1.contiguous(),
        pred_m0=pred_m0.contiguous(),
    )


class _PerImageTimeEmbedding(torch.nn.Module):
    """Preserve the single-row FP32 reduction before rounding time embeddings to BF16."""

    def __init__(self, embedder: torch.nn.Module) -> None:
        super().__init__()
        self.embedder = embedder

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.shape[0] == 1:
            return self.embedder(timesteps)
        # Even one changed BF16 value here can alter every patch in the UniPC trajectory.
        return torch.cat([self.embedder(row) for row in timesteps.split(1)])


class Cosmos3SuperDenoiser(Cosmos3VelocityPredictor):
    """Single-step CUDA-graph-safe CFG denoiser with exact UniPC-BH2 order-2 flow stepping."""

    def __init__(
        self,
        transformer: Cosmos3OmniTransformer,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        max_steps: int = MAX_STEPS,
        sigma_min: float = DEFAULT_UNIPC_SIGMA_MIN,
        sigma_max: float = DEFAULT_UNIPC_SIGMA_MAX,
        num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__(
            transformer,
            width=width,
            height=height,
            text_seq_len=text_seq_len,
            resolutions=resolutions,
            vae_spatial_compression=vae_spatial_compression,
        )
        self.max_steps = int(max_steps)
        self.time_embedder = _PerImageTimeEmbedding(transformer.time_embedder)
        tables = build_unipc_bh2_tables(
            max_steps=self.max_steps,
            num_train_timesteps=num_train_timesteps,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            timestep_scale=self.timestep_scale,
        )
        self.register_buffer("model_timesteps_table", tables.model_timesteps, persistent=False)
        self.register_buffer("sigma_table", tables.sigmas, persistent=False)
        self.register_buffer("use_corrector_table", tables.use_corrector, persistent=False)
        self.register_buffer("corr_x_table", tables.corr_x, persistent=False)
        self.register_buffer("corr_m2_table", tables.corr_m2, persistent=False)
        self.register_buffer("corr_m1_table", tables.corr_m1, persistent=False)
        self.register_buffer("corr_m0_table", tables.corr_m0, persistent=False)
        self.register_buffer("pred_x_table", tables.pred_x, persistent=False)
        self.register_buffer("pred_m1_table", tables.pred_m1, persistent=False)
        self.register_buffer("pred_m0_table", tables.pred_m0, persistent=False)

    def _select_spatial_coords(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.resolutions) == 1 or image_width is None or image_height is None or image_width.numel() == 1:
            return super()._select_spatial_coords(image_width, image_height)
        # Equal patch counts can mix portrait and landscape. Padding selects row zero.
        widths = image_width.to(self.resolution_widths).reshape(-1, 1)
        heights = image_height.to(self.resolution_heights).reshape(-1, 1)
        matches = (widths == self.resolution_widths) & (heights == self.resolution_heights)
        indices = matches.to(torch.int32).argmax(dim=1)
        return self.h_coords_table.index_select(0, indices), self.w_coords_table.index_select(0, indices)

    def _clamped_schedule_indices(
        self,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.sigma_table.device
        step_idx = _normalize_step_index(step_index, device).clamp(0, self.max_steps - 1)
        total_idx = _normalize_step_index(total_steps, device).clamp(1, self.max_steps)
        return total_idx, step_idx

    def predict_cfg_velocity(
        self,
        latents: torch.Tensor,
        cond_prefix_kv: torch.Tensor,
        uncond_prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
        *,
        guidance_scale: float | torch.Tensor = DEFAULT_GUIDANCE_SCALE,
        cond_text_length: torch.Tensor | None = None,
        uncond_text_length: torch.Tensor | None = None,
        cond_mrope_offset: torch.Tensor | None = None,
        uncond_mrope_offset: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict CFG-combined FP32 velocity for `(step_index, total_steps)`."""
        total_idx, step_idx = self._clamped_schedule_indices(step_index, total_steps)
        t_scaled = self.model_timesteps_table[total_idx, step_idx]

        cond_v = self.predict_velocity_for_timestep(
            latents,
            cond_prefix_kv,
            t_scaled,
            text_length=cond_text_length,
            mrope_offset=cond_mrope_offset,
            image_width=image_width,
            image_height=image_height,
        ).float()
        uncond_v = self.predict_velocity_for_timestep(
            latents,
            uncond_prefix_kv,
            t_scaled,
            text_length=uncond_text_length,
            mrope_offset=uncond_mrope_offset,
            image_width=image_width,
            image_height=image_height,
        ).float()

        if isinstance(guidance_scale, torch.Tensor):
            scale = guidance_scale.to(device=cond_v.device, dtype=torch.float32).reshape(-1)
            scale_view = scale.reshape(1) if scale.numel() == 1 else scale.reshape(
                cond_v.shape[0], *([1] * (cond_v.ndim - 1))
            )
        else:
            scale_view = torch.full((1,), float(guidance_scale), dtype=torch.float32, device=cond_v.device)
        return torch.where(scale_view == 1.0, cond_v, uncond_v + scale_view * (cond_v - uncond_v))

    def unipc_step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        last_sample: torch.Tensor,
        model_output_0: torch.Tensor,
        model_output_1: torch.Tensor,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one FP32 UniPC-BH2 step and return `(next_latents, new_last_sample, new_m0, new_m1)`."""
        total_idx, step_idx = self._clamped_schedule_indices(step_index, total_steps)
        device = latents.device

        def pick(table: torch.Tensor) -> torch.Tensor:
            val = table[total_idx, step_idx].to(device=device)
            if val.numel() == 1:
                return val.reshape(1)
            return val.reshape(latents.shape[0], *([1] * (latents.ndim - 1)))

        x = latents.to(torch.float32)
        v = velocity.to(torch.float32)
        prev_x = last_sample.to(torch.float32)
        m2 = model_output_0.to(torch.float32)
        m1 = model_output_1.to(torch.float32)

        sigma = pick(self.sigma_table)
        m_cur = x - sigma * v

        use_corr = pick(self.use_corrector_table)
        x_corr_candidate = (
            pick(self.corr_x_table) * prev_x
            + pick(self.corr_m2_table) * m2
            + pick(self.corr_m1_table) * m1
            + pick(self.corr_m0_table) * m_cur
        )
        x_corr = torch.where(use_corr, x_corr_candidate, x)

        x_next = (
            pick(self.pred_x_table) * x_corr
            + pick(self.pred_m1_table) * m_cur
            + pick(self.pred_m0_table) * m1
        )
        return x_next, x_corr, m1, m_cur

    def forward(
        self,
        latents: torch.Tensor,
        cond_prefix_kv: torch.Tensor,
        uncond_prefix_kv: torch.Tensor,
        last_sample: torch.Tensor,
        model_output_0: torch.Tensor,
        model_output_1: torch.Tensor,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
        *,
        guidance_scale: float | torch.Tensor = DEFAULT_GUIDANCE_SCALE,
        cond_text_length: torch.Tensor | None = None,
        uncond_text_length: torch.Tensor | None = None,
        cond_mrope_offset: torch.Tensor | None = None,
        uncond_mrope_offset: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CFG velocity prediction and one UniPC-BH2 solver update."""
        velocity = self.predict_cfg_velocity(
            latents,
            cond_prefix_kv,
            uncond_prefix_kv,
            step_index,
            total_steps,
            guidance_scale=guidance_scale,
            cond_text_length=cond_text_length,
            uncond_text_length=uncond_text_length,
            cond_mrope_offset=cond_mrope_offset,
            uncond_mrope_offset=uncond_mrope_offset,
            image_width=image_width,
            image_height=image_height,
        )
        return self.unipc_step(
            latents,
            velocity,
            last_sample,
            model_output_0,
            model_output_1,
            step_index,
            total_steps,
        )


__all__ = [
    "Cosmos3SuperDenoiser",
    "Cosmos3TextDecoder",
    "Cosmos3TextPrefixEncoder",
    "Cosmos3WanDecoder",
    "DEFAULT_NUM_TRAIN_TIMESTEPS",
    "DEFAULT_UNIPC_RHO",
    "DEFAULT_UNIPC_SIGMA_MAX",
    "DEFAULT_UNIPC_SIGMA_MIN",
    "UniPCBH2Tables",
    "build_unipc_bh2_tables",
    "patchify_cosmos3_latents",
    "unpatchify_cosmos3_latents",
]
