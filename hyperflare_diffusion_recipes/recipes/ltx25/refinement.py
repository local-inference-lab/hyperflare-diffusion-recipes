# SPDX-License-Identifier: Apache-2.0

"""Spatial upscaling and joint refinement inside the LTX-2.5 decode graph."""

import hashlib
from pathlib import Path

from diffusers.models.latent_upscaler.latent_upscaler_ltx2 import LTX2LatentUpsamplerModel
from safetensors.torch import load_file
import torch
from torch import nn

from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.recipes.ltx25.model import (
    LTX25AudioVideoDecoder,
    LTX25Denoiser,
    pack_ltx2_video_latents,
    unpack_ltx2_video_latents,
)
from hyperflare_diffusion_recipes.recipes.ltx25.recipe import REFINEMENT_SIGMAS

UPSAMPLER_SHA256 = "e2753d6c35d1d8b9daec7529f07a8f6f0e318e091566bb1b2ef7dc2e1bdcb6a5"


def load_upsampler(snapshot: Path) -> LTX2LatentUpsamplerModel:
    """Load the pinned BF16 spatial weights without allocating a second set of parameters."""
    path = snapshot / "latent_upsampler" / "diffusion_pytorch_model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"--two-stage requires the optional latent_upsampler weights at {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != UPSAMPLER_SHA256:
            raise ValueError("LTX-2.5 spatial upsampler digest mismatch")
    with torch.device("meta"):
        model = LTX2LatentUpsamplerModel(use_rational_resampler=False)
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
    return model.requires_grad_(False).eval()


class LatentRefinement(nn.Module):
    """Restore spatial detail with a learned 2× upsampler and a joint Euler schedule."""

    def __init__(
        self, denoiser: LTX25Denoiser, upsampler: nn.Module, video_dim: int, audio_dim: int, device: torch.device
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.upsampler = upsampler
        self.video_noise = PhiloxGaussianNoise((1, denoiser.video_tokens, video_dim), dtype=torch.float32).to(device)
        self.audio_noise = PhiloxGaussianNoise((1, denoiser.audio_tokens, audio_dim), dtype=torch.float32).to(device)

    def upscale(self, decoder: LTX25AudioVideoDecoder, video: torch.Tensor) -> torch.Tensor:
        """Run the BF16 upsampler in VAE space and return normalized FP32 transformer tokens."""
        z = unpack_ltx2_video_latents(
            video, num_frames=decoder.t_lat, height=decoder.h_lat // 2, width=decoder.w_lat // 2
        )
        mean = decoder.vae.latents_mean.view(1, -1, 1, 1, 1).float()
        std = decoder.vae.latents_std.view(1, -1, 1, 1, 1).float()
        raw = z * std / decoder.scaling_factor + mean
        scaled = self.upsampler(raw.to(torch.bfloat16)).float()
        return pack_ltx2_video_latents((scaled - mean) * decoder.scaling_factor / std)

    def forward(
        self,
        decoder: LTX25AudioVideoDecoder,
        video: torch.Tensor,
        audio: torch.Tensor,
        reference: torch.Tensor,
        has_ref: torch.Tensor,
        seed: torch.Tensor,
        video_prompt: torch.Tensor,
        audio_prompt: torch.Tensor,
        mask: torch.Tensor,
        width: torch.Tensor,
        height: torch.Tensor,
        frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = REFINEMENT_SIGMAS[0]
        # The coarse video and audio streams use Philox subsequences 0 and 1.
        video = (1.0 - sigma) * self.upscale(decoder, video) + sigma * self.video_noise(seed, subsequence=2)
        audio = (1.0 - sigma) * audio + sigma * self.audio_noise(seed, subsequence=3)
        for step in range(self.denoiser.num_steps):
            video, audio = self.denoiser(
                video, audio, reference, has_ref, video_prompt, audio_prompt, mask, step, width, height, frames
            )
        return video, audio
