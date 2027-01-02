# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional bidirectional diffusion attention dispatch (PyTorch SDPA and upstream SageAttention).

Provides a thin wrapper over PyTorch SDPA (using additive floating-point masks
to keep Flash/cuDNN kernels active) and the optional upstream ``sageattention``
package (https://github.com/thu-ml/SageAttention), plus Diffusers attention
processors for Z-Image and FLUX transformers.

Default behavior uses PyTorch SDPA with zero changes when ``sageattention`` is
not installed. Because upstream ``sageattention`` CUDA kernels operate on
unmasked BF16/FP16 ``(B, S, H, D)`` sequences with head dimension 64 or 128,
masked sequences automatically route to the additive-float-mask SDPA path (or
raise ``ValueError`` when ``fallback_to_sdpa=False``).
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn.functional as F

ATTENTION_BACKENDS: tuple[str, ...] = ("sdpa", "sage", "sage_fp8", "sage_fp16")
DEFAULT_ATTENTION_BACKEND = "sdpa"
DEFAULT_SAGE_MIN_SEQ_LEN = 1024

_SAGE_SUPPORTED_CAPS: frozenset[tuple[int, int]] = frozenset(
    {(8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1)}
)
_SAGE_FP8_CAPS: frozenset[tuple[int, int]] = frozenset(
    {(8, 9), (9, 0), (12, 0), (12, 1)}
)
_BACKEND_CALLABLE: dict[str, str] = {
    "sage": "sageattn",
    "sage_fp8": "sageattn_qk_int8_pv_fp8_cuda",
    "sage_fp16": "sageattn_qk_int8_pv_fp16_cuda",
}


def _import_sageattention() -> Any | None:
    """Import upstream ``sageattention`` lazily, returning ``None`` when unavailable."""
    try:
        import sageattention  # type: ignore[import-not-found]
    except (ImportError, OSError, RuntimeError):
        return None
    return sageattention


def _cuda_capability(device: Any = None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for a CUDA device, or ``None`` if unavailable/non-CUDA."""
    if not torch.cuda.is_available():
        return None
    try:
        dev = torch.device("cuda") if device is None else torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        return None
    if dev.type != "cuda":
        return None
    try:
        cap = torch.cuda.get_device_capability(dev)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return None
    return (int(cap[0]), int(cap[1]))


def _sage_callable_name(backend: str, cap: tuple[int, int] | None) -> str:
    """Return the upstream ``sageattention`` entry-point name for ``backend`` and ``cap``."""
    if backend == "sage_fp8" and cap == (9, 0):
        return "sageattn_qk_int8_pv_fp8_cuda_sm90"
    return _BACKEND_CALLABLE[backend]


def sage_attention_available(
    device: Any = None,
    *,
    backend: str = "sage",
) -> bool:
    """Return True when upstream ``sageattention`` is importable and supports ``device``."""
    if backend not in _BACKEND_CALLABLE:
        raise ValueError(
            f"backend must be one of {tuple(_BACKEND_CALLABLE)}, got {backend!r}"
        )
    mod = _import_sageattention()
    if mod is None:
        return False
    cap = _cuda_capability(device)
    if cap is None:
        return False
    supported = _SAGE_FP8_CAPS if backend == "sage_fp8" else _SAGE_SUPPORTED_CAPS
    if cap not in supported:
        return False
    fn_name = _sage_callable_name(backend, cap)
    return callable(getattr(mod, fn_name, None))


def resolve_attention_backend(
    backend: str = DEFAULT_ATTENTION_BACKEND,
    *,
    device: Any = None,
    fallback_to_sdpa: bool = True,
) -> str:
    """Validate ``backend`` and optionally fall back to ``sdpa`` when unavailable."""
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {ATTENTION_BACKENDS}, got {backend!r}"
        )
    if backend == "sdpa":
        return "sdpa"
    if sage_attention_available(device, backend=backend):
        return backend
    if fallback_to_sdpa:
        warnings.warn(
            f"attention_backend={backend!r} requested, but upstream sageattention is "
            "unavailable or unsupported on this device; falling back to 'sdpa'.",
            UserWarning,
            stacklevel=2,
        )
        return "sdpa"
    raise RuntimeError(
        f"attention_backend={backend!r} requires the optional upstream 'sageattention' "
        "package (https://github.com/thu-ml/SageAttention) on a supported CUDA device"
    )


def key_valid_additive_mask(
    key_valid: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert a 2-D ``(B, S_kv)`` bool/uint8 validity mask into a ``(B, 1, 1, S_kv)`` additive float mask.

    Using an additive floating-point mask keeps PyTorch SDPA on fast Flash/cuDNN
    kernels instead of falling back to the slow 4-D boolean mask path.
    """
    if key_valid.ndim != 2:
        raise ValueError(
            f"expected 2-D key_valid (B, S_kv), got {tuple(key_valid.shape)}"
        )
    valid_bool = key_valid if key_valid.dtype is torch.bool else key_valid.ne(0)
    zeros = torch.zeros(valid_bool.shape, dtype=dtype, device=valid_bool.device)
    neg_inf = torch.full(
        valid_bool.shape, float("-inf"), dtype=dtype, device=valid_bool.device
    )
    return torch.where(valid_bool, zeros, neg_inf).unsqueeze(1).unsqueeze(2)


def _sdpa_bshd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Run bidirectional PyTorch SDPA on ``(B, S, H, D)`` tensors."""
    if key_valid is not None:
        attn_mask = key_valid_additive_mask(key_valid, dtype=query.dtype)
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    enable_gqa = q.shape[1] != k.shape[1]
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return out.transpose(1, 2)


def _call_upstream_sage(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    backend: str,
    scale: float | None,
    smooth_k: bool,
) -> torch.Tensor:
    """Invoke upstream ``sageattention`` on unmasked ``(B, S, H, D)`` CUDA tensors."""
    mod = _import_sageattention()
    if mod is None:
        raise RuntimeError(
            "upstream 'sageattention' package is not installed; install from "
            "https://github.com/thu-ml/SageAttention"
        )
    cap = _cuda_capability(query.device)
    fn_name = _sage_callable_name(backend, cap)
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise RuntimeError(
            f"installed 'sageattention' package does not expose {fn_name!r}"
        )
    if not callable(fn):
        raise TypeError(
            f"installed 'sageattention' attribute {fn_name!r} is not callable"
        )

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    kwargs: dict[str, Any] = {
        "tensor_layout": "NHD",
        "is_causal": False,
        "sm_scale": scale,
        "smooth_k": bool(smooth_k),
    }
    if backend == "sage_fp8":
        if cap == (9, 0):
            kwargs["pv_accum_dtype"] = "fp32+fp32"
        elif cap in ((12, 0), (12, 1)):
            kwargs["qk_quant_gran"] = "per_warp"
            kwargs["pv_accum_dtype"] = "fp32+fp16"
        else:
            kwargs["pv_accum_dtype"] = "fp32+fp16"
    elif backend == "sage_fp16":
        kwargs["pv_accum_dtype"] = "fp32"
    return fn(q, k, v, **kwargs)


def diffusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    backend: str = DEFAULT_ATTENTION_BACKEND,
    key_valid: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    scale: float | None = None,
    smooth_k: bool = True,
    fallback_to_sdpa: bool = True,
) -> torch.Tensor:
    """Bidirectional diffusion attention in ``(B, S, H, D)`` layout.

    Args:
        query: ``(B, S_q, H_q, D)`` query tensor.
        key: ``(B, S_kv, H_kv, D)`` key tensor.
        value: ``(B, S_kv, H_kv, D)`` value tensor.
        backend: ``"sdpa"`` (default), ``"sage"``, ``"sage_fp8"``, or ``"sage_fp16"``.
        key_valid: Optional ``(B, S_kv)`` bool/uint8 mask (1/True = attend, 0/False = pad).
        attn_mask: Optional explicit SDPA mask. Cannot be combined with ``key_valid``.
        scale: Optional softmax scale (defaults to ``D**-0.5``).
        smooth_k: Passed to upstream ``sageattention`` (default ``True``).
        fallback_to_sdpa: When True, fall back to SDPA if ``sageattention`` is
            unavailable or an input constraint (e.g. padding mask, CPU tensor,
            or unsupported head dim/dtype) is not supported by upstream kernels.
    """
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {ATTENTION_BACKENDS}, got {backend!r}"
        )
    if key_valid is not None and attn_mask is not None:
        raise ValueError("pass at most one of key_valid or attn_mask")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"expected 4-D (B, S, H, D) tensors, got query={tuple(query.shape)} "
            f"key={tuple(key.shape)} value={tuple(value.shape)}"
        )
    batch, _, h_q, head_dim = query.shape
    if (
        key.shape[0] != batch
        or value.shape[0] != batch
        or key.shape[1] != value.shape[1]
        or key.shape[2] != value.shape[2]
        or key.shape[3] != head_dim
        or value.shape[3] != head_dim
    ):
        raise ValueError(
            f"incompatible Q/K/V shapes: query={tuple(query.shape)} "
            f"key={tuple(key.shape)} value={tuple(value.shape)}"
        )
    if h_q % key.shape[2] != 0:
        raise ValueError(
            f"query heads ({h_q}) must be divisible by KV heads ({key.shape[2]})"
        )
    if key.device != query.device or value.device != query.device:
        raise ValueError("query, key, and value must reside on the same device")
    if key_valid is not None and key_valid.shape != (batch, key.shape[1]):
        raise ValueError(
            f"expected key_valid shape {(batch, key.shape[1])}, got {tuple(key_valid.shape)}"
        )

    if backend == "sdpa":
        return _sdpa_bshd(
            query,
            key,
            value,
            key_valid=key_valid,
            attn_mask=attn_mask,
            scale=scale,
        )

    has_mask = key_valid is not None or attn_mask is not None
    supported_shape = (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and head_dim in (64, 128)
        and not has_mask
    )
    if not supported_shape or not sage_attention_available(
        query.device, backend=backend
    ):
        if fallback_to_sdpa:
            return _sdpa_bshd(
                query,
                key,
                value,
                key_valid=key_valid,
                attn_mask=attn_mask,
                scale=scale,
            )
        if has_mask:
            raise ValueError(
                f"attention_backend={backend!r} uses upstream sageattention which does "
                "not accept padding or custom attention masks; use fallback_to_sdpa=True or 'sdpa'"
            )
        if not supported_shape:
            raise ValueError(
                f"attention_backend={backend!r} requires CUDA BF16/FP16 Q/K/V with "
                f"head_dim in (64, 128), got device={query.device}, dtype={query.dtype}, "
                f"head_dim={head_dim}"
            )
        resolve_attention_backend(backend, device=query.device, fallback_to_sdpa=False)

    return _call_upstream_sage(
        query,
        key,
        value,
        backend=backend,
        scale=scale,
        smooth_k=smooth_k,
    )


def _apply_complex_rope_bshd(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Apply Z-Image complex rotary embeddings to a ``(B, S, H, D)`` tensor."""
    with torch.amp.autocast("cuda", enabled=False):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs = freqs_cis.unsqueeze(2)
        if freqs.ndim == 3:
            freqs = freqs.unsqueeze(0)
        return torch.view_as_real(x_complex * freqs).flatten(3).type_as(x)


def _apply_cos_sin_rope_bshd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply FLUX interleaved cos/sin rotary embeddings to a ``(B, S, H, D)`` tensor."""
    x_f = x.float()
    c = cos.float()
    s = sin.float()
    if c.ndim == 2:
        c = c.unsqueeze(0).unsqueeze(2)
        s = s.unsqueeze(0).unsqueeze(2)
    elif c.ndim == 3:
        c = c.unsqueeze(2)
        s = s.unsqueeze(2)
    x_real, x_imag = x_f.reshape(*x_f.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack((-x_imag, x_real), dim=-1).flatten(3)
    return (x_f * c + x_rotated * s).to(x.dtype)


def _normalize_attention_mask(
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Split a 2-D bool/int mask into ``key_valid`` and any float/4-D mask into ``sdpa_mask``."""
    if attention_mask is None:
        return None, None
    if attention_mask.ndim == 2:
        if attention_mask.is_floating_point():
            return None, attention_mask[:, None, None, :]
        key_valid = (
            attention_mask
            if attention_mask.dtype is torch.bool
            else attention_mask.ne(0)
        )
        return key_valid, None
    return None, attention_mask


class SageZImageAttnProcessor:
    """Diffusers attention processor for Z-Image routing unmasked long blocks to upstream SageAttention."""

    def __init__(
        self,
        *,
        backend: str = "sage",
        min_seq_len: int = DEFAULT_SAGE_MIN_SEQ_LEN,
        smooth_k: bool = True,
        fallback_to_sdpa: bool = True,
    ) -> None:
        if backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"backend must be one of {ATTENTION_BACKENDS}, got {backend!r}"
            )
        if type(min_seq_len) is not int or min_seq_len < 0:
            raise ValueError("min_seq_len must be a non-negative integer")
        self.backend = backend
        self.min_seq_len = min_seq_len
        self.smooth_k = bool(smooth_k)
        self.fallback_to_sdpa = bool(fallback_to_sdpa)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del encoder_hidden_states
        dtype = hidden_states.dtype

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:
            query = _apply_complex_rope_bshd(query, freqs_cis)
            key = _apply_complex_rope_bshd(key, freqs_cis)

        key_valid, sdpa_mask = _normalize_attention_mask(attention_mask)

        use_sage = (
            self.backend != "sdpa"
            and dtype in (torch.bfloat16, torch.float16)
            and int(key.shape[1]) >= self.min_seq_len
            and int(query.shape[-1]) in (64, 128)
            and key_valid is None
            and sdpa_mask is None
        )
        out = diffusion_attention(
            query.to(dtype),
            key.to(dtype),
            value.to(dtype),
            backend=self.backend if use_sage else "sdpa",
            key_valid=key_valid,
            attn_mask=sdpa_mask,
            smooth_k=self.smooth_k,
            fallback_to_sdpa=self.fallback_to_sdpa,
        )
        out = out.flatten(2, 3).to(dtype)
        out = attn.to_out[0](out)
        if len(attn.to_out) > 1:
            out = attn.to_out[1](out)
        return out


class SageFluxAttnProcessor:
    """Diffusers attention processor for FLUX routing unmasked long blocks to upstream SageAttention."""

    def __init__(
        self,
        *,
        backend: str = "sage",
        min_seq_len: int = DEFAULT_SAGE_MIN_SEQ_LEN,
        smooth_k: bool = True,
        fallback_to_sdpa: bool = True,
    ) -> None:
        if backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"backend must be one of {ATTENTION_BACKENDS}, got {backend!r}"
            )
        if type(min_seq_len) is not int or min_seq_len < 0:
            raise ValueError("min_seq_len must be a non-negative integer")
        self.backend = backend
        self.min_seq_len = min_seq_len
        self.smooth_k = bool(smooth_k)
        self.fallback_to_sdpa = bool(fallback_to_sdpa)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = hidden_states.dtype

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if encoder_hidden_states is not None:
            enc_q = attn.add_q_proj(encoder_hidden_states).unflatten(
                -1, (attn.heads, -1)
            )
            enc_k = attn.add_k_proj(encoder_hidden_states).unflatten(
                -1, (attn.heads, -1)
            )
            enc_v = attn.add_v_proj(encoder_hidden_states).unflatten(
                -1, (attn.heads, -1)
            )
            if attn.norm_added_q is not None:
                enc_q = attn.norm_added_q(enc_q)
            if attn.norm_added_k is not None:
                enc_k = attn.norm_added_k(enc_k)
            query = torch.cat((enc_q, query), dim=1)
            key = torch.cat((enc_k, key), dim=1)
            value = torch.cat((enc_v, value), dim=1)

        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            query = _apply_cos_sin_rope_bshd(query, cos, sin)
            key = _apply_cos_sin_rope_bshd(key, cos, sin)

        key_valid, sdpa_mask = _normalize_attention_mask(attention_mask)

        use_sage = (
            self.backend != "sdpa"
            and dtype in (torch.bfloat16, torch.float16)
            and int(key.shape[1]) >= self.min_seq_len
            and int(query.shape[-1]) in (64, 128)
            and key_valid is None
            and sdpa_mask is None
        )
        out = diffusion_attention(
            query.to(dtype),
            key.to(dtype),
            value.to(dtype),
            backend=self.backend if use_sage else "sdpa",
            key_valid=key_valid,
            attn_mask=sdpa_mask,
            smooth_k=self.smooth_k,
            fallback_to_sdpa=self.fallback_to_sdpa,
        )
        out = out.flatten(2, 3).to(dtype)

        if encoder_hidden_states is not None:
            txt_len = int(encoder_hidden_states.shape[1])
            enc_out, img_out = out[:, :txt_len], out[:, txt_len:]
            img_out = attn.to_out[0](img_out)
            if len(attn.to_out) > 1:
                img_out = attn.to_out[1](img_out)
            enc_out = attn.to_add_out(enc_out)
            return img_out, enc_out
        return out


def install_z_image_sage_attention(
    transformer: Any,
    *,
    backend: str = "sage",
    min_seq_len: int = DEFAULT_SAGE_MIN_SEQ_LEN,
    smooth_k: bool = True,
    fallback_to_sdpa: bool = True,
) -> int:
    """Install ``SageZImageAttnProcessor`` on Z-Image ``noise_refiner`` and ``layers`` blocks."""
    processor = SageZImageAttnProcessor(
        backend=backend,
        min_seq_len=min_seq_len,
        smooth_k=smooth_k,
        fallback_to_sdpa=fallback_to_sdpa,
    )
    installed = 0
    for block_group_name in ("noise_refiner", "layers"):
        block_group = getattr(transformer, block_group_name, None)
        if block_group is None:
            continue
        for layer in block_group:
            attn = getattr(layer, "attention", None)
            if attn is None or not hasattr(attn, "set_processor"):
                continue
            attn.set_processor(processor)
            installed += 1
    return installed


def install_flux_sage_attention(
    transformer: Any,
    *,
    backend: str = "sage",
    min_seq_len: int = DEFAULT_SAGE_MIN_SEQ_LEN,
    smooth_k: bool = True,
    fallback_to_sdpa: bool = True,
) -> int:
    """Install ``SageFluxAttnProcessor`` on FLUX double and single transformer blocks."""
    processor = SageFluxAttnProcessor(
        backend=backend,
        min_seq_len=min_seq_len,
        smooth_k=smooth_k,
        fallback_to_sdpa=fallback_to_sdpa,
    )
    installed = 0
    for block_group_name in ("transformer_blocks", "single_transformer_blocks"):
        block_group = getattr(transformer, block_group_name, None)
        if block_group is None:
            continue
        for block in block_group:
            attn = getattr(block, "attn", None)
            if attn is None or not hasattr(attn, "set_processor"):
                continue
            attn.set_processor(processor)
            installed += 1
    return installed


__all__ = [
    "ATTENTION_BACKENDS",
    "DEFAULT_ATTENTION_BACKEND",
    "DEFAULT_SAGE_MIN_SEQ_LEN",
    "SageFluxAttnProcessor",
    "SageZImageAttnProcessor",
    "diffusion_attention",
    "install_flux_sage_attention",
    "install_z_image_sage_attention",
    "key_valid_additive_mask",
    "resolve_attention_backend",
    "sage_attention_available",
]
