"""Phase 6c: Independent KV cache quantization (BF16 -> INT8 / groupwise bit-packed INT4).

Stores quantized K/V payloads plus explicit FP16 scale (and zero-point for asymmetric modes)
metadata, reporting exact live `kv_bytes_per_token` including scale overhead (`AGENTS.md` §11).

The legacy path is per-token Key/Value quantization with a recent window. The opt-in KIVI
path (`key_quant_axis='per_channel'`, `sink_tokens>0`, or asymmetric `key_bits`/`value_bits`)
quantizes Key channels along groups of the time axis and keeps the first `sink_tokens` and
the newest `quantize_recent_window` tokens in their original dtype. Prefill is evaluated in
strictly causal query chunks so that perturbing any suffix token NEVER changes a prefix
output, even though per-channel scales aggregate several time steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerKVCache
from hhsa.core.observer import AttentionObserver


@dataclass(frozen=True)
class QuantizedKVConfig:
    """Configuration for Phase 6c KV cache quantization.

    The original Phase 6c fields and defaults are unchanged. The additional KIVI fields are
    opt-in: when `key_quant_axis` stays `'per_token'`, `key_bits`/`value_bits` stay `None` and
    `sink_tokens` stays 0, the cache uses the exact legacy per-token quantizer.
    """

    bits: int = 8  # legacy fallback: 8 (symmetric INT8) or 4 (asymmetric groupwise INT4)
    group_size: int = 64  # used for bits == 4; KIVI time-group size for per-channel Key
    scale_dtype: str = "float16"
    quantize_recent_window: int = 0  # 0 = quantize all tokens; >0 keeps newest W tokens in original dtype
    key_bits: int | None = None  # None -> bits (KIVI: usually 8, independently selectable)
    value_bits: int | None = None  # None -> bits (KIVI: usually 4 or 8)
    key_quant_axis: str = "per_token"  # 'per_token' (legacy along D) or 'per_channel' (along time)
    value_quant_axis: str = "per_token"  # 'per_token' (legacy along head_dim groups) or 'per_channel'
    sink_tokens: int = 0  # first N tokens kept in full original dtype

    def validate(self) -> None:
        if self.bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {self.bits}")
        if self.key_bits is not None and self.key_bits not in (4, 8):
            raise ValueError(f"key_bits must be None, 4 or 8, got {self.key_bits}")
        if self.value_bits is not None and self.value_bits not in (4, 8):
            raise ValueError(f"value_bits must be None, 4 or 8, got {self.value_bits}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")
        if self.effective_key_bits == 4 or self.effective_value_bits == 4:
            if self.group_size < 2:
                raise ValueError(f"group_size must be >= 2 for INT4, got {self.group_size}")
            if self.group_size % 2 != 0:
                raise ValueError(f"group_size must be even for bit-packed INT4, got {self.group_size}")
        if self.scale_dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"Unsupported scale_dtype={self.scale_dtype!r}")
        if self.quantize_recent_window < 0:
            raise ValueError(
                f"quantize_recent_window must be >= 0, got {self.quantize_recent_window}"
            )
        if self.key_quant_axis not in ("per_token", "per_channel"):
            raise ValueError(
                f"key_quant_axis must be 'per_token' or 'per_channel', got {self.key_quant_axis!r}"
            )
        if self.value_quant_axis not in ("per_token", "per_channel"):
            raise ValueError(
                f"value_quant_axis must be 'per_token' or 'per_channel', got {self.value_quant_axis!r}"
            )
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}")

    @property
    def effective_key_bits(self) -> int:
        return int(self.key_bits if self.key_bits is not None else self.bits)

    @property
    def effective_value_bits(self) -> int:
        return int(self.value_bits if self.value_bits is not None else self.bits)

    @property
    def is_kivi(self) -> bool:
        """True when the opt-in KIVI/asymmetric causal path must be used."""
        return bool(
            self.key_quant_axis == "per_channel"
            or self.value_quant_axis != "per_token"
            or self.sink_tokens > 0
            or self.effective_key_bits != self.bits
            or self.effective_value_bits != self.bits
        )

    @property
    def torch_scale_dtype(self) -> torch.dtype:
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.scale_dtype]


@dataclass
class QuantizedTensor:
    """Packed quantized tensor along with explicit scale/zero-point metadata."""

    payload: torch.Tensor  # int8 for legacy 8-bit; uint8 for KIVI / bit-packed 4-bit
    scale: torch.Tensor  # scale_dtype
    zero_point: torch.Tensor | None  # scale_dtype for asymmetric modes, None for symmetric INT8
    bits: int
    group_size: int
    orig_shape: tuple[int, ...]
    orig_dtype: torch.dtype
    quant_axis: str = "per_token"  # 'per_token' (legacy) or 'per_channel' (KIVI time groups)

    @property
    def payload_bytes(self) -> int:
        return int(self.payload.numel() * self.payload.element_size())

    @property
    def metadata_bytes(self) -> int:
        b = int(self.scale.numel() * self.scale.element_size())
        if self.zero_point is not None:
            b += int(self.zero_point.numel() * self.zero_point.element_size())
        return b

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes


def _safe_quant_scale(raw_scale: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    """Keep scale positive + finite after casting; FP16 needs 1e-4 to avoid underflow."""
    floor = 1e-4 if scale_dtype == torch.float16 else 1e-8
    scale = raw_scale.clamp_min(floor).to(scale_dtype)
    if scale_dtype in (torch.float16, torch.bfloat16, torch.float32):
        scale = scale.clamp_min(floor).clamp_max(torch.finfo(scale_dtype).max)
    return scale


def _safe_quant_zero_point(x_min: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    if scale_dtype == torch.float16:
        info = torch.finfo(torch.float16); return x_min.clamp(info.min, info.max).to(scale_dtype)
    if scale_dtype == torch.bfloat16:
        info = torch.finfo(torch.bfloat16); return x_min.clamp(info.min, info.max).to(scale_dtype)
    return x_min.to(scale_dtype)


def quantize_kv_tensor(
    x: torch.Tensor,
    *,
    bits: int = 8,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.float16,
) -> QuantizedTensor:
    """Quantize a KV tensor `[B, Hkv, T, D]` to INT8 or bit-packed groupwise INT4.

    This is the legacy per-token layout: each token owns its own scale (INT8 along D) or
    `head_dim` groups of `group_size` (INT4). Kept byte-for-byte compatible with Phase 6c.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, Hkv, T, D] tensor, got shape {tuple(x.shape)}")
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    b, h, t, d = orig_shape

    if bits == 8:
        xf = x.to(torch.float32)
        max_abs = xf.abs().amax(dim=-1, keepdim=True)  # [B, H, T, 1]
        scale = _safe_quant_scale(max_abs / 127.0, scale_dtype)
        scale_f = scale.to(torch.float32)
        q = torch.round(xf / scale_f).clamp(-127, 127).to(torch.int8)
        return QuantizedTensor(
            payload=q,
            scale=scale,
            zero_point=None,
            bits=8,
            group_size=d,
            orig_shape=orig_shape,
            orig_dtype=orig_dtype,
            quant_axis="per_token",
        )

    if bits == 4:
        if d % group_size != 0:
            raise ValueError(f"head_dim={d} must be divisible by group_size={group_size} for INT4")
        n_groups = d // group_size
        xf = x.to(torch.float32).reshape(b, h, t, n_groups, group_size)
        x_min = xf.amin(dim=-1, keepdim=True)
        x_max = xf.amax(dim=-1, keepdim=True)
        scale = _safe_quant_scale((x_max - x_min) / 15.0, scale_dtype)
        zp = _safe_quant_zero_point(x_min, scale_dtype)
        scale_f = scale.to(torch.float32)
        zp_f = zp.to(torch.float32)
        q_u4 = torch.round((xf - zp_f) / scale_f).clamp(0, 15).to(torch.uint8)
        # Pack two 4-bit lanes per uint8 byte along the group dimension.
        q_pairs = q_u4.reshape(b, h, t, n_groups, group_size // 2, 2)
        packed = (q_pairs[..., 0] | (q_pairs[..., 1] << 4)).contiguous()
        return QuantizedTensor(
            payload=packed,
            scale=scale.squeeze(-1).contiguous(),
            zero_point=zp.squeeze(-1).contiguous(),
            bits=4,
            group_size=group_size,
            orig_shape=orig_shape,
            orig_dtype=orig_dtype,
            quant_axis="per_token",
        )

    raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")


def quantize_kv_per_channel(
    x: torch.Tensor,
    *,
    bits: int = 8,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.float16,
) -> QuantizedTensor:
    """KIVI asymmetric per-channel quantization of a KV tensor `[B, Hkv, T, D]`.

    The time axis is split into groups of `group_size`, and scale/zero-point are computed
    independently for every channel and time group:

        [B, Hkv, T, D] -> [B, Hkv, n_groups, group_size, D]
        scale, zero_point -> [B, Hkv, n_groups, 1, D]

    INT8 uses one uint8 payload element per value. INT4 packs two time-adjacent values into
    one uint8 byte (`[B, Hkv, n_groups, group_size // 2, D]`), so `group_size` must be even.
    `T` must be divisible by `group_size`; callers only pass groups that are truly complete.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, Hkv, T, D] tensor, got shape {tuple(x.shape)}")
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if bits == 4 and (group_size < 2 or group_size % 2 != 0):
        raise ValueError(f"group_size must be an even value >= 2 for INT4, got {group_size}")

    b, h, t, d = x.shape
    if t % group_size != 0:
        raise ValueError(
            f"per-channel quantization requires T={t} divisible by group_size={group_size}"
        )

    n_groups = t // group_size
    xf = x.to(torch.float32).reshape(b, h, n_groups, group_size, d)
    x_min = xf.amin(dim=3, keepdim=True)  # [B, H, n_groups, 1, D]
    x_max = xf.amax(dim=3, keepdim=True)  # [B, H, n_groups, 1, D]
    levels = 255.0 if bits == 8 else 15.0
    scale = _safe_quant_scale((x_max - x_min) / levels, scale_dtype)
    zero_point = _safe_quant_zero_point(x_min, scale_dtype)
    scale_f = scale.to(torch.float32)
    zp_f = zero_point.to(torch.float32)
    q = torch.round((xf - zp_f) / scale_f).clamp(0, int(levels)).to(torch.uint8)

    if bits == 8:
        payload = q.contiguous()
    else:
        q_pairs = q.reshape(b, h, n_groups, group_size // 2, 2, d)
        payload = (q_pairs[..., 0, :] | (q_pairs[..., 1, :] << 4)).contiguous()

    return QuantizedTensor(
        payload=payload,
        scale=scale.contiguous(),
        zero_point=zero_point.contiguous(),
        bits=bits,
        group_size=group_size,
        orig_shape=(b, h, t, d),
        orig_dtype=x.dtype,
        quant_axis="per_channel",
    )


def dequantize_kv_per_channel(qt: QuantizedTensor) -> torch.Tensor:
    """Reconstruct `[B, Hkv, T, D]` from a KIVI per-channel quantized tensor."""
    if qt.quant_axis != "per_channel":
        raise ValueError(f"Expected per-channel quantized tensor, got axis={qt.quant_axis!r}")
    b, h, t, d = qt.orig_shape
    if qt.group_size < 1 or t % qt.group_size != 0:
        raise ValueError(
            f"Invalid per-channel layout: T={t}, group_size={qt.group_size}"
        )
    n_groups = t // qt.group_size
    assert qt.zero_point is not None
    scale_f = qt.scale.to(torch.float32)
    zp_f = qt.zero_point.to(torch.float32)

    if qt.bits == 8:
        vals = qt.payload.to(torch.float32)
        if vals.numel() != b * h * n_groups * qt.group_size * d:
            raise ValueError(
                f"Per-channel INT8 payload size {qt.payload.numel()} incompatible with {qt.orig_shape}"
            )
        vals = vals.reshape(b, h, n_groups, qt.group_size, d)
        out = vals * scale_f + zp_f
        return out.reshape(b, h, t, d).to(qt.orig_dtype)

    if qt.bits == 4:
        expected = b * h * n_groups * (qt.group_size // 2) * d
        if qt.payload.numel() != expected:
            raise ValueError(
                f"Per-channel INT4 payload size {qt.payload.numel()} != expected {expected}"
            )
        lo = (qt.payload & 0x0F).to(torch.float32)
        hi = ((qt.payload >> 4) & 0x0F).to(torch.float32)
        # Stack the two time lanes inside each packed byte, then restore time order.
        unpacked = torch.stack((lo, hi), dim=-2).reshape(
            b, h, n_groups, qt.group_size, d
        )
        out = unpacked * scale_f + zp_f
        return out.reshape(b, h, t, d).to(qt.orig_dtype)

    raise ValueError(f"Unsupported bits={qt.bits}")


def dequantize_kv_tensor(qt: QuantizedTensor) -> torch.Tensor:
    """Reconstruct `[B, Hkv, T, D]` KV tensor from its quantized payload and scale metadata."""
    if qt.quant_axis == "per_channel":
        return dequantize_kv_per_channel(qt)

    if qt.bits == 8:
        out = qt.payload.to(torch.float32) * qt.scale.to(torch.float32)
        return out.to(qt.orig_dtype)

    if qt.bits == 4:
        assert qt.zero_point is not None
        b, h, t, d = qt.orig_shape
        n_groups = d // qt.group_size
        lo = (qt.payload & 0x0F).to(torch.float32)
        hi = ((qt.payload >> 4) & 0x0F).to(torch.float32)
        unpacked = torch.stack((lo, hi), dim=-1).reshape(b, h, t, n_groups, qt.group_size)
        scale_f = qt.scale.to(torch.float32).unsqueeze(-1)
        zp_f = qt.zero_point.to(torch.float32).unsqueeze(-1)
        out = (unpacked * scale_f + zp_f).reshape(b, h, t, d)
        return out.to(qt.orig_dtype)

    raise ValueError(f"Unsupported bits={qt.bits}")


@dataclass
class _LayerQuantEntry:
    k_quant: QuantizedTensor | None = None
    v_quant: QuantizedTensor | None = None
    k_sink: torch.Tensor | None = None
    v_sink: torch.Tensor | None = None
    k_recent: torch.Tensor | None = None
    v_recent: torch.Tensor | None = None
    num_tokens: int = 0
    num_quantized_tokens: int = 0
    sink_tokens: int = 0
    orig_dtype_bytes: int = 2
    head_dim_k: int = 0
    head_dim_v: int = 0
    num_kv_heads: int = 0
    batch_size: int = 0

    @property
    def quantized_payload_bytes(self) -> int:
        total = 0
        if self.k_quant is not None:
            total += self.k_quant.payload_bytes
        if self.v_quant is not None:
            total += self.v_quant.payload_bytes
        return total

    @property
    def residual_bytes(self) -> int:
        total = 0
        for tensor in (self.k_sink, self.v_sink, self.k_recent, self.v_recent):
            if tensor is not None:
                total += int(tensor.numel() * tensor.element_size())
        return total

    @property
    def payload_bytes(self) -> int:
        return self.quantized_payload_bytes + self.residual_bytes

    @property
    def metadata_bytes(self) -> int:
        total = 0
        if self.k_quant is not None:
            total += self.k_quant.metadata_bytes
        if self.v_quant is not None:
            total += self.v_quant.metadata_bytes
        return total

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.metadata_bytes

    @property
    def baseline_bf16_bytes(self) -> int:
        return (
            self.batch_size
            * self.num_kv_heads
            * self.num_tokens
            * (self.head_dim_k + self.head_dim_v)
            * self.orig_dtype_bytes
        )

    @property
    def quantized_tokens(self) -> int:
        return self.batch_size * self.num_quantized_tokens

    @property
    def residual_tokens(self) -> int:
        return self.batch_size * (self.num_tokens - self.num_quantized_tokens)


class QuantizedKVCache:
    """Physical per-layer quantized KV cache with exact payload + scale byte accounting."""

    def __init__(self, config: QuantizedKVConfig) -> None:
        config.validate()
        self.config = config
        self._layers: dict[int, _LayerQuantEntry] = {}
        self.peak_total_bytes: int = 0
        self.peak_payload_bytes: int = 0
        self.peak_metadata_bytes: int = 0

    def clear(self) -> None:
        self._layers.clear()

    def causal_quantized_end(self, tk: int, reference_position: int) -> int:
        """Largest group-aligned exclusive end that is causally safe for `reference_position`.

        Groups start at `sink_tokens` and are aligned as `sink_tokens + m * group_size`.
        Only groups strictly ending at or before `reference_position - quantize_recent_window`
        qualify; the result is always at least `sink_tokens` and at most `tk`.
        """
        tk = int(tk)
        if tk <= 0:
            return 0
        sink = min(int(self.config.sink_tokens), tk)
        g = max(1, int(self.config.group_size))
        w = max(0, int(self.config.quantize_recent_window))
        start = max(0, int(reference_position))
        bound = max(sink, start - w)
        if bound <= sink:
            return sink
        return min(tk, sink + ((bound - sink) // g) * g)

    def store_and_dequantize(
        self, layer_idx: int, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store K/V in quantized form (optional uncompressed recent window) and return reconstructed K/V.

        In legacy (`per_token`, no sink, symmetric bits) mode this is the original Phase 6c path.
        In KIVI mode it delegates to `store_and_dequantize_causal` with the decode boundary
        `tk - quantize_recent_window`.
        """
        if self.config.is_kivi:
            tk = int(key.shape[2])
            return self.store_and_dequantize_causal(
                layer_idx,
                key,
                value,
                quantized_end=self.causal_quantized_end(tk, tk),
            )

        b, hkv, tk, dk = key.shape
        dv = value.shape[-1]
        w = self.config.quantize_recent_window
        q_len = max(0, tk - w)

        k_quant: QuantizedTensor | None = None
        v_quant: QuantizedTensor | None = None
        k_recent: torch.Tensor | None = None
        v_recent: torch.Tensor | None = None

        if q_len > 0:
            k_quant = quantize_kv_tensor(
                key[:, :, :q_len, :],
                bits=self.config.bits,
                group_size=self.config.group_size,
                scale_dtype=self.config.torch_scale_dtype,
            )
            v_quant = quantize_kv_tensor(
                value[:, :, :q_len, :],
                bits=self.config.bits,
                group_size=self.config.group_size,
                scale_dtype=self.config.torch_scale_dtype,
            )
        if q_len < tk:
            k_recent = key[:, :, q_len:, :].detach().clone()
            v_recent = value[:, :, q_len:, :].detach().clone()

        self._layers[int(layer_idx)] = _LayerQuantEntry(
            k_quant=k_quant,
            v_quant=v_quant,
            k_recent=k_recent,
            v_recent=v_recent,
            num_tokens=tk,
            num_quantized_tokens=q_len,
            sink_tokens=0,
            orig_dtype_bytes=key.element_size(),
            head_dim_k=dk,
            head_dim_v=dv,
            num_kv_heads=hkv,
            batch_size=b,
        )
        self._update_peaks()

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if k_quant is not None and v_quant is not None:
            k_parts.append(dequantize_kv_tensor(k_quant))
            v_parts.append(dequantize_kv_tensor(v_quant))
        if k_recent is not None and v_recent is not None:
            k_parts.append(k_recent)
            v_parts.append(v_recent)
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def store_and_dequantize_causal(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        quantized_end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store only the causally safe `[sink_tokens, quantized_end)` region quantized.

        Tokens in `[0, sink_tokens)` and `[quantized_end, tk)` stay full precision. The caller
        is responsible for choosing `quantized_end` such that every group ends at or before
        the reference query position minus the recent window.
        """
        b, hkv, tk, dk = key.shape
        dv = value.shape[-1]
        sink = min(max(int(self.config.sink_tokens), 0), int(tk))
        q_end = max(sink, min(int(quantized_end), int(tk)))
        q_len = q_end - sink
        g = int(self.config.group_size)

        if q_len > 0:
            if self.config.key_quant_axis == "per_channel" and q_len % g != 0:
                raise ValueError(
                    f"Key per-channel quantization needs aligned groups: length={q_len}, "
                    f"group_size={g}"
                )
            if self.config.value_quant_axis == "per_channel" and q_len % g != 0:
                raise ValueError(
                    f"Value per-channel quantization needs aligned groups: length={q_len}, "
                    f"group_size={g}"
                )

        k_quant: QuantizedTensor | None = None
        v_quant: QuantizedTensor | None = None
        k_sink: torch.Tensor | None = None
        v_sink: torch.Tensor | None = None
        k_tail: torch.Tensor | None = None
        v_tail: torch.Tensor | None = None

        if q_len > 0:
            k_slice = key[:, :, sink:q_end, :]
            v_slice = value[:, :, sink:q_end, :]
            if self.config.key_quant_axis == "per_channel":
                k_quant = quantize_kv_per_channel(
                    k_slice,
                    bits=self.config.effective_key_bits,
                    group_size=g,
                    scale_dtype=self.config.torch_scale_dtype,
                )
            else:
                k_quant = quantize_kv_tensor(
                    k_slice,
                    bits=self.config.effective_key_bits,
                    group_size=g,
                    scale_dtype=self.config.torch_scale_dtype,
                )
            if self.config.value_quant_axis == "per_channel":
                v_quant = quantize_kv_per_channel(
                    v_slice,
                    bits=self.config.effective_value_bits,
                    group_size=g,
                    scale_dtype=self.config.torch_scale_dtype,
                )
            else:
                v_quant = quantize_kv_tensor(
                    v_slice,
                    bits=self.config.effective_value_bits,
                    group_size=g,
                    scale_dtype=self.config.torch_scale_dtype,
                )
            if sink > 0:
                k_sink = key[:, :, :sink, :].detach().clone()
                v_sink = value[:, :, :sink, :].detach().clone()
            if q_end < tk:
                k_tail = key[:, :, q_end:, :].detach().clone()
                v_tail = value[:, :, q_end:, :].detach().clone()
        else:
            # Nothing qualifies: keep the entire sequence in the original dtype.
            k_tail = key.detach().clone()
            v_tail = value.detach().clone()

        self._layers[int(layer_idx)] = _LayerQuantEntry(
            k_quant=k_quant,
            v_quant=v_quant,
            k_sink=k_sink,
            v_sink=v_sink,
            k_recent=k_tail,
            v_recent=v_tail,
            num_tokens=tk,
            num_quantized_tokens=q_len,
            sink_tokens=sink,
            orig_dtype_bytes=key.element_size(),
            head_dim_k=dk,
            head_dim_v=dv,
            num_kv_heads=hkv,
            batch_size=b,
        )
        self._update_peaks()

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if k_sink is not None and v_sink is not None:
            k_parts.append(k_sink)
            v_parts.append(v_sink)
        if k_quant is not None and v_quant is not None:
            k_parts.append(dequantize_kv_tensor(k_quant))
            v_parts.append(dequantize_kv_tensor(v_quant))
        if k_tail is not None and v_tail is not None:
            k_parts.append(k_tail)
            v_parts.append(v_tail)
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def _update_peaks(self) -> None:
        p = sum(e.payload_bytes for e in self._layers.values())
        m = sum(e.metadata_bytes for e in self._layers.values())
        tot = p + m
        if tot > self.peak_total_bytes:
            self.peak_total_bytes = tot
            self.peak_payload_bytes = p
            self.peak_metadata_bytes = m

    def summary(self) -> dict[str, Any]:
        payload_b = sum(e.payload_bytes for e in self._layers.values())
        meta_b = sum(e.metadata_bytes for e in self._layers.values())
        total_b = payload_b + meta_b
        base_b = sum(e.baseline_bf16_bytes for e in self._layers.values())
        quantized_payload_b = sum(e.quantized_payload_bytes for e in self._layers.values())
        residual_b = sum(e.residual_bytes for e in self._layers.values())
        representative = max(
            self._layers.values(),
            key=lambda e: e.num_tokens * e.batch_size,
            default=None,
        )
        tokens = (
            representative.num_tokens * representative.batch_size
            if representative is not None
            else 0
        )
        quantized_tokens = (
            representative.quantized_tokens if representative is not None else 0
        )
        residual_tokens = (
            representative.residual_tokens if representative is not None else 0
        )
        kb = self.config.effective_key_bits
        vb = self.config.effective_value_bits
        kv_mode = (
            f"quantized_kivi_k{kb}v{vb}"
            if self.config.is_kivi
            else f"quantized_int{self.config.bits}"
        )
        # Token counts are per-sequence values from the deepest tracked layer; byte counts
        # are summed over every tracked layer (matching the physical cache footprint).
        return {
            "kv_mode": kv_mode,
            "bits": self.config.bits,
            "key_bits": kb,
            "value_bits": vb,
            "key_quant_axis": self.config.key_quant_axis,
            "value_quant_axis": self.config.value_quant_axis,
            "group_size": self.config.group_size,
            "scale_dtype": self.config.scale_dtype,
            "quantize_recent_window": self.config.quantize_recent_window,
            "sink_tokens": self.config.sink_tokens,
            "num_layers": len(self._layers),
            "tokens_cached": tokens,
            "quantized_tokens": quantized_tokens,
            "residual_tokens": residual_tokens,
            "payload_bytes": payload_b,
            "quantized_payload_bytes": quantized_payload_b,
            "residual_bytes": residual_b,
            "metadata_bytes": meta_b,
            "total_bytes": total_b,
            "uncompressed_kv_bytes": base_b,
            "baseline_bytes": base_b,
            "kv_bytes_per_token": (total_b / tokens) if tokens > 0 else None,
            "baseline_kv_bytes_per_token": (base_b / tokens) if tokens > 0 else None,
            "compression_ratio": (base_b / total_b) if total_b > 0 else None,
            "peak_total_bytes": self.peak_total_bytes,
            "peak_payload_bytes": self.peak_payload_bytes,
            "peak_metadata_bytes": self.peak_metadata_bytes,
        }


class QuantizedKVBackend:
    """Backend wrapper applying Phase 6c KV quantization independently of sparse selection.

    Legacy configurations keep the original single-call per-token path. KIVI configurations
    (per-channel Key and/or sink+temporal asymmetry) evaluate Prefill in causal query chunks:
    chunk `[start, end)` may only use Key groups ending <= `start - quantize_recent_window`,
    while `[quantized_end, tk)` stays full precision. This guarantees that no future token
    can influence a prefix output through per-channel scale aggregation.
    """

    def __init__(
        self,
        inner_backend: Callable[..., AttentionOutput],
        config: QuantizedKVConfig,
        *,
        target_layers: set[int] | None = None,
    ) -> None:
        config.validate()
        self.inner_backend = inner_backend
        self.config = config
        self.target_layers = set(target_layers) if target_layers is not None else None
        self.kv_cache = QuantizedKVCache(config)

    def _with_kv(
        self,
        inputs: AttentionInputs,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        query: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        request_id: str | None = None,
        indexer_state: Any | None = None,
        candidate_state: Any | None = None,
    ) -> AttentionInputs:
        return AttentionInputs(
            query=inputs.query if query is None else query,
            key=key,
            value=value,
            query_positions=(
                inputs.query_positions if query_positions is None else query_positions
            ),
            key_positions=inputs.key_positions,
            valid_mask=inputs.valid_mask if valid_mask is None else valid_mask,
            scaling=inputs.scaling,
            layer_idx=inputs.layer_idx,
            hidden_states=(
                inputs.hidden_states if hidden_states is None else hidden_states
            ),
            doc_ids=inputs.doc_ids if doc_ids is None else doc_ids,
            indexer_state=(
                inputs.indexer_state if indexer_state is None else indexer_state
            ),
            candidate_state=(
                inputs.candidate_state if candidate_state is None else candidate_state
            ),
            request_id=inputs.request_id if request_id is None else request_id,
            dropout_p=inputs.dropout_p,
            training=inputs.training,
            return_attn_probs=inputs.return_attn_probs,
        )

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        lid = int(inputs.layer_idx)
        if self.target_layers is not None and lid not in self.target_layers:
            return self.inner_backend(inputs, query_chunk_size=query_chunk_size, observer=observer)

        if not self.config.is_kivi:
            k_deq, v_deq = self.kv_cache.store_and_dequantize(lid, inputs.key, inputs.value)
            return self.inner_backend(
                self._with_kv(inputs, k_deq, v_deq),
                query_chunk_size=query_chunk_size,
                observer=observer,
            )

        tq = int(inputs.query.shape[2])
        tk = int(inputs.key.shape[2])

        if tq <= 1:
            # Decode: completed groups ending at <= tk - recent_window are safe. In normal
            # autoregressive decode q_pos == tk - 1, so this is exactly `tk - w`. For an
            # earlier single-query evaluation against a longer Key list we clamp the
            # reference to `q_pos + 1` so future tokens can never affect its prefix scales.
            valid_q = inputs.query_positions[inputs.query_positions >= 0]
            ref = (
                min(tk, int(valid_q.min().item()) + 1)
                if valid_q.numel() > 0
                else 0
            )
            quantized_end = self.kv_cache.causal_quantized_end(tk, ref)
            k_eff, v_eff = self.kv_cache.store_and_dequantize_causal(
                lid, inputs.key, inputs.value, quantized_end
            )
            return self.inner_backend(
                self._with_kv(inputs, k_eff, v_eff),
                query_chunk_size=query_chunk_size,
                observer=observer,
            )

        w = int(self.config.quantize_recent_window)
        g = max(1, int(self.config.group_size))
        if w > 0:
            step = min(int(query_chunk_size or 256), max(1, w))
        else:
            step = g
        step = max(1, step)
        n_chunks = (tq + step - 1) // step

        if n_chunks <= 1:
            # A single causal range: quantize only what is safe for its earliest query.
            valid_q = inputs.query_positions[inputs.query_positions >= 0]
            ref = int(valid_q.min().item()) if valid_q.numel() > 0 else 0
            quantized_end = self.kv_cache.causal_quantized_end(tk, ref)
            k_eff, v_eff = self.kv_cache.store_and_dequantize_causal(
                lid, inputs.key, inputs.value, quantized_end
            )
            return self.inner_backend(
                self._with_kv(inputs, k_eff, v_eff),
                query_chunk_size=query_chunk_size,
                observer=observer,
            )

        b, hq, _, _d = inputs.query.shape
        dv = inputs.value.shape[-1]
        out_full = torch.empty(
            (b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device
        )
        pos_chunks: list[torch.Tensor] = []
        attn_chunks: list[torch.Tensor] = []

        # Mirror `CompressedKVBackend`'s opt-in Indexer cache scope so wrapped Indexer-backed
        # backends (Phase5Reuse / HierarchicalSparse / IndexedSparse) accept incremental appends.
        indexer_state = inputs.indexer_state
        candidate_state = inputs.candidate_state
        chunked_indexer = False
        if inputs.hidden_states is not None:
            if indexer_state is None and tq == tk:
                indexer_state = IndexerKVCache()
            if isinstance(indexer_state, IndexerKVCache):
                indexer_state.begin_chunked_prefill(lid, tk)
                chunked_indexer = True
            if candidate_state is None:
                candidate_state = CandidateCache()
        base_request_id = str(inputs.request_id) if inputs.request_id else "default"
        chunked_candidates = inputs.hidden_states is not None
        try:
            for s in range(0, tq, step):
                e = min(tq, s + step)
                q_pos_c = inputs.query_positions[:, s:e]
                valid_q = q_pos_c[q_pos_c >= 0]
                ref = int(valid_q.min().item()) if valid_q.numel() > 0 else 0
                quantized_end = self.kv_cache.causal_quantized_end(tk, ref)
                k_eff, v_eff = self.kv_cache.store_and_dequantize_causal(
                    lid, inputs.key, inputs.value, quantized_end
                )
                sub_request_id = (
                    f"{base_request_id}#kvchunk{s}_{e}"
                    if chunked_candidates
                    else inputs.request_id
                )
                sub_inputs = self._with_kv(
                    inputs,
                    k_eff,
                    v_eff,
                    query=inputs.query[:, :, s:e, :],
                    query_positions=q_pos_c,
                    valid_mask=inputs.valid_mask[:, s:e, :],
                    hidden_states=(
                        inputs.hidden_states[:, s:e, :]
                        if inputs.hidden_states is not None
                        else None
                    ),
                    doc_ids=(inputs.doc_ids[:, s:e] if inputs.doc_ids is not None else None),
                    request_id=sub_request_id,
                    indexer_state=indexer_state,
                    candidate_state=candidate_state,
                )
                sub_out = self.inner_backend(
                    sub_inputs, query_chunk_size=None, observer=observer
                )
                out_full[:, :, s:e, :] = sub_out.output
                if sub_out.selected_positions is not None:
                    pos_chunks.append(sub_out.selected_positions)
                if (
                    inputs.return_attn_probs
                    and sub_out.diagnostics.get("attn_weights") is not None
                ):
                    attn_chunks.append(sub_out.diagnostics["attn_weights"])
        finally:
            if chunked_indexer and isinstance(indexer_state, IndexerKVCache):
                indexer_state.end_chunked_prefill(lid)

        # Record the final sequence state for exact memory reporting. Use the last query's
        # decode-equivalent boundary (`max_q_pos + 1 - w`), never tokens beyond it, so a
        # chunked prefill evaluated against a longer Key list cannot report future groups.
        valid_all = inputs.query_positions[inputs.query_positions >= 0]
        final_ref = (
            min(tk, int(valid_all.max().item()) + 1) if valid_all.numel() > 0 else 0
        )
        self.kv_cache.store_and_dequantize_causal(
            lid,
            inputs.key,
            inputs.value,
            self.kv_cache.causal_quantized_end(tk, final_ref),
        )
        return AttentionOutput(
            output=out_full,
            selected_positions=torch.cat(pos_chunks, dim=1) if pos_chunks else None,
            diagnostics={
                "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks else None
            },
        )


# Compatibility alias used by audit notes / external callers.
QuantizedKVAttentionBackend = QuantizedKVBackend
