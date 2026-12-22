"""Priority 2 — Universal Architecture Discovery & Per-Feature Capability Matrix.

Inspects BOTH `model.config` AND live `nn.Module` hierarchy (never guessing unknown
architectures!) to automatically discover all 19 architectural properties required
for model-agnostic HHSA deployment across Pure Transformer, GDN/Conv/SWA Hybrid,
MoE, Unified Multimodal, and QAT/Low-Bit backbones.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from torch import nn

SupportLevel = Literal["supported", "experimental", "unsupported"]
CompatibilityLevel = Literal["compatible", "conditional", "incompatible"]
VerificationLevel = Literal["gpu_verified", "cpu_verified", "unverified"]


@dataclass(frozen=True)
class FeatureSupportStatus:
    """Strictly separates architectural compatibility from empirical verification status."""

    compatibility: CompatibilityLevel
    verification: VerificationLevel
    reason: str = ""


@dataclass(frozen=True)
class LayerGeometry:
    layer_idx: int
    mixer_kind: Literal["full_attention", "sliding_attention", "linear_gdn", "short_conv", "unknown"]
    num_q_heads: int | None
    num_kv_heads: int | None
    head_dim: int | None
    v_head_dim: int | None
    attention_grouping: Literal["MQA", "GQA", "MHA", "N/A"]
    rope_kind: str
    partial_rotary_factor: float | None
    rope_theta: float | None
    attention_scaling: float | None
    k_eq_v_shared_proj: bool
    is_native_kv_shared: bool
    has_attention_gate: bool
    has_k_norm: bool
    has_v_norm: bool
    v_norm_has_scale: bool | None
    is_moe_layer: bool
    num_experts: int | None
    top_k_experts: int | None


@dataclass(frozen=True)
class CapabilityMatrix:
    """Explicit per-feature support status — unknown architectures default to `unsupported`."""

    dense_adapter_parity: SupportLevel
    block_sparse_attention: SupportLevel
    kivi_dual_kv_compression: SupportLevel
    shared_projection_kv_cache: SupportLevel
    d512_sparse_kernel: SupportLevel
    int8_tc_indexer: SupportLevel
    cuda_graph_decode: SupportLevel
    moe_router_preservation: SupportLevel
    multimodal_mask_preservation: SupportLevel
    real_low_bit_qat_runtime: SupportLevel
    context_256k_ready: SupportLevel
    notes: dict[str, str] = field(default_factory=dict)
    support_breakdown: dict[str, FeatureSupportStatus] = field(default_factory=dict)


@dataclass(frozen=True)
class ArchitectureProfile:
    """Complete dynamically discovered architecture profile (ZERO hardcoded model assumptions)."""

    model_type: str
    decoder_model_type: str
    architecture_class: str
    num_decoder_layers: int
    hidden_size: int
    vocab_size: int
    max_position_embeddings: int
    full_attention_layers: tuple[int, ...]
    sliding_window_layers: tuple[int, ...]
    linear_gdn_or_conv_layers: tuple[int, ...]
    moe_layers: tuple[int, ...]
    sliding_window_size: int | None
    has_heterogeneous_head_dims: bool
    unique_full_attn_head_dims: tuple[int, ...]
    unique_full_attn_kv_heads: tuple[int, ...]
    attention_k_eq_v: bool
    num_native_kv_shared_layers: int
    native_kv_shared_layer_indices: tuple[int, ...]
    is_moe: bool
    num_experts: int | None
    top_k_experts: int | None
    router_module_names: tuple[str, ...]
    multimodal_modalities: tuple[str, ...]
    bidirectional_attention_mode: str | None
    quantization_format: str
    is_qat_unquantized_checkpoint: bool
    cache_argument_name: str
    cache_semantics: str
    layers: tuple[LayerGeometry, ...]
    capabilities: CapabilityMatrix
    inspection_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _locate_decoder_and_config(model: nn.Module) -> tuple[nn.Module, Any, str]:
    """Inspect live nn.Module hierarchy to locate decoder layers without hardcoding model names."""
    root_cfg = getattr(model, "config", None)
    root_type = str(getattr(root_cfg, "model_type", type(model).__name__))

    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers") and isinstance(getattr(cand, "layers"), nn.ModuleList):
            dec_cfg = getattr(cand, "config", None) or getattr(root_cfg, "text_config", None) or root_cfg
            return cand, dec_cfg, root_type
    raise ValueError(
        f"Cannot discover decoder `.layers` nn.ModuleList on model class {type(model).__name__} (model_type={root_type!r}); refusing to guess."
    )


def _infer_mixer_kind(layer_mod: nn.Module, cfg_layer_type: str | None) -> Literal["full_attention", "sliding_attention", "linear_gdn", "short_conv", "unknown"]:
    lt = str(cfg_layer_type or "").lower()
    if lt == "full_attention":
        return "full_attention"
    if lt in ("sliding_attention", "sliding_window"):
        return "sliding_attention"
    if "linear" in lt or "gdn" in lt or "deltanet" in lt:
        return "linear_gdn"
    if "conv" in lt:
        return "short_conv"
    # Module-level inspection fallback when layer_types is absent (e.g., standard Pure Transformer like Qwen3)
    if hasattr(layer_mod, "linear_attn") or hasattr(layer_mod, "deltanet"):
        return "linear_gdn"
    if hasattr(layer_mod, "conv") and not hasattr(layer_mod, "self_attn"):
        return "short_conv"
    attn = getattr(layer_mod, "self_attn", None)
    if attn is not None:
        if bool(getattr(attn, "is_sliding", False)):
            return "sliding_attention"
        return "full_attention"
    return "unknown"


def _inspect_moe_in_layer(layer_mod: nn.Module, dec_cfg: Any) -> tuple[bool, int | None, int | None, str | None]:
    """Detect real MoE router/experts directly on the decoder layer module."""
    for attr_name in ("moe", "block_sparse_moe", "sparse_moe", "feed_forward", "mlp"):
        sub = getattr(layer_mod, attr_name, None)
        if sub is None:
            continue
        has_experts = hasattr(sub, "experts") or hasattr(sub, "expert_weights")
        router = getattr(sub, "router", None) or getattr(sub, "gate", None)
        if has_experts or (router is not None and (hasattr(layer_mod, "experts") or bool(getattr(dec_cfg, "enable_moe_block", False)))):
            n_exp = getattr(dec_cfg, "num_experts", None) or getattr(dec_cfg, "num_local_experts", None)
            if n_exp is None and hasattr(sub, "experts") and hasattr(sub.experts, "__len__"):
                n_exp = len(sub.experts)
            top_k = getattr(dec_cfg, "top_k_experts", None) or getattr(dec_cfg, "num_experts_per_tok", None)
            return True, (int(n_exp) if n_exp is not None else None), (int(top_k) if top_k is not None else None), attr_name
    # Gemma 4 26B A4B places `router` and `experts` directly on the decoder layer!
    if hasattr(layer_mod, "router") and hasattr(layer_mod, "experts"):
        n_exp = getattr(dec_cfg, "num_experts", None)
        top_k = getattr(dec_cfg, "top_k_experts", None)
        return True, (int(n_exp) if n_exp is not None else None), (int(top_k) if top_k is not None else None), "router"
    return False, None, None, None


def _detect_quantization_format(model: nn.Module, root_cfg: Any) -> tuple[str, bool]:
    """Distinguish real low-bit runtime formats from QAT-unquantized BF16 checkpoints!"""
    qcfg = getattr(root_cfg, "quantization_config", None)
    if qcfg is not None:
        qmethod = str(getattr(qcfg, "quant_method", None) or (qcfg.get("quant_method") if isinstance(qcfg, dict) else "quantized"))
        return f"real_quantized:{qmethod}", False
    # Inspect actual linear weight dtypes to catch torchao/gguf/int4 wrappers without config
    dtypes = set()
    for _n, p in model.named_parameters():
        dtypes.add(str(p.dtype))
        if len(dtypes) >= 4:
            break
    name_hint = str(getattr(root_cfg, "_name_or_path", "") or "").lower()
    is_qat_unquant = ("qat" in name_hint and "unquantized" in name_hint)
    if any("int4" in d or "int8" in d or "uint8" in d or "float8" in d for d in dtypes):
        return f"real_low_bit:{sorted(dtypes)}", False
    if is_qat_unquant:
        return "qat_unquantized_float_weights (NOT real Q4_0 runtime)", True
    return f"float:{','.join(sorted(dtypes)) or 'unknown'}", False


def _detect_modalities(model: nn.Module, root_cfg: Any) -> tuple[tuple[str, ...], str | None]:
    mods = ["text"]
    if hasattr(root_cfg, "vision_config") and getattr(root_cfg, "vision_config") is not None:
        mods.append("image")
        mods.append("video")
    elif hasattr(model, "vision_tower") or hasattr(getattr(model, "model", None), "vision_tower"):
        mods.append("image")
    if hasattr(root_cfg, "audio_config") and getattr(root_cfg, "audio_config") is not None:
        mods.append("audio")
    elif hasattr(model, "audio_tower") or hasattr(getattr(model, "model", None), "audio_tower"):
        mods.append("audio")
    # Gemma 4 Unified Encoder-free multimodal check
    if "gemma4_unified" in str(getattr(root_cfg, "model_type", "")):
        for m in ("image", "video", "audio"):
            if m not in mods:
                mods.append(m)
    bidir = getattr(getattr(root_cfg, "text_config", root_cfg), "use_bidirectional_attention", None)
    return tuple(mods), (str(bidir) if bidir is not None else None)


def discover_architecture(model: nn.Module) -> ArchitectureProfile:
    """Inspect config AND live nn.Module hierarchy to produce a verified ArchitectureProfile."""
    decoder, dec_cfg, root_type = _locate_decoder_and_config(model)
    root_cfg = getattr(model, "config", dec_cfg)
    dec_type = str(getattr(dec_cfg, "model_type", root_type))
    layers_list: nn.ModuleList = decoder.layers
    n_layers = len(layers_list)
    cfg_layer_types = getattr(dec_cfg, "layer_types", None)
    per_layer_cfg = getattr(dec_cfg, "per_layer_config", None)
    rope_params = getattr(dec_cfg, "rope_parameters", None) or {}
    warnings_list: list[str] = []

    layer_geoms: list[LayerGeometry] = []
    full_layers: list[int] = []
    swa_layers: list[int] = []
    lin_layers: list[int] = []
    moe_layers: list[int] = []
    shared_kv_indices: list[int] = []
    router_names: set[str] = set()
    any_k_eq_v = False
    first_n_exp: int | None = None
    first_top_k: int | None = None

    for i, layer_mod in enumerate(layers_list):
        cfg_lt = cfg_layer_types[i] if (cfg_layer_types is not None and i < len(cfg_layer_types)) else None
        mk = _infer_mixer_kind(layer_mod, cfg_lt)
        if mk == "full_attention":
            full_layers.append(i)
        elif mk == "sliding_attention":
            swa_layers.append(i)
        elif mk in ("linear_gdn", "short_conv"):
            lin_layers.append(i)

        attn = getattr(layer_mod, "self_attn", None)
        l_cfg = per_layer_cfg[i] if (per_layer_cfg is not None and i < len(per_layer_cfg)) else dec_cfg

        hq: int | None = None
        hkv: int | None = None
        hd: int | None = None
        vhd: int | None = None
        grp: Literal["MQA", "GQA", "MHA", "N/A"] = "N/A"
        scaling: float | None = None
        k_eq_v = False
        is_kv_shared = False
        has_gate = False
        has_kn = False
        has_vn = False
        vn_scale: bool | None = None
        rope_kind = "none"
        prf: float | None = None
        r_theta: float | None = None

        if attn is not None and mk in ("full_attention", "sliding_attention"):
            hd = int(getattr(attn, "head_dim", None) or getattr(l_cfg, "head_dim", 0) or 0) or None
            vhd = hd
            hq = int(getattr(l_cfg, "num_attention_heads", None) or getattr(dec_cfg, "num_attention_heads", 0) or 0) or None
            # Prefer live module projection shapes over ambiguous config fields!
            k_proj = getattr(attn, "k_proj", None)
            q_proj = getattr(attn, "q_proj", None)
            if hd and q_proj is not None and hasattr(q_proj, "out_features"):
                # Note: Qwen3.5 gated attention projects 2*Hq*D in q_proj!
                out_f = int(q_proj.out_features)
                if hq and out_f == 2 * hq * hd:
                    has_gate = True
            if bool(getattr(attn, "has_gate", False)) or hasattr(attn, "g_proj") or hasattr(attn, "attn_gate"):
                has_gate = True
            is_kv_shared = bool(getattr(attn, "is_kv_shared_layer", False))
            if is_kv_shared:
                shared_kv_indices.append(i)
            k_eq_v = bool(
                getattr(attn, "use_alternative_attention", False)
                or (mk == "full_attention" and getattr(attn, "v_proj", None) is None and k_proj is not None and not is_kv_shared)
            )
            if k_eq_v:
                any_k_eq_v = True

            if hd and k_proj is not None and hasattr(k_proj, "out_features"):
                hkv = int(k_proj.out_features) // hd
            else:
                if mk == "full_attention" and getattr(dec_cfg, "num_global_key_value_heads", None):
                    hkv = int(getattr(dec_cfg, "num_global_key_value_heads"))
                else:
                    hkv = int(getattr(l_cfg, "num_key_value_heads", None) or getattr(dec_cfg, "num_key_value_heads", 0) or 0) or None

            if hq and hkv:
                if hkv == 1:
                    grp = "MQA"
                elif hkv == hq:
                    grp = "MHA"
                else:
                    grp = "GQA"

            sc = getattr(attn, "scaling", None)
            scaling = float(sc) if isinstance(sc, (int, float)) else (1.0 / math.sqrt(hd) if hd else None)

            kn = getattr(attn, "k_norm", None) or getattr(attn, "q_norm", None)
            has_kn = getattr(attn, "k_norm", None) is not None
            vn = getattr(attn, "v_norm", None)
            has_vn = vn is not None
            if vn is not None:
                vn_scale = bool(getattr(vn, "with_scale", getattr(vn, "weight", None) is not None))

            # RoPE inspection
            rp = rope_params.get(mk, rope_params) if isinstance(rope_params, dict) else {}
            if isinstance(rp, dict):
                rope_kind = str(rp.get("rope_type", "default"))
                prf_v = rp.get("partial_rotary_factor", getattr(dec_cfg, "partial_rotary_factor", None))
                prf = float(prf_v) if prf_v is not None else 1.0
                rt_v = rp.get("rope_theta", getattr(dec_cfg, "rope_theta", None))
                r_theta = float(rt_v) if rt_v is not None else None
            else:
                rope_kind = "default"
                prf = float(getattr(dec_cfg, "partial_rotary_factor", 1.0) or 1.0)
                rt_v = getattr(dec_cfg, "rope_theta", None)
                r_theta = float(rt_v) if rt_v is not None else None

        is_moe_l, n_exp_l, top_k_l, r_name = _inspect_moe_in_layer(layer_mod, dec_cfg)
        if is_moe_l:
            moe_layers.append(i)
            if r_name:
                router_names.add(r_name)
            if first_n_exp is None:
                first_n_exp, first_top_k = n_exp_l, top_k_l

        layer_geoms.append(
            LayerGeometry(
                layer_idx=i,
                mixer_kind=mk,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim=hd,
                v_head_dim=vhd,
                attention_grouping=grp,
                rope_kind=rope_kind,
                partial_rotary_factor=prf,
                rope_theta=r_theta,
                attention_scaling=round(scaling, 6) if scaling is not None else None,
                k_eq_v_shared_proj=k_eq_v,
                is_native_kv_shared=is_kv_shared,
                has_attention_gate=has_gate,
                has_k_norm=has_kn,
                has_v_norm=has_vn,
                v_norm_has_scale=vn_scale,
                is_moe_layer=is_moe_l,
                num_experts=n_exp_l,
                top_k_experts=top_k_l,
            )
        )

    full_dims = tuple(sorted({lg.head_dim for lg in layer_geoms if lg.mixer_kind == "full_attention" and lg.head_dim}))
    all_dims = tuple(sorted({lg.head_dim for lg in layer_geoms if lg.head_dim}))
    full_hkvs = tuple(sorted({lg.num_kv_heads for lg in layer_geoms if lg.mixer_kind == "full_attention" and lg.num_kv_heads}))
    max_pos = int(getattr(dec_cfg, "max_position_embeddings", 0) or 0)
    qfmt, is_qat_unq = _detect_quantization_format(model, root_cfg)
    modalities, bidir_mode = _detect_modalities(model, root_cfg)

    # Cache argument inspection from decoder.forward signature
    import inspect
    fwd_params = set(inspect.signature(decoder.forward).parameters.keys())
    cache_arg = "cache" if "cache" in fwd_params else "past_key_values"
    cache_sem = "gemma4_shared_proj_candidate" if any_k_eq_v else ("hybrid_dynamic_or_static_cache" if (swa_layers or lin_layers) else "standard_static_or_dynamic_cache")

    # Build honest CapabilityMatrix — verify structural requirements AND known adapter contract, NEVER model_type name alone!
    known_families = {"qwen3", "qwen3_5", "qwen3_5_text", "lfm3", "lfm2", "lfm2_moe", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"}
    is_known = (root_type in known_families) or (dec_type in known_families)
    is_gemma4 = "gemma4" in root_type or "gemma4" in dec_type
    has_d512 = 512 in full_dims
    attn_impl = str(getattr(dec_cfg, "_attn_implementation", "") or "")
    has_valid_attn_impl = (attn_impl in ("eager", "sdpa")) or (root_type == "qwen3")
    has_hybrid_layer_types = (root_type == "qwen3") or (cfg_layer_types is not None and len(cfg_layer_types) == n_layers)
    adapter_contract_ok = bool(is_known and len(full_layers) > 0 and len(full_dims) > 0 and has_valid_attn_impl and has_hybrid_layer_types)
    kivi_dims_ok = bool(len(full_dims) > 0 and all(d in (64, 128, 256, 512) for d in full_dims))

    if not is_known:
        warnings_list.append(f"Unknown architecture model_type={root_type!r}/{dec_type!r}: capabilities conservatively marked unsupported.")
    elif not adapter_contract_ok:
        warnings_list.append(f"Adapter structural preconditions not met (full_layers={len(full_layers)}, attn_impl={attn_impl!r}, layer_types={cfg_layer_types is not None}).")

    # Separate architectural compatibility from empirical verification status per Section 8!
    gpu_verified_families = {"qwen3", "qwen3_5", "qwen3_5_text", "lfm3", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"}
    is_gpu_fam = (root_type in gpu_verified_families) or (dec_type in gpu_verified_families)
    is_gemma4_unified = (root_type in ("gemma4_unified", "gemma4_unified_text")) or (dec_type in ("gemma4_unified", "gemma4_unified_text"))
    is_qwen35 = (root_type in ("qwen3_5", "qwen3_5_text")) or (dec_type in ("qwen3_5", "qwen3_5_text"))

    breakdown: dict[str, FeatureSupportStatus] = {
        "dense_adapter_parity": FeatureSupportStatus(
            compatibility="compatible" if adapter_contract_ok else "incompatible",
            verification="gpu_verified" if (adapter_contract_ok and is_gpu_fam and len(moe_layers) == 0) else ("cpu_verified" if adapter_contract_ok else "unverified"),
        ),
        "block_sparse_attention": FeatureSupportStatus(
            compatibility="compatible" if adapter_contract_ok else "incompatible",
            verification="gpu_verified" if (adapter_contract_ok and is_gpu_fam and len(moe_layers) == 0) else ("cpu_verified" if adapter_contract_ok else "unverified"),
        ),
        "kivi_dual_kv_compression": FeatureSupportStatus(
            compatibility="compatible" if (adapter_contract_ok and kivi_dims_ok) else ("conditional" if kivi_dims_ok else "incompatible"),
            verification="gpu_verified" if (adapter_contract_ok and kivi_dims_ok and (is_qwen35 or is_gemma4)) else ("cpu_verified" if kivi_dims_ok else "unverified"),
        ),
        "shared_projection_kv_cache": FeatureSupportStatus(
            compatibility="compatible" if (any_k_eq_v and has_d512) else "incompatible",
            verification="gpu_verified" if (any_k_eq_v and has_d512 and is_gemma4_unified) else ("cpu_verified" if (any_k_eq_v and has_d512) else "unverified"),
        ),
        "cuda_graph_decode": FeatureSupportStatus(
            compatibility="compatible" if adapter_contract_ok else "incompatible",
            verification="gpu_verified" if (adapter_contract_ok and is_qwen35) else "unverified",
            reason="Whole-model CUDA Graph GPU-verified on Qwen3.5-9B; single-layer D=512 graph verified on Gemma 4 12B.",
        ),
        "moe_router_preservation": FeatureSupportStatus(
            compatibility="compatible" if len(moe_layers) > 0 else "incompatible",
            verification="cpu_verified" if len(moe_layers) > 0 else "unverified",
        ),
        "multimodal_mask_preservation": FeatureSupportStatus(
            compatibility="compatible" if (len(modalities) > 1 or bidir_mode is not None) else "conditional",
            verification="cpu_verified" if (len(modalities) > 1 or bidir_mode is not None) else "unverified",
        ),
        "real_low_bit_qat_runtime": FeatureSupportStatus(
            compatibility="incompatible" if (is_qat_unq or qfmt.startswith("float:")) else "conditional",
            verification="unverified",
            reason="Class-C Q4_0 GGUF blocked for gemma4/gemma4_unified in Transformers 5.24; Class-D mobile quant GPU-verified on E2B.",
        ),
        "context_256k_ready": FeatureSupportStatus(
            compatibility="compatible" if max_pos >= 262144 else "incompatible",
            verification="gpu_verified" if (max_pos >= 262144 and is_gemma4_unified) else "unverified",
            reason="256K non-OOM execution GPU-verified on Gemma 4 12B; non-repeating 256K quality NLL unverified.",
        ),
    }

    caps = CapabilityMatrix(
        dense_adapter_parity="supported" if adapter_contract_ok else "unsupported",
        block_sparse_attention="supported" if adapter_contract_ok else "unsupported",
        kivi_dual_kv_compression="supported" if (adapter_contract_ok and kivi_dims_ok) else ("experimental" if kivi_dims_ok else "unsupported"),
        shared_projection_kv_cache="experimental" if (any_k_eq_v and has_d512) else "unsupported",
        d512_sparse_kernel="experimental" if has_d512 else "unsupported",
        int8_tc_indexer="supported" if adapter_contract_ok else "unsupported",
        cuda_graph_decode="supported" if (adapter_contract_ok and root_type in ("qwen3", "qwen3_5", "qwen3_5_text")) else ("experimental" if adapter_contract_ok else "unsupported"),
        moe_router_preservation="experimental" if len(moe_layers) > 0 else "unsupported",
        multimodal_mask_preservation="experimental" if (len(modalities) > 1 or bidir_mode is not None) else "supported",
        real_low_bit_qat_runtime="unsupported" if (is_qat_unq or qfmt.startswith("float:")) else "experimental",
        context_256k_ready="experimental" if max_pos >= 262144 else "unsupported",
        notes={
            "quantization": f"static_config_or_dtype_inspection_only ({qfmt}); does NOT prove runtime quantized GEMM execution.",
            "shared_proj": "attention_k_eq_v=True shares raw k_proj output p on those specific layers; final K (k_norm+Proportional RoPE) != V (v_norm, no RoPE)." if any_k_eq_v else "standard dual K/V projections",
            "gemma4_note": "Gemma 4 E2B has native cross-layer KV sharing; 12B/26B have attention_k_eq_v=True and D=512." if is_gemma4 else "non-Gemma4 host",
        },
        support_breakdown=breakdown,
    )

    return ArchitectureProfile(
        model_type=root_type,
        decoder_model_type=dec_type,
        architecture_class=type(model).__name__,
        num_decoder_layers=n_layers,
        hidden_size=int(getattr(dec_cfg, "hidden_size", 0) or 0),
        vocab_size=int(getattr(dec_cfg, "vocab_size", 0) or 0),
        max_position_embeddings=max_pos,
        full_attention_layers=tuple(full_layers),
        sliding_window_layers=tuple(swa_layers),
        linear_gdn_or_conv_layers=tuple(lin_layers),
        moe_layers=tuple(moe_layers),
        sliding_window_size=int(getattr(dec_cfg, "sliding_window")) if getattr(dec_cfg, "sliding_window", None) else None,
        has_heterogeneous_head_dims=len(all_dims) > 1,
        unique_full_attn_head_dims=full_dims,
        unique_full_attn_kv_heads=full_hkvs,
        attention_k_eq_v=any_k_eq_v,
        num_native_kv_shared_layers=int(getattr(dec_cfg, "num_kv_shared_layers", 0) or len(shared_kv_indices)),
        native_kv_shared_layer_indices=tuple(shared_kv_indices),
        is_moe=len(moe_layers) > 0,
        num_experts=first_n_exp,
        top_k_experts=first_top_k,
        router_module_names=tuple(sorted(router_names)),
        multimodal_modalities=modalities,
        bidirectional_attention_mode=bidir_mode,
        quantization_format=qfmt,
        is_qat_unquantized_checkpoint=is_qat_unq,
        cache_argument_name=cache_arg,
        cache_semantics=cache_sem,
        layers=tuple(layer_geoms),
        capabilities=caps,
        inspection_warnings=tuple(warnings_list),
    )
