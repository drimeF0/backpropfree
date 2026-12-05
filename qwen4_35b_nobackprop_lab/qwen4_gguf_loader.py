"""GGUF Loader & Multi-T4 / Single-T4 Hybrid Execution Utilities for Qwen4-35B-A3B-Uncensored-Q4_K_M."""

from __future__ import annotations

import gc
import inspect
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextRotaryEmbedding,
)

from gguf_quant import (
    GGUFQuantEmbedding,
    GGUFQuantExperts,
    GGUFQuantLinear,
    GGUFTensorMeta,
    QUANT_BLOCK_INFO,
    dequantize_raw_tensor,
    parse_gguf_header,
)

DEFAULT_HF_TOKENIZER_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_GGUF_PATHS = (
    Path("/tmp/models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
    Path("/content/models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
)
COMPUTE_DTYPE = torch.float16


def find_gguf_path(explicit_path: Optional[str | Path] = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"GGUF not found at {p}")
        return p
    for p in DEFAULT_GGUF_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find Qwen4 GGUF in {DEFAULT_GGUF_PATHS}")


def build_qwen4_text_config(kv: Dict[str, object]) -> Qwen4ExpTextConfig:
    n_layers = int(kv.get("qwen4exp.block_count", 40))
    rec_flags = kv.get("qwen4exp.attention.recurrent_layers")
    if rec_flags is not None:
        layer_types = ["linear_attention" if f else "indexed_attention" for f in rec_flags]
    else:
        interval = int(kv.get("qwen4exp.full_attention_interval", 4))
        layer_types = ["linear_attention" if (i + 1) % interval else "indexed_attention" for i in range(n_layers)]

    ple_layers_0idx = [int(i) for i in kv.get("qwen4exp.ple.layers", [1])]
    ple_layer_ids_1idx = [i + 1 for i in ple_layers_0idx]

    head_dim = int(kv.get("qwen4exp.attention.key_length", 256))
    rope_dim = int(kv.get("qwen4exp.rope.dimension_count", 64))
    partial_rotary = float(rope_dim) / float(head_dim)
    rope_secs = list(kv.get("qwen4exp.rope.dimension_sections", [11, 11, 10, 0]))[:3]

    cfg = Qwen4ExpTextConfig(
        vocab_size=248320,
        hidden_size=int(kv.get("qwen4exp.embedding_length", 2048)),
        num_hidden_layers=n_layers,
        num_attention_heads=int(kv.get("qwen4exp.attention.head_count", 16)),
        num_key_value_heads=int(kv.get("qwen4exp.attention.head_count_kv", 2)),
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=int(kv.get("qwen4exp.context_length", 1048576)),
        rms_norm_eps=float(kv.get("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)),
        attention_bias=False,
        attention_dropout=0.0,
        linear_conv_kernel_dim=int(kv.get("qwen4exp.ssm.conv_kernel", 4)),
        linear_key_head_dim=int(kv.get("qwen4exp.ssm.state_size", 128)),
        linear_value_head_dim=int(kv.get("qwen4exp.ssm.state_size", 128)),
        linear_num_key_heads=int(kv.get("qwen4exp.ssm.group_count", 16)),
        linear_num_value_heads=int(kv.get("qwen4exp.ssm.time_step_rank", 32)),
        moe_intermediate_size=int(kv.get("qwen4exp.expert_feed_forward_length", 512)),
        shared_expert_intermediate_size=int(kv.get("qwen4exp.expert_shared_feed_forward_length", 512)),
        num_experts=int(kv.get("qwen4exp.expert_count", 256)),
        num_experts_per_tok=int(kv.get("qwen4exp.expert_used_count", 8)),
        norm_topk_prob=True,
        output_gate_type="sigmoid",
        layer_types=layer_types,
        hc_count=int(kv.get("qwen4exp.hyper_connection.count", 4)),
        hc_lowrank=int(kv.get("qwen4exp.hyper_connection.low_rank", 256)),
        ple_layer_ids=ple_layer_ids_1idx,
        ple_embed_dim=int(kv.get("qwen4exp.embedding_length", 2048)),
        ple_conv_kernel_size=int(kv.get("qwen4exp.ple.conv_kernel", 4)),
        ngram_size=int(kv.get("qwen4exp.ple.ngram_size", 3)),
        heads_per_ngram=int(kv.get("qwen4exp.ple.heads_per_ngram", 8)),
        ngram_vocab_size_base=10_000_000,
        make_ngram_vocab_size_divisible_by=512,
        indexer_n_heads=int(kv.get("qwen4exp.attention.indexer.head_count", 4)),
        indexer_kv_heads=1,
        indexer_head_dim=int(kv.get("qwen4exp.attention.indexer.key_length", 128)),
        indexer_budget=int(kv.get("qwen4exp.attention.indexer.top_k", 2048)),
        indexer_compress_ratio=4,
        bos_token_id=int(kv.get("tokenizer.ggml.padding_token_id", 248044)),
        eos_token_id=int(kv.get("tokenizer.ggml.eos_token_id", 248046)),
        pad_token_id=int(kv.get("tokenizer.ggml.padding_token_id", 248044)),
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(kv.get("qwen4exp.rope.freq_base", 10_000_000.0)),
            "partial_rotary_factor": partial_rotary,
            "mrope_interleaved": True,
            "mrope_section": rope_secs,
        },
    )
    cfg._attn_implementation = "eager"
    return cfg


def _install_qsa_short_seq_fastpath(model: nn.Module) -> None:
    """When kv_length <= token_budget, QSAIndexer selects every visible causal token identically."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer
    if getattr(Qwen4ExpTextQSAIndexer, "_qwen4_fastpath_installed", False):
        return
    orig_fwd = Qwen4ExpTextQSAIndexer.forward

    def fast_fwd(self, hidden_states, position_embeddings, attention_mask, cache):
        kv_length = attention_mask.shape[-1]
        if kv_length <= self.token_budget:
            if cache is not None:
                # Keep indexer cache state consistent if sequence later grows past token_budget
                batch_size, seq_length, _ = hidden_states.shape
                qk = self.index_qk_proj(hidden_states)
                _, token_k = torch.split(
                    qk,
                    [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
                    dim=-1,
                )
                raw_keys = token_k.reshape(batch_size, seq_length, -1, self.index_head_dim).squeeze(2)
                cache.update_indexer(raw_keys, self.layer_idx)
            return attention_mask if attention_mask.dtype == torch.bool else (attention_mask == 0)
        return orig_fwd(self, hidden_states, position_embeddings, attention_mask, cache)

    Qwen4ExpTextQSAIndexer.forward = fast_fwd
    Qwen4ExpTextQSAIndexer._qwen4_fastpath_installed = True


def _mmap_slice(mm: np.memmap, meta: GGUFTensorMeta) -> np.ndarray:
    return mm[meta.data_offset : meta.data_offset + meta.n_bytes]


def _raw_to_torch(mm: np.memmap, meta: GGUFTensorMeta, device: str | torch.device) -> torch.Tensor:
    arr = np.array(_mmap_slice(mm, meta), copy=True)
    return torch.from_numpy(arr).to(device=device)


def _deq_to_param(
    mm: np.memmap,
    meta: GGUFTensorMeta,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
    subtract_one: bool = False,
) -> nn.Parameter:
    raw = _raw_to_torch(mm, meta, device=device)
    t = dequantize_raw_tensor(raw, meta.qtype, meta.torch_shape, out_dtype=dtype)
    if subtract_one:
        t = t - 1.0
    return nn.Parameter(t, requires_grad=False)


def _make_qlinear(
    mm: np.memmap,
    meta: GGUFTensorMeta,
    device: Optional[str | torch.device],
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
    row_chunk: int = 0,
    keep_in_vram: bool = True,
) -> GGUFQuantLinear:
    out_f, in_f = meta.torch_shape
    if keep_in_vram and device is not None:
        raw = _raw_to_torch(mm, meta, device=device)
    else:
        raw = _mmap_slice(mm, meta)
    return GGUFQuantLinear(
        in_features=in_f,
        out_features=out_f,
        qtype=meta.qtype,
        raw_bytes=raw,
        compute_dtype=compute_dtype,
        device=device if keep_in_vram else None,
        row_chunk=row_chunk,
    )


class PermutedInputLinear(nn.Module):
    """Wraps a GGUFQuantLinear whose input columns are stored in tiled GGUF V-head order."""

    def __init__(self, base: GGUFQuantLinear, input_perm: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.compute_dtype = base.compute_dtype
        self.register_buffer("input_perm", input_perm.to(dtype=torch.long))

    @property
    def weight_device(self) -> torch.device:
        return self.base.weight_device

    def dequantize(self, row_slice: Optional[slice] = None, target_device: Optional[torch.device] = None) -> torch.Tensor:
        w = self.base.dequantize(row_slice=row_slice, target_device=target_device)
        inv = torch.argsort(self.input_perm.to(w.device))
        return w.index_select(1, inv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        perm = self.input_perm.to(x.device)
        return self.base(x.index_select(-1, perm))


def _v_head_perms(num_k_heads: int, num_v_heads: int, head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (hf_to_gguf_perm, gguf_to_hf_perm) for V heads."""
    v_per_k = num_v_heads // num_k_heads
    # HF grouped: (num_k_heads, v_per_k, head_dim) -> GGUF tiled: (v_per_k, num_k_heads, head_dim)
    hf_to_gguf = torch.arange(num_v_heads * head_dim, dtype=torch.long).reshape(num_k_heads, v_per_k, head_dim)
    hf_to_gguf = hf_to_gguf.permute(1, 0, 2).contiguous().reshape(-1)
    # GGUF tiled: (v_per_k, num_k_heads, head_dim) -> HF grouped: (num_k_heads, v_per_k, head_dim)
    gguf_to_hf = torch.arange(num_v_heads * head_dim, dtype=torch.long).reshape(v_per_k, num_k_heads, head_dim)
    gguf_to_hf = gguf_to_hf.permute(1, 0, 2).contiguous().reshape(-1)
    return hf_to_gguf, gguf_to_hf


def _make_qlinear_from_slice(
    raw_bytes: torch.Tensor | np.ndarray,
    in_f: int,
    out_f: int,
    qtype: str,
    device: Optional[str | torch.device],
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
) -> GGUFQuantLinear:
    return GGUFQuantLinear(
        in_features=in_f,
        out_features=out_f,
        qtype=qtype,
        raw_bytes=raw_bytes,
        compute_dtype=compute_dtype,
        device=device,
    )


def load_qwen4_gguf(
    gguf_path: Optional[str | Path] = None,
    tokenizer_id: str = DEFAULT_HF_TOKENIZER_ID,
    device_mode: str = "auto",
    vram_expert_layers: Optional[Iterable[int]] = None,
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
) -> Tuple[Qwen4ExpForCausalLM, AutoTokenizer, Dict[str, object]]:
    """Load Qwen4-35B-A3B-Uncensored GGUF into Qwen4ExpForCausalLM without full dequantization.

    device_mode:
      - 'dual_t4': splits layers [0..19] on cuda:0 and [20..39]+lm_head on cuda:1 (all 40 expert layers in VRAM!)
      - 'single_t4': places all non-routed-expert weights + `vram_expert_layers` on cuda:0; streams remaining experts & PLE via mmap
      - 'auto': picks 'dual_t4' if >= 2 CUDA GPUs else 'single_t4'
    """
    path = find_gguf_path(gguf_path)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if device_mode == "auto":
        if n_gpus >= 2:
            device_mode = "dual_t4"
        elif n_gpus == 1:
            device_mode = "single_t4"
        else:
            device_mode = "cpu"

    print(f"[qwen4_loader] Parsing GGUF header: {path} (mode={device_mode}, gpus={n_gpus})", flush=True)
    kv, tensors = parse_gguf_header(str(path))
    cfg = build_qwen4_text_config(kv)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    file_size = path.stat().st_size
    mm = np.memmap(str(path), dtype=np.uint8, mode="r", shape=(file_size,))

    # Determine per-layer device and whether routed experts live in VRAM or disk mmap
    n_layers = cfg.num_hidden_layers
    if device_mode == "dual_t4":
        split_layer = 22  # GPU 0 (~11.2 GB) vs GPU 1 (~9.7 GB + lm_head, leaving ~5.0 GB free for O(1) training)
        layer_devices = ["cuda:0" if i < split_layer else "cuda:1" for i in range(n_layers)]
        head_device = "cuda:1"
        emb_device = "cuda:0"
        expert_vram_set = set(range(n_layers))
    elif device_mode == "single_t4":
        layer_devices = ["cuda:0"] * n_layers
        head_device = "cuda:0"
        emb_device = "cuda:0"
        if vram_expert_layers is None:
            # 12 key layers in VRAM (~8.7 GB total static VRAM -> ~6.9 GB free headroom for O(1) training on 15 GiB T4)
            priority = [39, 38, 37, 36, 35, 31, 27, 23, 19, 15, 11, 3]
            expert_vram_set = set(priority)
        else:
            expert_vram_set = set(vram_expert_layers)
    else:
        layer_devices = ["cpu"] * n_layers
        head_device = "cpu"
        emb_device = "cpu"
        expert_vram_set = set()

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(cfg)

    lm = model.model
    # 1. Token embedding & rotary
    tok_meta = tensors["token_embd.weight"]
    lm.embed_tokens = GGUFQuantEmbedding(
        cfg.vocab_size, cfg.hidden_size, tok_meta.qtype, _raw_to_torch(mm, tok_meta, emb_device), compute_dtype=compute_dtype
    )
    lm.rotary_emb = Qwen4ExpTextRotaryEmbedding(cfg).to(emb_device)

    # 2. Final hyper-connection mixer & lm_head
    lm.hyper_connection_mixer.hc_norm.weight = _deq_to_param(
        mm, tensors["output_hc_norm.weight"], head_device, dtype=torch.float32, subtract_one=True
    )
    lm.hyper_connection_mixer.input_mix_weight_down = _make_qlinear(
        mm, tensors["output_hc_down.weight"], head_device, compute_dtype=compute_dtype
    )
    lm.hyper_connection_mixer.input_mix_weight_up = _make_qlinear(
        mm, tensors["output_hc_up.weight"], head_device, compute_dtype=compute_dtype
    )
    model.lm_head = _make_qlinear(
        mm, tensors["output.weight"], head_device, compute_dtype=compute_dtype, row_chunk=16384
    )

    # 3. Load all 40 decoder layers
    for i in range(n_layers):
        dev = layer_devices[i]
        layer = lm.layers[i]
        p = f"blk.{i}"

        # Hyper connections (attn + mlp): down_inject = [down (256 rows) | inject (4 rows)]
        for hc_mod, prefix in ((layer.attn_hyper_connection, "hc_attn"), (layer.mlp_hyper_connection, "hc_ffn")):
            hc_mod.hc_norm.weight = _deq_to_param(
                mm, tensors[f"{p}.{prefix}_norm.weight"], dev, dtype=torch.float32, subtract_one=True
            )
            hc_mod.input_mix_weight_up = _make_qlinear(mm, tensors[f"{p}.{prefix}_up.weight"], dev, compute_dtype=compute_dtype)
            di_meta = tensors[f"{p}.{prefix}_down_inject.weight"]
            di_raw = _raw_to_torch(mm, di_meta, dev)
            di_deq = dequantize_raw_tensor(di_raw, di_meta.qtype, di_meta.torch_shape, out_dtype=compute_dtype)
            down_lin = nn.Linear(di_meta.torch_shape[1], cfg.hc_lowrank, bias=False, device=dev, dtype=compute_dtype)
            inj_lin = nn.Linear(di_meta.torch_shape[1], cfg.hc_count, bias=False, device=dev, dtype=compute_dtype)
            down_lin.weight = nn.Parameter(di_deq[: cfg.hc_lowrank].contiguous(), requires_grad=False)
            inj_lin.weight = nn.Parameter(di_deq[cfg.hc_lowrank :].contiguous(), requires_grad=False)
            hc_mod.input_mix_weight_down = down_lin
            hc_mod.block_inject_weight = inj_lin

        # PLE layer (layer 1)
        if layer.ple is not None:
            ple = layer.ple
            ple_emb_meta = tensors["per_layer_token_embd.weight"]
            # Keep 14.08 GB PLE table mmap'd on disk!
            ple.ple_embedding.ngram_embedding = GGUFQuantEmbedding(
                ple_emb_meta.torch_shape[0],
                ple_emb_meta.torch_shape[1],
                ple_emb_meta.qtype,
                _mmap_slice(mm, ple_emb_meta),
                compute_dtype=compute_dtype,
            )
            mults = torch.tensor(kv["qwen4exp.ple.layer_multipliers"], dtype=torch.long, device=dev)
            h_vs = torch.tensor(kv["qwen4exp.ple.head_vocab_sizes"], dtype=torch.long, device=dev)
            h_off = torch.tensor(kv["qwen4exp.ple.head_offsets"], dtype=torch.long, device=dev)
            ple.ple_embedding.layer_multipliers = nn.Buffer(mults)
            ple.ple_embedding.ngram_heads_vocab_sizes = nn.Buffer(h_vs)
            ple.ple_embedding.ngram_heads_offsets = nn.Buffer(h_off)

            ple.key_proj = _make_qlinear(mm, tensors[f"{p}.ple_key.weight"], dev, compute_dtype=compute_dtype)
            ple.value_proj = _make_qlinear(mm, tensors[f"{p}.ple_value.weight"], dev, compute_dtype=compute_dtype)
            ple.norm_key.weight = _deq_to_param(mm, tensors[f"{p}.ple_norm_key.weight"], dev, dtype=torch.float32, subtract_one=True)
            ple.norm_query.weight = _deq_to_param(mm, tensors[f"{p}.ple_norm_query.weight"], dev, dtype=torch.float32, subtract_one=True)
            ple.norm_conv.weight = _deq_to_param(mm, tensors[f"{p}.ple_norm_conv.weight"], dev, dtype=torch.float32, subtract_one=True)
            c_meta = tensors[f"{p}.ple_conv1d.weight"]
            c_deq = dequantize_raw_tensor(_raw_to_torch(mm, c_meta, dev), c_meta.qtype, c_meta.torch_shape, out_dtype=compute_dtype)
            ple.conv1d.weight = nn.Parameter(c_deq.unsqueeze(1).contiguous(), requires_grad=False)

        # Token mixer
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nk = cfg.linear_num_key_heads
            nv = cfg.linear_num_value_heads
            hd = cfg.linear_value_head_dim
            need_v_reorder = nk != nv
            if need_v_reorder:
                fwd_v128, inv_v128 = _v_head_perms(nk, nv, hd)
                _, inv_v1 = _v_head_perms(nk, nv, 1)

            # attn_qkv_gate.weight: [12288, 2048] Q6_K/Q4_K -> [qkv (8192) | z (4096)]
            qkvz_meta = tensors[f"{p}.attn_qkv_gate.weight"]
            n_z = nv * hd       # 4096
            n_qkv = qkvz_meta.torch_shape[0] - n_z  # 8192
            qkvz_raw = _raw_to_torch(mm, qkvz_meta, dev)
            blk_e, blk_b = QUANT_BLOCK_INFO[qkvz_meta.qtype]
            rb = (qkvz_meta.torch_shape[1] // blk_e) * blk_b
            qkvz_rows = qkvz_raw.reshape(qkvz_meta.torch_shape[0], rb)
            qkv_rows = qkvz_rows[:n_qkv]
            z_rows = qkvz_rows[n_qkv:]
            if need_v_reorder:
                qk_dim = cfg.linear_key_head_dim * nk * 2
                idx_v = inv_v128.to(qkv_rows.device)
                qkv_rows = torch.cat([qkv_rows[:qk_dim], qkv_rows[qk_dim:].index_select(0, idx_v)], dim=0)
                z_rows = z_rows.index_select(0, idx_v)
            la.in_proj_qkv = _make_qlinear_from_slice(
                qkv_rows.contiguous(), qkvz_meta.torch_shape[1], n_qkv, qkvz_meta.qtype, dev, compute_dtype
            )
            la.in_proj_z = _make_qlinear_from_slice(
                z_rows.contiguous(), qkvz_meta.torch_shape[1], n_z, qkvz_meta.qtype, dev, compute_dtype
            )

            # ssm_beta_alpha.weight: [64, 2048] BF16 -> [beta (32) | alpha (32)]
            ba_meta = tensors[f"{p}.ssm_beta_alpha.weight"]
            ba_deq = dequantize_raw_tensor(_raw_to_torch(mm, ba_meta, dev), ba_meta.qtype, ba_meta.torch_shape, out_dtype=compute_dtype)
            b_w = ba_deq[:nv]
            a_w = ba_deq[nv:]
            if need_v_reorder:
                idx_1 = inv_v1.to(b_w.device)
                b_w = b_w.index_select(0, idx_1)
                a_w = a_w.index_select(0, idx_1)
            b_lin = nn.Linear(ba_meta.torch_shape[1], nv, bias=False, device=dev, dtype=compute_dtype)
            a_lin = nn.Linear(ba_meta.torch_shape[1], nv, bias=False, device=dev, dtype=compute_dtype)
            b_lin.weight = nn.Parameter(b_w.contiguous(), requires_grad=False)
            a_lin.weight = nn.Parameter(a_w.contiguous(), requires_grad=False)
            la.in_proj_b = b_lin
            la.in_proj_a = a_lin

            sc_meta = tensors[f"{p}.ssm_conv1d.weight"]
            sc_deq = dequantize_raw_tensor(_raw_to_torch(mm, sc_meta, dev), sc_meta.qtype, sc_meta.torch_shape, out_dtype=torch.float32)
            if need_v_reorder:
                qk_dim = cfg.linear_key_head_dim * nk * 2
                idx_v = inv_v128.to(sc_deq.device)
                sc_deq = torch.cat([sc_deq[:qk_dim], sc_deq[qk_dim:].index_select(0, idx_v)], dim=0)
            la.conv1d.weight = nn.Parameter(sc_deq.unsqueeze(1).contiguous(), requires_grad=False)
            la.conv1d.bias = None

            sa_deq = dequantize_raw_tensor(_raw_to_torch(mm, tensors[f"{p}.ssm_a"], dev), "F32", (nv,), out_dtype=torch.float32)
            dt_deq = dequantize_raw_tensor(_raw_to_torch(mm, tensors[f"{p}.ssm_dt.bias"], dev), "F32", (nv,), out_dtype=torch.float32)
            if need_v_reorder:
                idx_1 = inv_v1.to(sa_deq.device)
                sa_deq = sa_deq.index_select(0, idx_1)
                dt_deq = dt_deq.index_select(0, idx_1)
            la.A_log = nn.Parameter(torch.log((-sa_deq).clamp(min=1e-12)), requires_grad=False)
            la.dt_bias = nn.Parameter(dt_deq, requires_grad=False)
            la.norm.weight = _deq_to_param(mm, tensors[f"{p}.ssm_norm.weight"], dev, dtype=torch.float32)
            out_lin = _make_qlinear(mm, tensors[f"{p}.ssm_out.weight"], dev, compute_dtype=compute_dtype)
            la.out_proj = PermutedInputLinear(out_lin, fwd_v128.to(dev)) if need_v_reorder else out_lin
        else:
            sa = layer.self_attn
            sa.q_proj = _make_qlinear(mm, tensors[f"{p}.attn_q.weight"], dev, compute_dtype=compute_dtype)
            sa.k_proj = _make_qlinear(mm, tensors[f"{p}.attn_k.weight"], dev, compute_dtype=compute_dtype)
            sa.v_proj = _make_qlinear(mm, tensors[f"{p}.attn_v.weight"], dev, compute_dtype=compute_dtype)
            sa.o_proj = _make_qlinear(mm, tensors[f"{p}.attn_output.weight"], dev, compute_dtype=compute_dtype)
            sa.q_norm.weight = _deq_to_param(mm, tensors[f"{p}.attn_q_norm.weight"], dev, dtype=torch.float32, subtract_one=True)
            sa.k_norm.weight = _deq_to_param(mm, tensors[f"{p}.attn_k_norm.weight"], dev, dtype=torch.float32, subtract_one=True)

            iq_meta = tensors[f"{p}.indexer.q_proj.weight"]
            ik_meta = tensors[f"{p}.indexer.k_proj.weight"]
            iq_w = dequantize_raw_tensor(_raw_to_torch(mm, iq_meta, dev), iq_meta.qtype, iq_meta.torch_shape, out_dtype=compute_dtype)
            ik_w = dequantize_raw_tensor(_raw_to_torch(mm, ik_meta, dev), ik_meta.qtype, ik_meta.torch_shape, out_dtype=compute_dtype)
            qk_lin = nn.Linear(iq_w.shape[1], iq_w.shape[0] + ik_w.shape[0], bias=False, device=dev, dtype=compute_dtype)
            qk_lin.weight = nn.Parameter(torch.cat([iq_w, ik_w], dim=0).contiguous(), requires_grad=False)
            sa.indexer.index_qk_proj = qk_lin
            sa.indexer.q_layernorm.weight = _deq_to_param(
                mm, tensors[f"{p}.indexer.q_norm.weight"], dev, dtype=torch.float32, subtract_one=True
            )
            sa.indexer.k_layernorm.weight = _deq_to_param(
                mm, tensors[f"{p}.indexer.k_norm.weight"], dev, dtype=torch.float32, subtract_one=True
            )

        # MoE block
        moe = layer.mlp
        moe.gate.weight = _deq_to_param(mm, tensors[f"{p}.ffn_gate_inp.weight"], dev, dtype=compute_dtype)
        sg_meta = tensors[f"{p}.ffn_gate_inp_shexp.weight"]
        sg_deq = dequantize_raw_tensor(_raw_to_torch(mm, sg_meta, dev), sg_meta.qtype, sg_meta.torch_shape, out_dtype=compute_dtype)
        sg_lin = nn.Linear(cfg.hidden_size, 1, bias=False, device=dev, dtype=compute_dtype)
        sg_lin.weight = nn.Parameter(sg_deq.unsqueeze(0).contiguous(), requires_grad=False)
        moe.shared_expert_gate = sg_lin
        moe.shared_expert.gate_proj = _make_qlinear(mm, tensors[f"{p}.ffn_gate_shexp.weight"], dev, compute_dtype=compute_dtype)
        moe.shared_expert.up_proj = _make_qlinear(mm, tensors[f"{p}.ffn_up_shexp.weight"], dev, compute_dtype=compute_dtype)
        moe.shared_expert.down_proj = _make_qlinear(mm, tensors[f"{p}.ffn_down_shexp.weight"], dev, compute_dtype=compute_dtype)

        ge_meta = tensors[f"{p}.ffn_gate_exps.weight"]
        ue_meta = tensors[f"{p}.ffn_up_exps.weight"]
        de_meta = tensors[f"{p}.ffn_down_exps.weight"]
        keep_exp = i in expert_vram_set
        g_raw = _raw_to_torch(mm, ge_meta, dev) if keep_exp else _mmap_slice(mm, ge_meta)
        u_raw = _raw_to_torch(mm, ue_meta, dev) if keep_exp else _mmap_slice(mm, ue_meta)
        d_raw = _raw_to_torch(mm, de_meta, dev) if keep_exp else _mmap_slice(mm, de_meta)
        moe.experts = GGUFQuantExperts(
            num_experts=cfg.num_experts,
            hidden_dim=cfg.hidden_size,
            intermediate_dim=cfg.moe_intermediate_size,
            gate_qtype=ge_meta.qtype,
            up_qtype=ue_meta.qtype,
            down_qtype=de_meta.qtype,
            gate_raw=g_raw,
            up_raw=u_raw,
            down_raw=d_raw,
            act_fn=moe.experts.act_fn,
            compute_dtype=compute_dtype,
        )

    model._qwen4_mm = mm
    model._qwen4_layer_devices = layer_devices
    model._qwen4_head_device = head_device
    model._qwen4_emb_device = emb_device
    model._qwen4_device_mode = device_mode
    model._qwen4_vram_expert_layers = sorted(expert_vram_set)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    _install_qsa_short_seq_fastpath(model)

    # Enable full model(...) and model.generate(...) seamlessly across dual GPUs
    if device_mode == "dual_t4":
        def _move_tree(obj, dev: torch.device):
            if isinstance(obj, torch.Tensor):
                return obj.to(dev) if obj.device != dev else obj
            if isinstance(obj, tuple):
                return tuple(_move_tree(x, dev) for x in obj)
            if isinstance(obj, list):
                return [_move_tree(x, dev) for x in obj]
            if isinstance(obj, dict):
                return {k: _move_tree(v, dev) for k, v in obj.items()}
            return obj

        def _pre_move(target_dev_str: str):
            target_dev = torch.device(target_dev_str)
            def hook(mod, args, kwargs):
                new_args = tuple(_move_tree(a, target_dev) for a in args)
                new_kwargs = {
                    k: (_move_tree(v, target_dev) if k != "cache" else v)
                    for k, v in kwargs.items()
                }
                return new_args, new_kwargs
            return hook

        for j in range(split_layer, n_layers):
            lm.layers[j].register_forward_pre_hook(_pre_move("cuda:1"), with_kwargs=True)
        lm.hyper_connection_mixer.register_forward_pre_hook(_pre_move("cuda:1"), with_kwargs=True)

    meta_info = {
        "gguf_path": str(path),
        "device_mode": device_mode,
        "layer_devices": layer_devices,
        "vram_expert_layers": sorted(expert_vram_set),
    }
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            mb = torch.cuda.memory_allocated(g) / (1024 ** 2)
            print(f"[qwen4_loader] GPU {g} allocated: {mb:.1f} MB", flush=True)
    return model, tokenizer, meta_info


def get_text_model(model: nn.Module) -> nn.Module:
    return model.model


def get_layers(model: nn.Module) -> nn.ModuleList:
    return model.model.layers


def get_lm_head(model: nn.Module) -> nn.Module:
    return model.lm_head


def get_layer_device(model: nn.Module, l_idx: int) -> torch.device:
    devs = getattr(model, "_qwen4_layer_devices", None)
    if devs is not None:
        return torch.device(devs[l_idx])
    return next(model.model.layers[l_idx].parameters()).device


def prepare_layer_inputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Prepare 4-stream hyper-connection state, causal/conv masks, M-RoPE embeddings, and ple_input_ids."""
    lm = model.model
    emb_dev = torch.device(getattr(model, "_qwen4_emb_device", input_ids.device))
    ids = input_ids.to(emb_dev)
    attn_m = attention_mask.to(emb_dev)

    emb = lm.embed_tokens(ids)
    bsz, seqlen, _ = emb.shape
    pids = torch.arange(seqlen, device=emb_dev).view(1, 1, -1).expand(4, bsz, -1)
    text_pids = pids[0]
    rope_pids = pids[1:]

    _cm_params = inspect.signature(create_causal_mask).parameters
    _cache_kw = "cache" if "cache" in _cm_params else "past_key_values"
    mask_kwargs = {
        "config": lm.config,
        "inputs_embeds": emb,
        "attention_mask": attn_m,
        _cache_kw: None,
        "position_ids": text_pids,
        "allow_is_causal_skip": False,
    }
    cm_map = {
        "indexed_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    conv_mask = cm_map["linear_attention"]
    ple_input_ids = ids
    if lm.config.ple_layer_ids and conv_mask is not None:
        eos_id = lm.config.eos_token_id
        eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
        ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)

    pe = lm.rotary_emb(emb, rope_pids)
    h_hc = emb.repeat(1, 1, lm.config.hc_count)
    return h_hc, cm_map, pe, ple_input_ids


def _move_for_layer(
    h: torch.Tensor,
    cm_map: Dict[str, Optional[torch.Tensor]],
    pe: Tuple[torch.Tensor, torch.Tensor],
    ple_ids: torch.Tensor,
    target_dev: torch.device,
):
    if h.device != target_dev:
        h = h.to(target_dev)
    cm_out = {k: (v.to(target_dev) if v is not None and v.device != target_dev else v) for k, v in cm_map.items()}
    pe_out = (
        pe[0].to(target_dev) if pe[0].device != target_dev else pe[0],
        pe[1].to(target_dev) if pe[1].device != target_dev else pe[1],
    )
    if ple_ids.device != target_dev:
        ple_ids = ple_ids.to(target_dev)
    return h, cm_out, pe_out, ple_ids


def slice_layer_inputs(
    cm_map: Dict[str, Optional[torch.Tensor]],
    pe: Tuple[torch.Tensor, torch.Tensor],
    ple_ids: torch.Tensor,
    s: int,
    e: int,
    total_bsz: int,
    target_dev: Optional[torch.device] = None,
) -> Tuple[Dict[str, Optional[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Slice attention masks, rotary embeddings [B, S, D], and PLE ids cleanly for mini-batch [s:e]."""
    def _mv(t: torch.Tensor) -> torch.Tensor:
        return t.to(target_dev) if (target_dev is not None and t.device != target_dev) else t

    def _sl(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == total_bsz:
            sub = t[s:e]
        elif t.dim() >= 2 and t.shape[1] == total_bsz:
            sub = t[:, s:e]
        else:
            sub = t
        return _mv(sub)

    cm_s = {k: (_sl(v) if v is not None else None) for k, v in cm_map.items()}
    pe_s = (_sl(pe[0]), _sl(pe[1]))
    ple_s = _sl(ple_ids)
    return cm_s, pe_s, ple_s


def step_layer(
    model: nn.Module,
    l_idx: int,
    h: torch.Tensor,
    cm_map: Dict[str, Optional[torch.Tensor]],
    pe: Tuple[torch.Tensor, torch.Tensor],
    ple_ids: torch.Tensor,
) -> torch.Tensor:
    """Execute one Qwen4ExpTextDecoderLayer (automatically moving tensors across GPUs in dual_t4 mode)."""
    layer = model.model.layers[l_idx]
    dev = get_layer_device(model, l_idx)
    h_d, cm_d, pe_d, ple_d = _move_for_layer(h, cm_map, pe, ple_ids, dev)
    return layer(
        h_d,
        position_embeddings=pe_d,
        attention_mask=cm_d["indexed_attention"],
        conv_mask=cm_d["linear_attention"],
        cache=None,
        ple_input_ids=ple_d,
    )


def project_logits(model: nn.Module, h_hc: torch.Tensor) -> torch.Tensor:
    """Run final hyper_connection_mixer + lm_head on head_device."""
    head_dev = torch.device(getattr(model, "_qwen4_head_device", h_hc.device))
    h_d = h_hc.to(head_dev)
    h_mixed = model.model.hyper_connection_mixer(h_d)
    return model.lm_head(h_mixed)


@torch.no_grad()
def forward_full(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Clean layer-by-layer forward pass returning logits [B, S, V]."""
    h, cm_map, pe, ple_ids = prepare_layer_inputs(model, input_ids, attention_mask)
    for l_idx in range(len(model.model.layers)):
        h = step_layer(model, l_idx, h, cm_map, pe, ple_ids)
    return project_logits(model, h)
