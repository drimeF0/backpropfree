"""Phase 3: Full-Backprop OOM vs 0-Backprop Pref-Ridge DPO & O(1)-Depth Cached-Ref ResSkip DPO on Qwen4-35B.

Strict invariants:
  - Zero second reference model in VRAM (ref logps cached once under torch.no_grad).
  - NoBackpropGuard enforced ('no_grad' for Pref-Ridge, 'single_layer_isolated' for O(1) ResSkip DPO).
  - <= 4 loss/reg terms (L_dpo, L_nll, L_cal, L_reg), rank <= 16 LoRA.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from guards_qwen4 import (
    BaselineBackpropProfiler,
    LoRAManager,
    NoBackpropGuard,
    cleanup_cuda,
    measure_static_vram_mb,
    single_layer_detached_context,
    slice_hook_activations,
)
from phase2_sft_qwen4 import _gather_positions
from qwen4_eval_utils import (
    SYS_COT,
    apply_chat_safe,
    compute_conditional_logps,
    evaluate_shared_retention,
    get_domain_batch,
    get_eos_token_ids,
    load_smoltalk_disjoint_qwen4,
    log_experiment_jsonl,
)
from qwen4_gguf_loader import (
    get_layer_device,
    get_layers,
    get_lm_head,
    get_text_model,
    load_qwen4_gguf,
    prepare_layer_inputs,
    project_logits,
    slice_layer_inputs,
    step_layer,
)

DEFAULT_DPO_LAYERS = [19, 23, 27, 31]


def _tokenize_pref_pairs(tokenizer, pref_pairs: List[Dict[str, str]], device: str, max_seq_len: int = 224):
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(get_eos_token_ids(tokenizer)[0])

    def _build(resp_key: str):
        seqs, pos_l, tgt_l, counts = [], [], [], []
        for pair in pref_pairs:
            p_str = apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": SYS_COT}, {"role": "user", "content": pair["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            r_ids = tokenizer.encode(pair[resp_key], add_special_tokens=False) + [eos_id]
            if len(p_ids) + len(r_ids) > max_seq_len:
                p_ids = p_ids[-max(16, max_seq_len - len(r_ids)) :]
                r_ids = r_ids[: max_seq_len - len(p_ids)]
            seqs.append(p_ids + r_ids)
            pos_l.append(list(range(len(p_ids) - 1, len(p_ids) - 1 + len(r_ids))))
            tgt_l.extend(r_ids)
            counts.append(len(r_ids))
        ml = max(len(s) for s in seqs)
        ids_t = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        msk_t = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk_t[i, : len(s)] = 1
        return ids_t, msk_t, pos_l, torch.tensor(tgt_l, dtype=torch.long, device=device), counts

    return (*_build("chosen"), *_build("rejected"))


def _sum_logps_from_logits(logits: torch.Tensor, tgt_ids: torch.Tensor, counts: List[int]) -> List[torch.Tensor]:
    lp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = lp[torch.arange(tgt_ids.shape[0], device=logits.device), tgt_ids]
    out, off = [], 0
    for c in counts:
        out.append(tok_lp[off : off + c].sum())
        off += c
    return out


@torch.no_grad()
def evaluate_implicit_dpo_win(model: nn.Module, tokenizer, pref_eval: List[Dict[str, str]], device: str = "cuda:0") -> Dict[str, float]:
    prompts = [
        apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_COT}, {"role": "user", "content": p["prompt"]}], add_generation_prompt=True, enable_thinking=False)
        for p in pref_eval
    ]
    lp_w = compute_conditional_logps(model, tokenizer, prompts, [p["chosen"] for p in pref_eval], device, batch_size=3, max_length=256)
    lp_l = compute_conditional_logps(model, tokenizer, prompts, [p["rejected"] for p in pref_eval], device, batch_size=3, max_length=256)
    wins = sum(w > l for w, l in zip(lp_w, lp_l))
    margin = sum(w - l for w, l in zip(lp_w, lp_l)) / max(len(pref_eval), 1)
    return {"implicit_win_rate": round(wins / max(len(pref_eval), 1), 4), "mean_margin": round(margin, 4)}


def benchmark_full_backprop_dpo(model: nn.Module, tokenizer, pref_pairs: List[Dict[str, str]], static_mb: float) -> Dict[str, object]:
    """Attempt standard full-backprop DPO across all 40 layers (logs OOM or VRAM peak)."""
    w_ids, w_msk, w_pos, w_tgt, w_cnt, l_ids, l_msk, l_pos, l_tgt, l_cnt = _tokenize_pref_pairs(tokenizer, pref_pairs[:4], "cuda:0")
    head_dev = torch.device(getattr(model, "_qwen4_head_device", "cuda:0"))
    with torch.no_grad():
        ref_w = torch.tensor(
            compute_conditional_logps(
                model, tokenizer,
                [apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_COT}, {"role": "user", "content": p["prompt"]}], add_generation_prompt=True, enable_thinking=False) for p in pref_pairs[:4]],
                [p["chosen"] for p in pref_pairs[:4]], "cuda:0", batch_size=2
            ), device=head_dev
        )
        ref_l = torch.tensor(
            compute_conditional_logps(
                model, tokenizer,
                [apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_COT}, {"role": "user", "content": p["prompt"]}], add_generation_prompt=True, enable_thinking=False) for p in pref_pairs[:4]],
                [p["rejected"] for p in pref_pairs[:4]], "cuda:0", batch_size=2
            ), device=head_dev
        )

    mgr = LoRAManager(model, target_modules=("o_proj", "down_proj"))
    mgr.install()
    train_params = []
    for (l_idx, _), w in mgr.wrapped.items():
        dev = get_layer_device(model, l_idx)
        A = nn.Parameter(torch.randn(8, w.in_features, device=dev, dtype=torch.float16) * 1e-3)
        B = nn.Parameter(torch.zeros(w.out_features, 8, device=dev, dtype=torch.float16))
        w.lora_A, w.lora_B, w.rank, w.alpha, w.active = A, B, 8, 1.0, True
        train_params.extend([A, B])

    status, err = "ok", ""
    with BaselineBackpropProfiler(model, static_vram_mb=static_mb) as prof:
        try:
            with torch.enable_grad():
                n_layers = len(get_layers(model))
                hc_m = get_text_model(model).hyper_connection_mixer
                lm_h = get_lm_head(model)
                hw, cmw, pew, plew = prepare_layer_inputs(model, w_ids, w_msk)
                for l_idx in range(n_layers):
                    hw = step_layer(model, l_idx, hw, cmw, pew, plew)
                pts_w = _gather_positions(hw.to(head_dev), w_pos)
                lg_w = lm_h(hc_m(pts_w)).float()
                pol_w = torch.stack(_sum_logps_from_logits(lg_w, w_tgt.to(head_dev), w_cnt))

                hl, cml, pel, plel = prepare_layer_inputs(model, l_ids, l_msk)
                for l_idx in range(n_layers):
                    hl = step_layer(model, l_idx, hl, cml, pel, plel)
                pts_l = _gather_positions(hl.to(head_dev), l_pos)
                lg_l = lm_h(hc_m(pts_l)).float()
                pol_l = torch.stack(_sum_logps_from_logits(lg_l, l_tgt.to(head_dev), l_cnt))

                loss = -F.logsigmoid(0.1 * ((pol_w - ref_w) - (pol_l - ref_l))).mean()
                loss.backward()
        except torch.cuda.OutOfMemoryError as exc:
            status, err = "OOM", str(exc).splitlines()[0][:180]
        except RuntimeError as exc:
            status = "OOM" if "out of memory" in str(exc).lower() else "error"
            err = str(exc).splitlines()[0][:180]
        finally:
            for p in train_params:
                p.grad = None
            cleanup_cuda()

    mgr.clear_all()
    mgr.uninstall()
    del train_params
    cleanup_cuda()
    return {
        "method": "FullBackprop_DPO_bs4",
        "status": status,
        "peak_vram_mb": round(prof.metrics.peak_vram_mb, 2),
        "overhead_mb": round(prof.metrics.activation_vram_overhead_mb, 2),
        "wall_sec": round(prof.metrics.wall_time_sec, 2),
        "error": err,
    }


@torch.no_grad()
def synthesize_zero_bp_pref_ridge_dpo(
    model: nn.Module,
    tokenizer,
    pref_pairs: List[Dict[str, str]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    scale_delta: float = 0.35,
    lam_cal: float = 15.0,
    lam_reg: float = 1.0,
) -> Tuple[LoRAManager, Dict[str, object]]:
    """Pure 0-backprop Contrastive Preference Ridge LoRA (no_grad, Delta_h = h_chosen - h_rejected)."""
    t0 = time.perf_counter()
    target_layers = sorted(set(int(l) for l in target_layers))
    mgr = LoRAManager(model, target_modules=("o_proj", "down_proj"))
    mgr.install()
    mgr.clear_all()

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        w_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_COT}, {"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": p["chosen"]}], add_generation_prompt=False, enable_thinking=False)
            for p in pref_pairs
        ]
        l_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_COT}, {"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": p["rejected"]}], add_generation_prompt=False, enable_thinking=False)
            for p in pref_pairs
        ]
        w_enc = tokenizer(w_strs, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
        l_enc = tokenizer(l_strs, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
    finally:
        tokenizer.padding_side = prev_side

    def _collect(enc, last_tok_only: bool):
        h, cm, pe, ple = prepare_layer_inputs(model, enc.input_ids, enc.attention_mask)
        last_idx = enc.attention_mask.sum(dim=1) - 1
        ar = torch.arange(enc.input_ids.shape[0])
        cap_in, cap_out = {}, {}
        hooks = []
        for l_idx in target_layers:
            for mod_name in ("o_proj", "down_proj"):
                if (l_idx, mod_name) not in mgr.wrapped:
                    continue
                mod = mgr.wrapped[(l_idx, mod_name)]
                def _mk(key):
                    def hk(m, inp, out):
                        x, y = inp[0].detach(), out.detach()
                        cap_in.setdefault(key, []).append(slice_hook_activations(x, enc.attention_mask, ar, last_idx, last_tok_only))
                        cap_out.setdefault(key, []).append(slice_hook_activations(y, enc.attention_mask, ar, last_idx, last_tok_only))
                    return hk
                hooks.append(mod.register_forward_hook(_mk((l_idx, mod_name))))
        try:
            for l_idx in range(len(get_layers(model))):
                h = step_layer(model, l_idx, h, cm, pe, ple)
        finally:
            for hr in hooks:
                hr.remove()
        return {k: torch.cat(v, 0) for k, v in cap_in.items()}, {k: torch.cat(v, 0) for k, v in cap_out.items()}

    cal_in, _ = _collect(cal_enc, False)
    w_in, w_out = _collect(w_enc, True)
    _, l_out = _collect(l_enc, True)

    fitted = 0
    for (l_idx, mod_name), w in mgr.wrapped.items():
        if l_idx not in target_layers or (l_idx, mod_name) not in w_in:
            continue
        dev = get_layer_device(model, l_idx)
        X_w = w_in[(l_idx, mod_name)].to(dev)
        dY = (scale_delta * (w_out[(l_idx, mod_name)] - l_out[(l_idx, mod_name)])).to(dev)
        X_c = cal_in[(l_idx, mod_name)].to(dev)
        in_d = X_w.shape[1]

        G = (X_w.T @ X_w) / max(X_w.shape[0], 1) + lam_cal * ((X_c.T @ X_c) / max(X_c.shape[0], 1)) + lam_reg * torch.eye(in_d, device=dev)
        rhs = (dY.T @ X_w) / max(X_w.shape[0], 1)
        W_delta = torch.linalg.solve(G, rhs.T).T
        U, S, Vh = torch.linalg.svd(W_delta, full_matrices=False)
        r_use = min(rank, S.shape[0])
        sq = torch.sqrt(S[:r_use].clamp(min=0.0))
        w.set_adapter(sq.unsqueeze(1) * Vh[:r_use, :], U[:, :r_use] * sq.unsqueeze(0), alpha=1.0)
        fitted += 1

    return mgr, {"method": "ZeroBackprop_Pref_Ridge_DPO", "fitted": fitted, "wall_time_sec": round(time.perf_counter() - t0, 2)}


def synthesize_o1_resskip_dpo(
    model: nn.Module,
    tokenizer,
    pref_pairs: List[Dict[str, str]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    lora_alpha: float = 24.0,
    beta: float = 0.15,
    lambda_nll: float = 0.08,
    lambda_cal: float = 4.0,
    lambda_reg: float = 1e-3,
    steps_per_layer: int = 10,
    lr: float = 1.5e-3,
) -> Tuple[LoRAManager, Dict[str, object]]:
    """O(1)-depth Detached Single-Layer DPO using cached ref_logps & skip states (<= 4 loss terms)."""
    t0 = time.perf_counter()
    target_layers = sorted(set(int(l) for l in target_layers))
    n_layers = len(get_layers(model))
    lm_head = get_lm_head(model)
    hc_mixer = get_text_model(model).hyper_connection_mixer
    head_dev = torch.device(getattr(model, "_qwen4_head_device", "cuda:0"))

    mgr = LoRAManager(model, target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    mgr.install()
    mgr.clear_all()

    with torch.no_grad():
        w_ids, w_msk, w_pos, w_tgt, w_cnt, l_ids, l_msk, l_pos, l_tgt, l_cnt = _tokenize_pref_pairs(tokenizer, pref_pairs, device)
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
        cal_pos = [[max(0, min(L - 1, int(k * L / 4))) for k in range(1, 4)] for L in cal_lens]
        tokenizer.padding_side = prev_side

        def _prep_run(ids, msk, end_l: int, bs: int = 4):
            h0, cm, pe, ple = prepare_layer_inputs(model, ids, msk)
            chunks = []
            for s in range(0, ids.shape[0], bs):
                e = min(ids.shape[0], s + bs)
                hc = h0[s:e]
                cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, ids.shape[0])
                for l_i in range(end_l):
                    hc = step_layer(model, l_i, hc, cm_s, pe_s, ple_s)
                chunks.append(hc.cpu())
            return torch.cat(chunks, dim=0), cm, pe, ple

        def _ref_from(H_in, cm, pe, ple, start_l: int, pos_list, tgt_t, cnts, bs: int = 4):
            pts = []
            for s in range(0, H_in.shape[0], bs):
                e = min(H_in.shape[0], s + bs)
                hc = H_in[s:e]
                cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_in.shape[0])
                for l_i in range(start_l, n_layers):
                    hc = step_layer(model, l_i, hc, cm_s, pe_s, ple_s)
                pts.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
            pts_all = torch.cat(pts, 0)
            lgs = torch.cat([lm_head(hc_mixer(pts_all[s:min(pts_all.shape[0], s + 32)])).float() for s in range(0, pts_all.shape[0], 32)], dim=0)
            if tgt_t is None:
                return lgs.cpu()
            return torch.stack(_sum_logps_from_logits(lgs, tgt_t.to(head_dev), cnts)).detach()

        H_w, cm_w, pe_w, ple_w = _prep_run(w_ids, w_msk, target_layers[0], bs=4)
        H_l, cm_l, pe_l, ple_l = _prep_run(l_ids, l_msk, target_layers[0], bs=4)
        H_c, cm_c, pe_c, ple_c = _prep_run(cal_enc.input_ids, cal_enc.attention_mask, target_layers[0], bs=4)

        ref_w = _ref_from(H_w, cm_w, pe_w, ple_w, target_layers[0], w_pos, w_tgt, w_cnt, bs=4)
        ref_l = _ref_from(H_l, cm_l, pe_l, ple_l, target_layers[0], l_pos, l_tgt, l_cnt, bs=4)
        base_cal_logits = _ref_from(H_c, cm_c, pe_c, ple_c, target_layers[0], cal_pos, None, [], bs=4)

    prev_l = target_layers[0]
    layer_logs = []
    n_pairs = len(pref_pairs)

    for l_idx in target_layers:
        layer_dev = get_layer_device(model, l_idx)
        layer = get_layers(model)[l_idx]

        with torch.no_grad():
            if l_idx > prev_l:
                def _adv(H_cur, cm, pe, ple):
                    out = []
                    for s in range(0, H_cur.shape[0], 4):
                        e = min(H_cur.shape[0], s + 4)
                        hc = H_cur[s:e]
                        cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                        for j in range(prev_l, l_idx):
                            hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                        out.append(hc.cpu())
                    return torch.cat(out, 0)

                H_w = _adv(H_w, cm_w, pe_w, ple_w)
                H_l = _adv(H_l, cm_l, pe_l, ple_l)
                H_c = _adv(H_c, cm_c, pe_c, ple_c)

            def _skip_after(H_cur, cm, pe, ple, pos_list):
                pts_l, pts_f = [], []
                for s in range(0, H_cur.shape[0], 4):
                    e = min(H_cur.shape[0], s + 4)
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                    hc = step_layer(model, l_idx, H_cur[s:e], cm_s, pe_s, ple_s)
                    pts_l.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                    for j in range(l_idx + 1, n_layers):
                        hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                    pts_f.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                return (torch.cat(pts_f, 0) - torch.cat(pts_l, 0)).detach()

            skip_w = _skip_after(H_w, cm_w, pe_w, ple_w, w_pos)
            skip_l = _skip_after(H_l, cm_l, pe_l, ple_l, l_pos)
            skip_c = _skip_after(H_c, cm_c, pe_c, ple_c, cal_pos)

        train_params, active_w = [], []
        for (li, _), w in mgr.wrapped.items():
            if li != l_idx:
                continue
            A = nn.Parameter((torch.randn(rank, w.in_features, device=layer_dev, dtype=torch.float32) * (1.0 / math.sqrt(w.in_features))).half())
            B = nn.Parameter(torch.zeros(w.out_features, rank, device=layer_dev, dtype=torch.float16))
            w.lora_A, w.lora_B, w.rank, w.alpha, w.active = A, B, rank, lora_alpha / float(rank), True
            train_params.extend([A, B])
            active_w.append(w)

        opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
        bs_p = 4
        n_c = H_c.shape[0]
        n_c_pts = max(sum(len(p) for p in cal_pos), 1)
        last_log = {}

        for _ in range(steps_per_layer):
            opt.zero_grad(set_to_none=True)
            off_w = off_l = 0
            dpo_sum = 0.0
            for s in range(0, n_pairs, bs_p):
                e = min(n_pairs, s + bs_p)
                cw = sum(w_cnt[s:e])
                cl = sum(l_cnt[s:e])
                with single_layer_detached_context(H_w[s:e].to(layer_dev)) as hw_d:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_w, pe_w, ple_w, s, e, n_pairs, layer_dev)
                    hw_out = layer(hw_d, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts_w = _gather_positions(hw_out, w_pos[s:e]).to(head_dev) + skip_w[off_w : off_w + cw]
                    lg_w = torch.cat([lm_head(hc_mixer(pts_w[i : min(pts_w.shape[0], i + 32)])).float() for i in range(0, pts_w.shape[0], 32)], dim=0)
                    pol_w = torch.stack(_sum_logps_from_logits(lg_w, w_tgt[off_w : off_w + cw].to(head_dev), w_cnt[s:e]))

                with single_layer_detached_context(H_l[s:e].to(layer_dev)) as hl_d:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_l, pe_l, ple_l, s, e, n_pairs, layer_dev)
                    hl_out = layer(hl_d, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts_l = _gather_positions(hl_out, l_pos[s:e]).to(head_dev) + skip_l[off_l : off_l + cl]
                    lg_l = torch.cat([lm_head(hc_mixer(pts_l[i : min(pts_l.shape[0], i + 32)])).float() for i in range(0, pts_l.shape[0], 32)], dim=0)
                    pol_l = torch.stack(_sum_logps_from_logits(lg_l, l_tgt[off_l : off_l + cl].to(head_dev), l_cnt[s:e]))

                l_dpo = -F.logsigmoid(beta * ((pol_w - ref_w[s:e]) - (pol_l - ref_l[s:e]))).sum() / float(n_pairs)
                l_nll = -pol_w.sum() / float(max(w_tgt.shape[0], 1))
                (l_dpo + lambda_nll * l_nll).backward()
                dpo_sum += float(l_dpo.item())
                off_w += cw
                off_l += cl

            off_c = 0
            cal_sum = 0.0
            for s in range(0, n_c, 4):
                e = min(n_c, s + 4)
                c_cnt = sum(len(p) for p in cal_pos[s:e])
                with single_layer_detached_context(H_c[s:e].to(layer_dev)) as hc_d:
                    cm_cs, pe_cs, ple_cs = slice_layer_inputs(cm_c, pe_c, ple_c, s, e, n_c, layer_dev)
                    hc_out = layer(hc_d, position_embeddings=pe_cs, attention_mask=cm_cs["indexed_attention"], conv_mask=cm_cs["linear_attention"], cache=None, ple_input_ids=ple_cs)
                    pts_c = _gather_positions(hc_out, cal_pos[s:e]).to(head_dev) + skip_c[off_c : off_c + c_cnt]
                    lg_c = lm_head(hc_mixer(pts_c)).float()
                    bc = base_cal_logits[off_c : off_c + c_cnt].to(head_dev)
                    l_cal_mb = (F.softmax(bc, dim=-1) * (F.log_softmax(bc, dim=-1) - F.log_softmax(lg_c, dim=-1))).sum(dim=-1).sum() / float(n_c_pts)
                    loss_c = lambda_cal * l_cal_mb
                    if s == 0:
                        l_reg = sum((p.float() ** 2).sum() for p in train_params)
                        loss_c = loss_c + lambda_reg * l_reg.to(head_dev)
                    loss_c.backward()
                    cal_sum += float(l_cal_mb.item())
                off_c += c_cnt

            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            last_log = {"dpo_loss": round(dpo_sum, 4), "cal_kl": round(cal_sum, 5)}

        for w in active_w:
            w.freeze_adapter()
        prev_l = l_idx
        layer_logs.append({"layer": l_idx, **last_log})
        print(f"    [O1-DPO L{l_idx}] {last_log}", flush=True)

    return mgr, {"method": "CachedRef_O1_ResSkip_DPO", "target_layers": target_layers, "layer_logs": layer_logs, "wall_time_sec": round(time.perf_counter() - t0, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["bio_logic", "pop_culture", "code_api"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dpo_layers = list(DEFAULT_DPO_LAYERS)
    for fn in ("phase1_anatomy_cartography_dual_t4.json", "phase1_anatomy_cartography_single_t4.json"):
        p = LAB_DIR / fn
        if p.exists():
            dpo_layers = json.loads(p.read_text()).get("recommended_targets", {}).get("dpo", dpo_layers)
            break

    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    cal_texts, kl_texts = load_smoltalk_disjoint_qwen4(tok)

    # Full-backprop DPO OOM benchmark on first domain
    b0 = get_domain_batch(args.domains[0], args.seed)
    print(f"[phase3] Benchmarking Full-Backprop DPO baseline (dpo_layers={dpo_layers})...", flush=True)
    full_dpo = benchmark_full_backprop_dpo(model, tok, b0["pref_train"], static_mb)
    print("  [FullBP-DPO]", full_dpo, flush=True)

    summary = [{"full_backprop_baseline": full_dpo}]
    for domain in args.domains:
        batch = get_domain_batch(domain, args.seed)
        base_win = evaluate_implicit_dpo_win(model, tok, batch["pref_eval"], device="cuda:0")
        print(f"\n=== Phase 3 DPO | domain={domain} base={base_win} ===", flush=True)

        with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_z:
            mgr_z, diag_z = synthesize_zero_bp_pref_ridge_dpo(model, tok, batch["pref_train"], cal_texts, dpo_layers, "cuda:0")
        win_z = evaluate_implicit_dpo_win(model, tok, batch["pref_eval"], device="cuda:0")
        ret_z = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=mgr_z)
        rec_z = {
            "phase": "phase3_dpo", "method": "ZeroBackprop_Pref_Ridge_DPO", "mode": meta["device_mode"],
            "domain": domain, "seed": args.seed, "base_eval": base_win, "eval": win_z,
            "retention": ret_z, "overhead_mb": round(g_z.metrics.activation_vram_overhead_mb, 2), "diag": diag_z,
        }
        log_experiment_jsonl(rec_z)
        summary.append(rec_z)
        print("  [ZeroBP-DPO]", win_z, ret_z, f"ovh={rec_z['overhead_mb']}MB", flush=True)
        mgr_z.uninstall()
        cleanup_cuda()

        with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o:
            mgr_o, diag_o = synthesize_o1_resskip_dpo(model, tok, batch["pref_train"], cal_texts, dpo_layers, "cuda:0")
        win_o = evaluate_implicit_dpo_win(model, tok, batch["pref_eval"], device="cuda:0")
        ret_o = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=mgr_o)
        rec_o = {
            "phase": "phase3_dpo", "method": "CachedRef_O1_ResSkip_DPO", "mode": meta["device_mode"],
            "domain": domain, "seed": args.seed, "base_eval": base_win, "eval": win_o,
            "retention": ret_o, "overhead_mb": round(g_o.metrics.activation_vram_overhead_mb, 2), "diag": diag_o,
        }
        log_experiment_jsonl(rec_o)
        summary.append(rec_o)
        print("  [O1-DPO]", win_o, ret_o, f"ovh={rec_o['overhead_mb']}MB", flush=True)
        mgr_o.uninstall()
        cleanup_cuda()

    out_path = LAB_DIR / f"phase3_dpo_summary_{meta['device_mode']}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[phase3] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
