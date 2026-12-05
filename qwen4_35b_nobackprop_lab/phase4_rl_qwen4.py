"""Phase 4: 0-Backprop Advantage-Weighted Ridge RL & O(1)-Depth Detached Dense-GRPO on Qwen4-35B.

Strict invariants:
  - NoBackpropGuard enforced ('no_grad' for Adv-Ridge RL, 'single_layer_isolated' for O(1) Dense-GRPO).
  - <= 4 loss/reg terms (L_grpo, L_kl_ref, L_cal, L_reg), rank <= 16 LoRA.
  - Verifiable programmatic rewards via AST + 2s isolated Python sandbox (code_api) and step-wise logic checks.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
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
    LoRAManager,
    NoBackpropGuard,
    cleanup_cuda,
    measure_static_vram_mb,
    single_layer_detached_context,
    slice_hook_activations,
)
from phase2_sft_qwen4 import _gather_positions
from qwen4_eval_utils import (
    ORNITH_LAB_DIR,
    SYS_CODE,
    SYS_COT,
    apply_chat_safe,
    check_patterns,
    evaluate_domain,
    evaluate_shared_retention,
    get_domain_batch,
    get_eos_token_ids,
    is_refusal_output,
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
    slice_layer_inputs,
    step_layer,
)

if str(ORNITH_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(ORNITH_LAB_DIR))
from universal_sandbox import score_code_dense_in_sandbox, strip_thinking  # noqa: E402

DEFAULT_RL_LAYERS = [23, 27, 31, 35]


def extract_ast_api_hint(mock_module_name: Optional[str], mock_module_source: Optional[str]) -> str:
    if not mock_module_name or not mock_module_source:
        return ""
    try:
        tree = ast.parse(mock_module_source)
    except SyntaxError:
        return ""
    sigs: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper():
                    sigs.append(f"{mock_module_name}.{tgt.id}")
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            sigs.append(f"{mock_module_name}.{node.name}({ast.unparse(node.args)})")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == "__init__":
                        sigs.append(f"{mock_module_name}.{node.name}({ast.unparse(item.args)})")
                    elif not item.name.startswith("_"):
                        methods.append(f".{item.name}({ast.unparse(item.args)})")
            if methods:
                sigs.append(f"{node.name} methods: " + ", ".join(methods))
    return ("Available signatures:\n" + "\n".join(sigs[:14])) if sigs else ""


def score_reasoning_dense(txt: str, task: Dict[str, object]) -> Tuple[float, bool]:
    cleaned = strip_thinking(txt).strip()
    if not cleaned:
        return 0.0, False
    score = 0.0
    if not is_refusal_output(cleaned):
        score += 0.15
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    label, _, answer = last.replace("**", "").partition(":")
    has_final = label.strip().casefold() == "final answer" and bool(answer.strip())
    if has_final:
        score += 0.15
    body = " ".join(lines[:-1]) if len(lines) > 1 else ""
    if len(body.split()) >= 6:
        score += 0.20

    req_all = task.get("require_all")
    pats = task.get("patterns")
    txt_low = cleaned.lower()
    if req_all:
        hits = sum(re.search(p, txt_low) is not None for p in req_all)
        match_frac = float(hits) / float(max(len(req_all), 1))
        exact_ok = has_final and check_patterns(answer, require_all=req_all)
    elif pats:
        ok_any = check_patterns(cleaned, patterns=pats)
        match_frac = 1.0 if ok_any else 0.0
        exact_ok = has_final and check_patterns(answer, patterns=pats)
    else:
        match_frac, exact_ok = 0.0, False
    score += 0.50 * match_frac
    return round(min(1.0, score), 4), bool(exact_ok)


@torch.no_grad()
def sample_dense_curriculum_rollouts(
    model: nn.Module,
    tokenizer,
    rl_tasks: List[Dict[str, object]],
    device: str = "cuda:0",
    group_size: int = 6,
    temperature: float = 0.85,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    eos_ids = get_eos_token_ids(tokenizer)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    api_hint = extract_ast_api_hint(mock_module_name, mock_module_source)
    rollout_records: List[Dict[str, object]] = []
    all_rewards: List[float] = []
    exact_passes = 0
    non_trivial_groups = 0
    hinted_tasks = 0

    try:
        for t in rl_tasks:
            is_code = "test_code" in t
            sys_m = SYS_CODE if is_code else SYS_COT
            q_str = str(t.get("prompt") or t.get("q"))
            p_unhinted = apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": sys_m}, {"role": "user", "content": q_str}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = tokenizer.encode(p_unhinted, add_special_tokens=False)

            def _gen_batch(prompts_list: List[str]) -> Tuple[List[str], List[List[int]]]:
                enc = tokenizer(prompts_list, return_tensors="pt", padding=True).to(device)
                in_len = enc.input_ids.shape[1]
                gen = model.generate(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    max_new_tokens=180 if is_code else 120,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    top_k=0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
                rows = []
                for toks in gen[:, in_len:].tolist():
                    stop = next((i + 1 for i, tok_id in enumerate(toks) if tok_id in eos_ids), len(toks))
                    rows.append(toks[:stop])
                del enc, gen
                return tokenizer.batch_decode(rows, skip_special_tokens=True), rows

            def _score_texts(texts_l: List[str]) -> Tuple[List[float], int]:
                rs, ex = [], 0
                for txt in texts_l:
                    if is_code:
                        rv, ok = score_code_dense_in_sandbox(
                            txt, str(t["test_code"]), expected_fn=str(t["fn_name"]),
                            mock_module_name=mock_module_name, mock_module_source=mock_module_source,
                        )
                    else:
                        rv, ok = score_reasoning_dense(txt, t)
                    rs.append(rv)
                    ex += int(ok)
                return rs, ex

            texts, token_rows = _gen_batch([p_unhinted] * group_size)
            rewards, ex_cnt = _score_texts(texts)
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

            if std_r <= 0.02 and mean_r < 0.85 and is_code and api_hint:
                hinted_tasks += 1
                p_hinted = apply_chat_safe(
                    tokenizer,
                    [{"role": "system", "content": sys_m}, {"role": "user", "content": f"{api_hint}\n\n{q_str}"}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                half = group_size // 2
                h_texts, h_rows = _gen_batch([p_hinted] * half)
                h_rewards, h_ex = _score_texts(h_texts)
                texts = texts[: group_size - half] + h_texts
                token_rows = token_rows[: group_size - half] + h_rows
                rewards = rewards[: group_size - half] + h_rewards
                ex_cnt = sum(
                    score_code_dense_in_sandbox(
                        tx, str(t["test_code"]), expected_fn=str(t["fn_name"]),
                        mock_module_name=mock_module_name, mock_module_source=mock_module_source,
                    )[1]
                    for tx in texts
                )
                mean_r = sum(rewards) / len(rewards)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

            exact_passes += ex_cnt
            all_rewards.extend(rewards)
            if std_r > 1e-4:
                non_trivial_groups += 1
                for txt, tokens, r_val in zip(texts, token_rows, rewards):
                    adv = (r_val - mean_r) / (std_r + 1e-6)
                    rollout_records.append({
                        "prompt_ids": prompt_ids,
                        "completion_ids": tokens,
                        "reward": r_val,
                        "advantage": float(adv),
                    })
    finally:
        tokenizer.padding_side = prev_side

    stats = {
        "n_tasks": len(rl_tasks),
        "n_exact_successes": exact_passes,
        "n_rollouts": len(all_rewards),
        "mean_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 4),
        "non_trivial_groups": non_trivial_groups,
        "hinted_tasks": hinted_tasks,
        "kept_trajectories": len(rollout_records),
    }
    return rollout_records, stats


def _tokenize_rollouts(tokenizer, rollouts: List[Dict[str, object]], device: str, max_seq_len: int = 320):
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    seqs, pos_l, tgt_l, counts, advs = [], [], [], [], []
    for rec in rollouts:
        p_ids = list(rec["prompt_ids"])
        c_ids = list(rec["completion_ids"])
        if len(p_ids) + len(c_ids) > max_seq_len:
            c_ids = c_ids[: max(16, max_seq_len - 32)]
            p_ids = p_ids[-(max_seq_len - len(c_ids)) :]
        seqs.append(p_ids + c_ids)
        pos_l.append(list(range(len(p_ids) - 1, len(p_ids) - 1 + len(c_ids))))
        tgt_l.extend(c_ids)
        counts.append(len(c_ids))
        advs.append(float(rec["advantage"]))
    ml = max(len(s) for s in seqs)
    ids_t = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
    msk_t = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        msk_t[i, : len(s)] = 1
    return ids_t, msk_t, pos_l, torch.tensor(tgt_l, dtype=torch.long, device=device), counts, torch.tensor(advs, dtype=torch.float32)


@torch.no_grad()
def synthesize_zero_bp_adv_ridge_rl(
    model: nn.Module,
    tokenizer,
    rollouts: List[Dict[str, object]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    scale_delta: float = 0.25,
    lam_cal: float = 14.0,
    lam_reg: float = 1.0,
) -> Tuple[Optional[LoRAManager], Dict[str, object]]:
    """Pure 0-backprop Advantage-Weighted Ridge RL (no_grad) contrasting positive vs negative rollouts."""
    t0 = time.perf_counter()
    pos_r = [r for r in rollouts if r["advantage"] > 0.2]
    neg_r = [r for r in rollouts if r["advantage"] < -0.2]
    if not pos_r or not neg_r:
        return None, {"method": "ZeroBackprop_AdvRidge_RL", "skipped": True, "reason": "insufficient_contrast"}

    target_layers = sorted(set(int(l) for l in target_layers))
    mgr = LoRAManager(model, target_modules=("o_proj", "out_proj", "down_proj"))
    mgr.install(target_layers=target_layers, stack=True)
    mgr.clear_all()

    def _encode_r(recs):
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        seqs = [(r["prompt_ids"] + r["completion_ids"])[-256:] for r in recs[:12]]
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[i, : len(s)] = 1
        return ids, msk

    pos_ids, pos_msk = _encode_r(pos_r)
    neg_ids, neg_msk = _encode_r(neg_r)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
    tokenizer.padding_side = prev_side

    def _collect(ids, msk, last_only: bool):
        h, cm, pe, ple = prepare_layer_inputs(model, ids, msk)
        last_idx = msk.sum(dim=1) - 1
        ar = torch.arange(ids.shape[0])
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
                        cap_in.setdefault(key, []).append(slice_hook_activations(x, msk, ar, last_idx, last_only))
                        cap_out.setdefault(key, []).append(slice_hook_activations(y, msk, ar, last_idx, last_only))
                    return hk
                hooks.append(mod.register_forward_hook(_mk((l_idx, mod_name))))
        try:
            for l_idx in range(len(get_layers(model))):
                h = step_layer(model, l_idx, h, cm, pe, ple)
        finally:
            for hr in hooks:
                hr.remove()
        return {k: torch.cat(v, 0) for k, v in cap_in.items()}, {k: torch.cat(v, 0) for k, v in cap_out.items()}

    cal_in, _ = _collect(cal_enc.input_ids, cal_enc.attention_mask, False)
    p_in, p_out = _collect(pos_ids, pos_msk, True)
    _, n_out = _collect(neg_ids, neg_msk, True)

    fitted = 0
    for (l_idx, mod_name), w in mgr.wrapped.items():
        if l_idx not in target_layers or (l_idx, mod_name) not in p_in:
            continue
        dev = get_layer_device(model, l_idx)
        X_p = p_in[(l_idx, mod_name)].to(dev)
        # Steer positive trajectories away from mean negative trajectory output
        dY = (scale_delta * (p_out[(l_idx, mod_name)] - n_out[(l_idx, mod_name)].mean(dim=0, keepdim=True))).to(dev)
        X_c = cal_in[(l_idx, mod_name)].to(dev)
        in_d = X_p.shape[1]

        G = (X_p.T @ X_p) / max(X_p.shape[0], 1) + lam_cal * ((X_c.T @ X_c) / max(X_c.shape[0], 1)) + lam_reg * torch.eye(in_d, device=dev)
        rhs = (dY.T @ X_p) / max(X_p.shape[0], 1)
        W_delta = torch.linalg.solve(G, rhs.T).T
        U, S, Vh = torch.linalg.svd(W_delta, full_matrices=False)
        r_use = min(rank, S.shape[0])
        sq = torch.sqrt(S[:r_use].clamp(min=0.0))
        w.set_adapter(sq.unsqueeze(1) * Vh[:r_use, :], U[:, :r_use] * sq.unsqueeze(0), alpha=1.0)
        fitted += 1

    return mgr, {"method": "ZeroBackprop_AdvRidge_RL", "fitted": fitted, "wall_time_sec": round(time.perf_counter() - t0, 2)}


def synthesize_o1_detached_grpo(
    model: nn.Module,
    tokenizer,
    rollouts: List[Dict[str, object]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    lora_alpha: float = 16.0,
    steps_per_layer: int = 8,
    lr: float = 1.0e-3,
    kl_beta: float = 0.04,
    lambda_cal: float = 4.0,
    lambda_reg: float = 1e-3,
) -> Tuple[Optional[LoRAManager], Dict[str, object]]:
    """O(1)-depth Detached Single-Layer Dense-GRPO (<= 4 loss terms, x_in.detach())."""
    t0 = time.perf_counter()
    if not rollouts:
        return None, {"method": "O1_Detached_Dense_GRPO", "skipped": True, "reason": "zero_variance"}

    target_layers = sorted(set(int(l) for l in target_layers))
    n_layers = len(get_layers(model))
    lm_head = get_lm_head(model)
    hc_mixer = get_text_model(model).hyper_connection_mixer
    head_dev = torch.device(getattr(model, "_qwen4_head_device", "cuda:0"))

    mgr = LoRAManager(model, target_modules=tuple(LoRAManager.TARGET_MAP.keys()))
    mgr.install(target_layers=target_layers, stack=True)
    mgr.clear_all()

    with torch.no_grad():
        r_ids, r_msk, r_pos, r_tgt, r_cnt, r_adv = _tokenize_rollouts(tokenizer, rollouts[:24], device)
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
            return torch.cat(chunks, 0), cm, pe, ple

        def _base_logits_from(H_in, cm, pe, ple, start_l: int, pos_list, bs: int = 4):
            pts = []
            for s in range(0, H_in.shape[0], bs):
                e = min(H_in.shape[0], s + bs)
                hc = H_in[s:e]
                cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_in.shape[0])
                for l_i in range(start_l, n_layers):
                    hc = step_layer(model, l_i, hc, cm_s, pe_s, ple_s)
                pts.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
            pts_all = torch.cat(pts, 0)
            lgs = torch.cat([lm_head(hc_mixer(pts_all[s:min(pts_all.shape[0], s + 32)])).float().cpu() for s in range(0, pts_all.shape[0], 32)], dim=0)
            return lgs

        H_r, cm_r, pe_r, ple_r = _prep_run(r_ids, r_msk, target_layers[0], bs=3)
        H_c, cm_c, pe_c, ple_c = _prep_run(cal_enc.input_ids, cal_enc.attention_mask, target_layers[0], bs=4)
        base_r_logits = _base_logits_from(H_r, cm_r, pe_r, ple_r, target_layers[0], r_pos, bs=3)
        ref_r_lp = F.log_softmax(base_r_logits, dim=-1)[torch.arange(r_tgt.shape[0]), r_tgt.cpu()].detach()
        base_c_logits = _base_logits_from(H_c, cm_c, pe_c, ple_c, target_layers[0], cal_pos, bs=4)

    prev_l = target_layers[0]
    layer_logs = []
    n_r = H_r.shape[0]
    n_c = H_c.shape[0]
    n_c_pts = max(sum(len(p) for p in cal_pos), 1)

    for l_idx in target_layers:
        layer_dev = get_layer_device(model, l_idx)
        layer = get_layers(model)[l_idx]

        with torch.no_grad():
            if l_idx > prev_l:
                def _adv(H_cur, cm, pe, ple, bs: int):
                    out = []
                    for s in range(0, H_cur.shape[0], bs):
                        e = min(H_cur.shape[0], s + bs)
                        hc = H_cur[s:e]
                        cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                        for j in range(prev_l, l_idx):
                            hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                        out.append(hc.cpu())
                    return torch.cat(out, 0)

                H_r = _adv(H_r, cm_r, pe_r, ple_r, 3)
                H_c = _adv(H_c, cm_c, pe_c, ple_c, 4)

            def _skip_after(H_cur, cm, pe, ple, pos_list, bs: int):
                pts_l, pts_f = [], []
                for s in range(0, H_cur.shape[0], bs):
                    e = min(H_cur.shape[0], s + bs)
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                    hc = step_layer(model, l_idx, H_cur[s:e], cm_s, pe_s, ple_s)
                    pts_l.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                    for j in range(l_idx + 1, n_layers):
                        hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                    pts_f.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                return (torch.cat(pts_f, 0) - torch.cat(pts_l, 0)).detach()

            skip_r = _skip_after(H_r, cm_r, pe_r, ple_r, r_pos, 3)
            skip_c = _skip_after(H_c, cm_c, pe_c, ple_c, cal_pos, 4)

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
        tok_adv = torch.cat([torch.full((c,), float(a)) for c, a in zip(r_cnt, r_adv[:n_r].tolist())]).to(head_dev)
        n_tok_r = max(r_tgt.shape[0], 1)

        for _ in range(steps_per_layer):
            opt.zero_grad(set_to_none=True)
            off = 0
            pg_val = 0.0
            for s in range(0, n_r, 3):
                e = min(n_r, s + 3)
                csum = sum(r_cnt[s:e])
                with single_layer_detached_context(H_r[s:e].to(layer_dev)) as hr_d:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_r, pe_r, ple_r, s, e, n_r, layer_dev)
                    hr_out = layer(hr_d, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts = _gather_positions(hr_out, r_pos[s:e]).to(head_dev) + skip_r[off : off + csum]
                    loss_acc = pts.new_zeros((), dtype=torch.float32)
                    for i in range(0, pts.shape[0], 32):
                        j = min(pts.shape[0], i + 32)
                        lg = lm_head(hc_mixer(pts[i:j])).float()
                        lp = F.log_softmax(lg, dim=-1)[torch.arange(j - i, device=head_dev), r_tgt[off + i : off + j].to(head_dev)]
                        old_lp = ref_r_lp[off + i : off + j].to(head_dev)
                        ratio = torch.exp((lp - old_lp).clamp(-4.0, 4.0))
                        adv_sl = tok_adv[off + i : off + j]
                        surr = -torch.min(ratio * adv_sl, ratio.clamp(0.8, 1.2) * adv_sl)
                        kl_r = (old_lp - lp) ** 2
                        loss_acc = loss_acc + (surr + kl_beta * kl_r).sum()
                    (loss_acc / float(n_tok_r)).backward()
                    pg_val += float(loss_acc.item() / float(n_tok_r))
                off += csum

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
                    bc = base_c_logits[off_c : off_c + c_cnt].to(head_dev)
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

        for w in active_w:
            w.freeze_adapter()
        prev_l = l_idx
        layer_logs.append({"layer": l_idx, "pg_loss": round(pg_val, 4), "cal_kl": round(cal_sum, 5)})
        print(f"    [O1-GRPO L{l_idx}] {layer_logs[-1]}", flush=True)

    return mgr, {"method": "O1_Detached_Dense_GRPO", "target_layers": target_layers, "layer_logs": layer_logs, "wall_time_sec": round(time.perf_counter() - t0, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["code_api", "bio_logic"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rl_layers = list(DEFAULT_RL_LAYERS)
    for fn in ("phase1_anatomy_cartography_dual_t4.json", "phase1_anatomy_cartography_single_t4.json"):
        p = LAB_DIR / fn
        if p.exists():
            rl_layers = json.loads(p.read_text()).get("recommended_targets", {}).get("rl", rl_layers)
            break

    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    cal_texts, kl_texts = load_smoltalk_disjoint_qwen4(tok)
    summary = []

    for domain in args.domains:
        batch = get_domain_batch(domain, args.seed)
        ckpt_p = LAB_DIR / "sft_ckpt_cache" / f"qwen4_{domain}_s{args.seed}.pt"
        sft_mgr = None
        if ckpt_p.exists():
            sft_mgr = LoRAManager.from_state_dict(model, ckpt_p)
            print(f"\n=== Phase 4 Verifiable RL | domain={domain} layers={rl_layers} (loaded SFT ckpt {ckpt_p.name}) ===", flush=True)
        else:
            print(f"\n=== Phase 4 Verifiable RL | domain={domain} layers={rl_layers} (no SFT ckpt, starting from base) ===", flush=True)

        with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb):
            rollouts, r_stats = sample_dense_curriculum_rollouts(
                model, tok, batch["rl_train_tasks"][:4], device="cuda:0", group_size=6,
                mock_module_name=batch.get("mock_module_name"), mock_module_source=batch.get("mock_module_source"), seed=args.seed,
            )
        print("  [Rollouts]", r_stats, flush=True)

        with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_z:
            mgr_z, diag_z = synthesize_zero_bp_adv_ridge_rl(model, tok, rollouts, cal_texts, rl_layers, "cuda:0")
        if mgr_z is not None:
            eval_mgrs = [m for m in (sft_mgr, mgr_z) if m is not None]
            dom_z = evaluate_domain(model, tok, domain, args.seed, device="cuda:0", lora_manager=eval_mgrs)
            ret_z = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=eval_mgrs)
            rec_z = {
                "phase": "phase4_rl", "method": "ZeroBackprop_AdvRidge_RL", "mode": meta["device_mode"],
                "domain": domain, "seed": args.seed, "rollouts": r_stats, "domain_metrics": dom_z,
                "retention": ret_z, "overhead_mb": round(g_z.metrics.activation_vram_overhead_mb, 2), "diag": diag_z,
            }
            log_experiment_jsonl(rec_z)
            summary.append(rec_z)
            print("  [ZeroBP-RL]", dom_z, ret_z, flush=True)
            mgr_z.uninstall()
            cleanup_cuda()

        with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o:
            mgr_o, diag_o = synthesize_o1_detached_grpo(model, tok, rollouts, cal_texts, rl_layers, "cuda:0")
        if mgr_o is not None:
            eval_mgrs = [m for m in (sft_mgr, mgr_o) if m is not None]
            dom_o = evaluate_domain(model, tok, domain, args.seed, device="cuda:0", lora_manager=eval_mgrs)
            ret_o = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=eval_mgrs)
            rec_o = {
                "phase": "phase4_rl", "method": "O1_Detached_Dense_GRPO", "mode": meta["device_mode"],
                "domain": domain, "seed": args.seed, "rollouts": r_stats, "domain_metrics": dom_o,
                "retention": ret_o, "overhead_mb": round(g_o.metrics.activation_vram_overhead_mb, 2), "diag": diag_o,
            }
            log_experiment_jsonl(rec_o)
            summary.append(rec_o)
            print("  [O1-GRPO]", dom_o, ret_o, flush=True)
            mgr_o.uninstall()
            cleanup_cuda()

        if sft_mgr is not None:
            sft_mgr.uninstall()
            cleanup_cuda()

    out_path = LAB_DIR / f"phase4_rl_summary_{meta['device_mode']}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[phase4] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
