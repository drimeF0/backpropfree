"""Mechanism 2 & 3 (Iters 22-23): Dense Programmatic Shaping, Hint-Curriculum GRPO, & Joint Subspace-MeZO RL.

Strictly backprop-free wrt the full transformer:
  - Rule (a): Single-Layer Detached Dense-GRPO (x_in.detach(), <= 4 loss terms, cartography rl_layers).
  - Rule (b): Pure torch.no_grad() Joint Subspace-MeZO GRPO optimizing all rl_layers simultaneously.
"""

from __future__ import annotations

import ast
import math
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from iter_1_transfer_cot_block import UnifiedTransferManager
from iter_3_hybrid_svd_transfer import _init_svd_null_lora
from o1_verifiable_rl import _tokenize_rollouts
from probes import gather_positions
from unified_model_utils import (
    ModelSpec,
    apply_chat_safe,
    get_eos_token_ids,
    get_layer_type,
    get_layers,
    get_lm_head,
    get_lm_norm,
    get_rmsnorm_gamma,
    prepare_layer_inputs_unified,
    slice_cm_map,
    slice_pe,
    step_layer_unified,
)
from universal_eval import SYS_CODE, SYS_COT, check_patterns, is_refusal_output, safe_linalg_svd, safe_svd_lowrank
from universal_sandbox import score_code_dense_in_sandbox, strip_thinking
from universal_sft import _chunked_step_range, compute_skip_residual


def extract_ast_api_hint(mock_module_name: Optional[str], mock_module_source: Optional[str]) -> str:
    """Extract pure syntactic API signatures via ast.parse (zero regex, zero doc prose)."""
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
    if not sigs:
        return ""
    return "Available signatures:\n" + "\n".join(sigs[:14])


def score_reasoning_dense(txt: str, task: Dict[str, object]) -> Tuple[float, bool]:
    """Deterministic programmatic reward in [0.0, 1.0] for multi-hop reasoning tasks."""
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
        match_frac = 0.0
        exact_ok = False
    score += 0.50 * match_frac
    return round(min(1.0, score), 4), bool(exact_ok)


@torch.no_grad()
def sample_dense_curriculum_rollouts(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    rl_tasks: List[Dict[str, object]],
    device: str,
    group_size: int = 8,
    temperature: float = 0.85,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    reasoning_cues: Optional[List[Dict[str, str]]] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Sample G rollouts with deterministic dense shaping + curriculum signature hints if zero-variance."""
    eos_ids = get_eos_token_ids(tokenizer)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    api_hint = extract_ast_api_hint(mock_module_name, mock_module_source)
    qa_cues = [it for it in (reasoning_cues or []) if it.get("mode") == "qa"]

    def _cue_for_question(q: str) -> str:
        if not qa_cues:
            return ""
        q_words = {w.lower() for w in re.findall(r"\w+", q) if len(w) >= 4}
        scored = []
        for it in qa_cues:
            u_words = {w.lower() for w in re.findall(r"\w+", it["user"]) if len(w) >= 4}
            ov = len(q_words & u_words)
            if ov > 0:
                scored.append((ov, f"- {it['user']} -> {it['target']}"))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return ""
        return "Recalled notes:\n" + "\n".join(x[1] for x in scored[:4])

    rollout_records: List[Dict[str, object]] = []
    all_rewards: List[float] = []
    exact_passes = 0
    non_trivial_groups = 0
    hinted_tasks = 0
    exact_per_task: List[int] = []
    mean_per_task: List[float] = []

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
                    max_new_tokens=220 if is_code else 160,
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
                    stop = next((i + 1 for i, tok in enumerate(toks) if tok in eos_ids), len(toks))
                    rows.append(toks[:stop])
                del enc, gen
                return tokenizer.batch_decode(rows, skip_special_tokens=True), rows

            def _score_texts(texts_l: List[str]) -> Tuple[List[float], int]:
                rs, ex = [], 0
                for txt in texts_l:
                    if is_code:
                        r_val, ok = score_code_dense_in_sandbox(
                            txt, str(t["test_code"]), expected_fn=str(t["fn_name"]),
                            mock_module_name=mock_module_name, mock_module_source=mock_module_source,
                        )
                    else:
                        r_val, ok = score_reasoning_dense(txt, t)
                    rs.append(r_val)
                    ex += int(ok)
                return rs, ex

            texts, token_rows = _gen_batch([p_unhinted] * group_size)
            rewards, ex_cnt = _score_texts(texts)
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

            # Curriculum hint exploration ONLY if unassisted group has near-zero variance & low score
            if std_r <= 0.02 and mean_r < 0.85:
                hint = api_hint if is_code else _cue_for_question(q_str)
                if hint:
                    hinted_tasks += 1
                    p_hinted = apply_chat_safe(
                        tokenizer,
                        [{"role": "system", "content": sys_m}, {"role": "user", "content": f"{hint}\n\n{q_str}"}],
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
                        (score_code_dense_in_sandbox(tx, str(t["test_code"]), expected_fn=str(t["fn_name"]),
                                                     mock_module_name=mock_module_name, mock_module_source=mock_module_source)[1]
                         if is_code else score_reasoning_dense(tx, t)[1])
                        for tx in texts
                    )
                    mean_r = sum(rewards) / len(rewards)
                    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

            exact_passes += ex_cnt
            exact_per_task.append(ex_cnt)
            mean_per_task.append(round(mean_r, 4))
            all_rewards.extend(rewards)
            if std_r > 1e-4:
                non_trivial_groups += 1
                for txt, tokens, r_val in zip(texts, token_rows, rewards):
                    adv = (r_val - mean_r) / (std_r + 1e-6)
                    rollout_records.append({
                        "prompt": p_unhinted,
                        "completion": txt,
                        "prompt_ids": prompt_ids,
                        "completion_ids": tokens,
                        "reward": r_val,
                        "advantage": float(adv),
                    })
    finally:
        tokenizer.padding_side = prev_side

    stats = {
        "n_tasks": len(rl_tasks),
        "exact_per_task": exact_per_task,
        "mean_reward_per_task": mean_per_task,
        "n_exact_successes": exact_passes,
        "n_rollouts": len(all_rewards),
        "group_size": group_size,
        "mean_rollout_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 4),
        "non_trivial_groups": non_trivial_groups,
        "hinted_tasks": hinted_tasks,
        "kept_trajectories": len(rollout_records),
    }
    return rollout_records, stats


# ---------------------------------------------------------------------------
# Rule (b): Pure torch.no_grad() Joint Subspace-MeZO GRPO (0 .backward())
# ---------------------------------------------------------------------------

@torch.no_grad()
def synthesize_subspace_mezo_rl(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    rl_tasks: List[Dict[str, object]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    r: int = 16,
    lora_alpha: float = 16.0,
    alpha_null: float = 8.0,
    group_size: int = 8,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    lambda_cal_kl: float = 0.75,
    n_es_steps: int = 10,
    es_eps: float = 0.04,
    es_lr: float = 0.08,
    existing_mgr: Optional[UnifiedTransferManager] = None,
    seed: int = 42,
    precomputed_rollouts: Optional[Tuple[List[Dict[str, object]], Dict[str, object]]] = None,
) -> Tuple[Optional[UnifiedTransferManager], Dict[str, object]]:
    """Pure no_grad() Antithetic Subspace-MeZO optimizing ALL rl_layers jointly on end-to-end GRPO."""
    t0 = time.perf_counter()
    target_layers = sorted(set(int(l) for l in target_layers))
    if existing_mgr is not None:
        existing_mgr.freeze_all()
        existing_mgr.set_all_active(True)

    if precomputed_rollouts is not None:
        rollout_records, r_stats = precomputed_rollouts
    else:
        rollout_records, r_stats = sample_dense_curriculum_rollouts(
            model, tokenizer, spec, rl_tasks, device,
            group_size=group_size, mock_module_name=mock_module_name,
            mock_module_source=mock_module_source, seed=seed,
        )
    if not rollout_records:
        return None, {
            "method": "Subspace_MeZO_Joint_GRPO",
            "target_layers": target_layers,
            "skipped_zero_variance": True,
            "rollout_stats": r_stats,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    mgr = UnifiedTransferManager(model, target_layers=target_layers, r=r, lora_alpha=lora_alpha)
    mgr.freeze_all()
    mgr.set_all_active(False)

    n_layers = len(get_layers(model))
    lm_norm = get_lm_norm(model)
    lm_head = get_lm_head(model)
    eps_rms = float(getattr(lm_norm, "variance_epsilon", getattr(lm_norm, "eps", 1e-6)))
    gamma = get_rmsnorm_gamma(lm_norm).to(device=device, dtype=torch.float32)
    W_lm_raw = lm_head.weight
    is_large = spec.hidden_size >= 2048
    fwd_bs = 4 if is_large else 12

    r_ids, r_msk, r_pos, r_tgt, r_cnt, r_adv = _tokenize_rollouts(tokenizer, rollout_records, device)
    r_mask_bool = r_msk.bool()

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
    cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
    cal_pos = [[max(0, min(L - 1, int(k * L / 4))) for k in range(1, 4)] for L in cal_lens]
    tokenizer.padding_side = prev_side
    cal_mask_bool = cal_enc.attention_mask.bool()

    # Precompute entry states at target_layers[0] & reference log-probs / cal probs ONCE
    h0_r, cm_r, pe_r, tp_r = prepare_layer_inputs_unified(model, r_ids, r_msk)
    H_r0 = _chunked_step_range(model, 0, target_layers[0], h0_r, cm_r, pe_r, tp_r, fwd_bs, mask_bool=r_mask_bool)
    h_fin_r0 = _chunked_step_range(model, target_layers[0], n_layers, H_r0, cm_r, pe_r, tp_r, fwd_bs, mask_bool=r_mask_bool)
    pts_r0 = gather_positions(h_fin_r0, r_pos)
    ref_tok_lps: List[torch.Tensor] = []
    for s in range(0, pts_r0.shape[0], 32):
        e = min(pts_r0.shape[0], s + 32)
        lp = F.log_softmax(lm_head(lm_norm(pts_r0[s:e])).float(), dim=-1)
        ref_tok_lps.append(lp[torch.arange(e - s, device=device), r_tgt[s:e]])
    ref_tok_lp_all = torch.cat(ref_tok_lps, dim=0)

    # Compute positive-advantage residual direction for U_basis initialization
    tok_adv_list = [av for av, c in zip(r_adv.tolist(), r_cnt) for _ in range(c)]
    tok_adv = torch.tensor(tok_adv_list, dtype=torch.float32, device=device)
    counts = torch.tensor(r_cnt, device=device)
    token_weights = (counts.float().reciprocal() / len(r_cnt)).repeat_interleave(counts)

    # Sample up to 256 rollout positions for SVD U_basis
    n_tot_r = pts_r0.shape[0]
    samp_idx = torch.linspace(0, n_tot_r - 1, steps=min(n_tot_r, 256)).round().long().to(device)
    hv_s = pts_r0[samp_idx].float()
    td_s = r_tgt[samp_idx]
    av_s = tok_adv[samp_idx].clamp(-1.5, 1.5).unsqueeze(1)
    inv_rms = torch.rsqrt((hv_s * hv_s).mean(dim=-1, keepdim=True) + eps_rms)
    h_hat = hv_s * inv_rms
    gz = F.softmax(lm_head((h_hat * gamma.unsqueeze(0)).to(W_lm_raw.dtype)).float(), dim=-1)
    gz[torch.arange(hv_s.shape[0], device=device), td_s] -= 1.0
    g_norm = (gz.to(W_lm_raw.dtype) @ W_lm_raw).float() * gamma.unsqueeze(0)
    g_h = inv_rms * (g_norm - (g_norm * h_hat).mean(dim=-1, keepdim=True) * h_hat)
    dH_sample = av_s * ((-g_h) / g_h.norm(dim=-1, keepdim=True).clamp(min=1e-8))
    u_dh, _, _ = safe_linalg_svd(dH_sample.T)
    U_global = u_dh[:, :r].contiguous()  # (d_model, r)
    del h_fin_r0, pts_r0, hv_s, gz, g_norm, g_h, dH_sample, u_dh

    h0_c, cm_c, pe_c, tp_c = prepare_layer_inputs_unified(model, cal_enc.input_ids, cal_enc.attention_mask)
    H_c0 = _chunked_step_range(model, 0, target_layers[0], h0_c, cm_c, pe_c, tp_c, fwd_bs, mask_bool=cal_mask_bool)
    h_fin_c0 = _chunked_step_range(model, target_layers[0], n_layers, H_c0, cm_c, pe_c, tp_c, fwd_bs, mask_bool=cal_mask_bool)
    pts_c0 = gather_positions(h_fin_c0, cal_pos)
    p_cal_chunks = []
    for s in range(0, pts_c0.shape[0], 32):
        e = min(pts_c0.shape[0], s + 32)
        p_cal_chunks.append(F.softmax(lm_head(lm_norm(pts_c0[s:e])).float(), dim=-1).half().cpu())
    p_cal_store = torch.cat(p_cal_chunks, dim=0).to("cpu" if is_large else device)
    m_cal = max(sum(len(p) for p in cal_pos), 1)
    del h_fin_c0, pts_c0
    if is_large:
        torch.cuda.empty_cache()

    # Initialize Contrastive Null-Space lora_A & compact [r, r] subspace parameters M_w on o_proj/out_proj + down_proj
    active_keys: List[Tuple[int, str]] = []
    U_bases: Dict[Tuple[int, str], torch.Tensor] = {}
    M_mats: Dict[Tuple[int, str], torch.Tensor] = {}

    hr_tmp, hc_tmp = H_r0, H_c0
    r_boundary_pos = [[p[0]] for p in r_pos]
    for idx_s, l_idx in enumerate(target_layers):
        lt = get_layer_type(model, l_idx)
        layer_mods = ("o_proj" if lt != "linear_attention" else "out_proj", "down_proj")
        for mod_key in layer_mods:
            key = (l_idx, mod_key)
            w = mgr.wrapped[key]
            xr_l, xc_l = [], []
            for s in range(0, hr_tmp.shape[0], fwd_bs):
                e = min(hr_tmp.shape[0], s + fwd_bs)
                bc, sl = e - s, hr_tmp.shape[1]
                def _hk_r(m, inp, out):
                    xr_l.append(gather_positions(inp[0].detach().reshape(bc, sl, -1), r_boundary_pos[s:e]).float())
                hr_h = w.register_forward_hook(_hk_r)
                _ = step_layer_unified(model, l_idx, hr_tmp[s:e], slice_cm_map(cm_r, s, e, hr_tmp.shape[0]), slice_pe(pe_r, s, e, hr_tmp.shape[0]), tp_r[s:e])
                hr_h.remove()
            for s in range(0, hc_tmp.shape[0], fwd_bs):
                e = min(hc_tmp.shape[0], s + fwd_bs)
                mf = cal_mask_bool[s:e].reshape(-1)
                def _hk_c(m, inp, out):
                    xg = inp[0].detach().reshape(-1, inp[0].shape[-1])[mf].float()
                    if xg.shape[0] > 260:
                        xg = xg[:: max(1, xg.shape[0] // 260)][:260]
                    xc_l.append(xg.cpu())
                hc_h = w.register_forward_hook(_hk_c)
                _ = step_layer_unified(model, l_idx, hc_tmp[s:e], slice_cm_map(cm_c, s, e, hc_tmp.shape[0]), slice_pe(pe_c, s, e, hc_tmp.shape[0]), tp_c[s:e])
                hc_h.remove()
            x_c = torch.cat(xc_l, dim=0)
            if x_c.shape[0] > 768:
                x_c = x_c[:: max(1, x_c.shape[0] // 768)][:768]
            x_tilde = x_c.to(device=device, dtype=torch.float32) / math.sqrt(max(x_c.shape[0], 1))
            mean_var = max(float((x_tilde * x_tilde).sum().item()) / float(max(x_tilde.shape[1], 1)), 1e-8)
            q_k = min(96, x_tilde.shape[0] - 2, x_tilde.shape[1] - 2)
            _, sv, v_mat = safe_svd_lowrank(x_tilde, q=max(8, q_k), niter=2)
            c_damp = (1.0 - torch.rsqrt(1.0 + alpha_null * (sv * sv) / mean_var)).float().detach()
            x_r_cat = torch.cat(xr_l, dim=0)
            if x_r_cat.shape[0] > r + 2:
                _init_svd_null_lora(w, v_mat.half().detach(), c_damp, x_r_cat, seed_val=15000 * l_idx + len(active_keys))
            else:
                w.set_precond_and_init(v_mat.half().detach(), c_damp, seed_val=15000 * l_idx + len(active_keys))
            w.merge_precond_and_freeze()
            w.active = True
            active_keys.append(key)
            U_bases[key] = U_global.clone()
            M_mats[key] = torch.zeros((r, r), device=device, dtype=torch.float32)
            del x_c, x_tilde, sv, v_mat, c_damp, x_r_cat
        if idx_s + 1 < len(target_layers):
            nxt = target_layers[idx_s + 1]
            hr_tmp = _chunked_step_range(model, l_idx, nxt, hr_tmp, cm_r, pe_r, tp_r, fwd_bs, mask_bool=r_mask_bool)
            hc_tmp = _chunked_step_range(model, l_idx, nxt, hc_tmp, cm_c, pe_c, tp_c, fwd_bs, mask_bool=cal_mask_bool)
    del hr_tmp, hc_tmp

    def _apply_M(cur_M: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for k in active_keys:
            mgr.wrapped[k].lora_B.data.copy_(U_bases[k] @ cur_M[k])

    def _eval_joint_objective(cur_M: Dict[Tuple[int, str], torch.Tensor]) -> Tuple[float, float, float]:
        _apply_M(cur_M)
        h_fin_r = _chunked_step_range(model, target_layers[0], n_layers, H_r0, cm_r, pe_r, tp_r, fwd_bs, mask_bool=r_mask_bool)
        pts_r = gather_positions(h_fin_r, r_pos)
        pol_lps = []
        for s in range(0, pts_r.shape[0], 32):
            e = min(pts_r.shape[0], s + 32)
            lp = F.log_softmax(lm_head(lm_norm(pts_r[s:e])).float(), dim=-1)
            pol_lps.append(lp[torch.arange(e - s, device=device), r_tgt[s:e]])
        pol_lp = torch.cat(pol_lps, dim=0)
        ratio = torch.exp((pol_lp - ref_tok_lp_all).clamp(-4.0, 4.0))
        surr1 = ratio * tok_adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * tok_adv
        pg_obj = float((torch.min(surr1, surr2) * token_weights).sum().item())
        diff = (ref_tok_lp_all - pol_lp).clamp(-16.0, 16.0)
        ref_kl = float(((torch.expm1(diff) - diff) * token_weights).sum().item())
        del h_fin_r, pts_r, pol_lps, pol_lp

        h_fin_c = _chunked_step_range(model, target_layers[0], n_layers, H_c0, cm_c, pe_c, tp_c, fwd_bs, mask_bool=cal_mask_bool)
        pts_c = gather_positions(h_fin_c, cal_pos)
        cal_kl = 0.0
        for s in range(0, pts_c.shape[0], 32):
            e = min(pts_c.shape[0], s + 32)
            lpc = F.log_softmax(lm_head(lm_norm(pts_c[s:e])).float(), dim=-1)
            pcs = p_cal_store[s:e].to(device=device, dtype=torch.float32)
            cal_kl += float((pcs * (pcs.clamp(min=1e-12).log() - lpc)).sum().item()) / float(m_cal)
        del h_fin_c, pts_c
        # Maximize J = pg_obj - kl_beta * ref_kl - lambda_cal_kl * cal_kl - 0.002 * ||M||_F^2
        frob = sum(float(cur_M[k].square().sum().item()) for k in active_keys) / float(max(len(active_keys), 1))
        total_j = pg_obj - kl_beta * ref_kl - lambda_cal_kl * cal_kl - 0.002 * frob
        return total_j, pg_obj, cal_kl

    gen = torch.Generator(device=device).manual_seed(seed + 777)
    j0, pg0, cal0 = _eval_joint_objective(M_mats)
    es_logs = [{"step": 0, "J": round(j0, 5), "pg": round(pg0, 5), "cal_kl": round(cal0, 5)}]
    backtrack_lrs = (es_lr * 2.0, es_lr, es_lr * 0.375, es_lr * 0.125)
    accepted_steps = 0

    for step in range(1, n_es_steps + 1):
        # Antithetic two-point ES with K=2 directions per step for low variance & speed
        grad_est = {k: torch.zeros_like(M_mats[k]) for k in active_keys}
        for _ in range(2):
            noise = {k: torch.randn(M_mats[k].shape, generator=gen, device=device, dtype=torch.float32) for k in active_keys}
            m_plus = {k: M_mats[k] + es_eps * noise[k] for k in active_keys}
            m_minus = {k: M_mats[k] - es_eps * noise[k] for k in active_keys}
            j_plus, _, _ = _eval_joint_objective(m_plus)
            j_minus, _, _ = _eval_joint_objective(m_minus)
            coeff = (j_plus - j_minus) / (2.0 * es_eps)
            for k in active_keys:
                grad_est[k].add_(noise[k], alpha=coeff * 0.5)
        g_norm = math.sqrt(sum(float(grad_est[k].square().sum().item()) for k in active_keys))
        accepted = False
        lr_used = 0.0
        j_cand, pg_c, cal_c = j0, pg0, cal0
        if g_norm > 1e-8:
            unit_grad = {k: grad_est[k] / g_norm for k in active_keys}
            for lr_try in backtrack_lrs:
                cand_M = {k: (M_mats[k] + lr_try * unit_grad[k]).clamp(-2.5, 2.5) for k in active_keys}
                j_try, pg_try, cal_try = _eval_joint_objective(cand_M)
                j_cand, pg_c, cal_c = j_try, pg_try, cal_try
                if j_try > j0 + 1e-7 and cal_try < 0.03:
                    M_mats = cand_M
                    j0, pg0, cal0 = j_try, pg_try, cal_try
                    accepted = True
                    lr_used = lr_try
                    accepted_steps += 1
                    break
        es_logs.append({
            "step": step,
            "J": round(j0, 5),
            "cand_J": round(j_cand, 5),
            "pg": round(pg_c, 5),
            "cal_kl": round(cal_c, 5),
            "accepted": accepted,
            "lr": round(lr_used, 4),
        })
        if step % 2 == 0 or accepted:
            print(f"    [Subspace-MeZO step {step}/{n_es_steps}] {es_logs[-1]}", flush=True)

    _apply_M(M_mats)
    mgr.freeze_all()
    mgr.set_all_active(True)
    return mgr, {
        "method": "Subspace_MeZO_Joint_GRPO",
        "target_layers": target_layers,
        "loss_terms": 4,
        "n_params": sum(m.numel() for m in M_mats.values()),
        "accepted_steps": accepted_steps,
        "rollout_stats": r_stats,
        "es_logs": es_logs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
