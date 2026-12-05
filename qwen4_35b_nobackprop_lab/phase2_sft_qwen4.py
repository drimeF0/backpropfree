"""Phase 2: Layer-Matched Oracle Distillation + SVD Null-Space Preconditioned O(1) SFT for Qwen4-35B-A3B.

Directly adapts the winning Ornith-9B `v15` (`o1_oracle_distill.py`) stack to 40-layer Qwen4-35B-A3B:
  - NoBackpropGuard enforced ('no_grad' for extraction & ZeroBackprop baseline, 'single_layer_isolated' for O(1) SFT).
  - Rank r <= 16 SVD-Null-Space preconditioned LoRA (`I - V diag(c) V^T`) across `self_attn` + `mlp.shared_expert`
    at the 4 cartography-selected upper-half QSA `indexed_attention` layers `[23, 27, 35, 39]`.
  - Intermediate layers (`[23, 27, 35]`): Layer-Matched Oracle Hidden Distillation (`H_oracle_layers[l]`) + SVD `V_null`
    projecting out `smol-smoltalk` + `5.0x` diverse counterfactual negatives.
  - Readout layer (`L39`): ResSkip CE + Hidden alignment + Calibration KL + Reverse-Weighted Jeffreys KL (`rev_w=0.90`)
    across 3 diverse counterfactual negative pools (`generic_smol`, `generic_fact`, `auto` minimal pairs).
  - <= 4 loss/regularization terms total (`L_task`, `L_cal`, `L_neg`, `L_reg`); zero token-type masks or regex doc parsing.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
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
from qwen4_eval_utils import (
    ORNITH_LAB_DIR,
    SYS_CODE,
    SYS_COT,
    SYS_QA,
    apply_chat_safe,
    batched_greedy_generate,
    compute_conditional_logps,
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
from universal_sandbox import check_smoke_exercise, extract_python_code, run_code_in_sandbox, strip_thinking  # noqa: E402

EXTRACTION_VERSION = "qwen4_oracle_v15"
NEGATIVES_VERSION = "qwen4_neg_v15"
DEFAULT_SFT_LAYERS = [23, 27, 35, 39]

_EXTRACT_QA_SYS = "You are a meticulous factual knowledge extractor. Output strictly grounded atomic Q&A pairs."
_EXTRACT_QA_USER = (
    "Read this short passage carefully. Extract 4 to 6 distinct, specific factual question-and-answer pairs "
    "covering every concrete name, entity, year, number, relationship, constant, class, method signature, "
    "argument order, state rule, and exception in the passage. Each Q: must explicitly name the subject/library. "
    "Each A: must be ultra-short (only the exact name, number, identifier, or 1-6 word value — NO full sentences).\n"
    "Format strictly as:\n"
    "Q: <specific question naming the entity/library>\n"
    "A: <exact short answer>\n\n"
    "Passage:\n{chunk}"
)
_EXTRACT_TASK_SYS = "You are a meticulous instructor writing grounded practice exercises strictly from a reference passage."
_CLEAN_REASONING_TASK = (
    "Write ONE short multi-hop question requiring recall of at least two separate facts "
    "from the document and combining them (e.g., computing an age/year/difference or chaining two entities). "
    "Name the main subject explicitly. "
    "CRITICAL: Do NOT state the intermediate facts, years, ages, or numbers inside the question itself (never write 'Given that...'). "
    "Output ONLY the single question ending with '?'."
)


def _fingerprint(parts: List[object]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p or "").encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:12]


def _words(text: str) -> List[str]:
    return re.findall(r"\w+", text.casefold())


def _contains_phrase(text: str, phrase: str) -> bool:
    tokens, wanted = _words(text), _words(phrase)
    return bool(wanted) and any(tokens[i : i + len(wanted)] == wanted for i in range(len(tokens)))


def _token_overlap_score(a: str, b: str) -> int:
    wa = {w for w in _words(a) if len(w) >= 4}
    wb = {w for w in _words(b) if len(w) >= 4}
    return len(wa & wb)


def _safe_svd_lowrank(mat: torch.Tensor, q: int, niter: int = 2):
    q_eff = max(2, min(int(q), mat.shape[0] - 1, mat.shape[1] - 1))
    try:
        return torch.svd_lowrank(mat, q=q_eff, niter=niter)
    except Exception:
        u, s, v = torch.svd_lowrank(mat.float().cpu(), q=q_eff, niter=niter)
        return u.to(mat.device), s.to(mat.device), v.to(mat.device)


def _split_short_windows(doc_text: str, max_chars: int = 1350) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", doc_text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks or [doc_text[:max_chars]]


def _parse_qa_pairs(raw: str) -> List[Tuple[str, str]]:
    pairs = []
    q_cur = None
    for ln in strip_thinking(raw).splitlines():
        s = ln.strip()
        if s.upper().startswith("Q:"):
            q_cur = s[2:].strip()
        elif s.upper().startswith("A:") and q_cur:
            a = s[2:].strip()
            if len(q_cur) >= 10 and a:
                pairs.append((q_cur, a))
            q_cur = None
    return pairs


def _round_robin_select(buckets: List[List], cap: int) -> List:
    out = []
    idx = 0
    while len(out) < cap:
        progressed = False
        for b in buckets:
            if idx < len(b):
                out.append(b[idx])
                progressed = True
                if len(out) >= cap:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _evenly_stride(items: List, cap: int) -> List:
    if len(items) <= cap:
        return list(items)
    step = float(len(items)) / float(cap)
    return [items[min(len(items) - 1, int(i * step))] for i in range(cap)]


def _clean_derivation(raw: str) -> str:
    txt = strip_thinking(raw).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return "\n".join(lines[:6])


def _build_raw_continuation_pairs(doc_text: str, tokenizer, max_pairs: int = 8) -> List[Dict[str, str]]:
    """Domain-agnostic sliding text continuation pairs evenly distributed across paragraphs."""
    header = next((ln.strip() for ln in doc_text.splitlines() if ln.strip()), "")[:160]
    paras = [p.strip() for p in doc_text.split("\n\n") if len(p.strip()) >= 80]
    per_para: List[List[Dict[str, str]]] = []
    for p in paras:
        toks = tokenizer.encode(p, add_special_tokens=False)
        if len(toks) < 36:
            continue
        p_items: List[Dict[str, str]] = []
        for frac in (0.42, 0.74):
            cut = int(len(toks) * frac)
            pref = tokenizer.decode(toks[:cut], skip_special_tokens=True).strip()
            suff = tokenizer.decode(toks[cut : min(len(toks), cut + 24)], skip_special_tokens=True).strip()
            if len(pref) >= 24 and len(suff) >= 6:
                pref_ctx = f"{header}\n...\n{pref}" if (header and header.lower() not in pref.lower()) else pref
                p_items.append({
                    "sys": "You are a precise technical and factual assistant. Continue the excerpt accurately.",
                    "user": f"Continue the following passage accurately:\n{pref_ctx}",
                    "target": suff,
                    "mode": "raw_cont",
                })
        if p_items:
            per_para.append(p_items)
    out: List[Dict[str, str]] = []
    idx = 0
    while len(out) < max_pairs:
        added = False
        for lst in per_para:
            if idx < len(lst):
                out.append(lst[idx])
                added = True
                if len(out) >= max_pairs:
                    break
        if not added:
            break
        idx += 1
    return out


@torch.no_grad()
def _extract_oracle_code_trajectories(
    model: nn.Module,
    tokenizer,
    doc_text: str,
    chunks: List[str],
    device: str,
    module: str,
    source: str,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Generate tasks & InContext_Oracle solutions verified via AST + 2s mock-module smoke execution (w/ 1 repair pass)."""
    focuses = []
    for c in chunks:
        focuses.append(f"Focus on the primary API usage in this excerpt:\n{c}")
        focuses.append(f"Focus on a different method, parameter order, or return value in this excerpt:\n{c}")
    for f in (
        "a basic create, mount, write, and read round-trip",
        "a complete initialization-to-query workflow with materialization",
        "a documented error condition or invalid input handling",
        "a state transition or mount-update-unmount sequence",
        "filtering, sorting, or aggregating materialized records",
        "a boundary case with missing, empty, or default arguments",
        "combining two or more classes or helper functions",
        "exact positional vs keyword argument ordering of write or scan methods",
        "resource cleanup using try/finally and verifying persisted state",
        "compaction, migration, or summary metric computation",
    ):
        focuses.append(f"Combine operations across sections to exercise {f}.")

    def _gen_with_doc(insts: List[str], budget: int, sys_msg: str = _EXTRACT_TASK_SYS) -> List[str]:
        prompts = [
            apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{inst}"}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for inst in insts
        ]
        return batched_greedy_generate(model, tokenizer, prompts, device, batch_size=4, max_new_tokens=budget, max_input_length=3400)

    raw_qs = _gen_with_doc(
        [
            f"{focus}\nWrite a 2-sentence natural-language programming task for `{module}`. "
            "Explicitly include the function signature `def <snake_case_name>(<args>):` on the first line, "
            f"followed by a concise prose description of what documented `{module}` calls to run and what to return. "
            "CRITICAL: Do NOT write Python function bodies or ```python code fences—output plain-text task instructions only."
            for focus in focuses
        ],
        budget=96,
    )
    questions = []
    for q in raw_qs:
        qc = strip_thinking(q).strip().split("```", 1)[0].strip()
        lines = [ln.strip() for ln in qc.splitlines() if ln.strip() and not ln.strip().startswith(("import ", "from ", "return ", "for ", "try:", "except ", "finally:"))]
        qc = "\n".join(lines[:4]).strip()
        if len(qc) >= 20 and "def " in qc:
            questions.append(qc)

    sol_raws = _gen_with_doc([f"Implement the following function using `{module}`.\n\n{q}" for q in questions], budget=230, sys_msg=SYS_CODE)

    def _clean_impl(raw: str, q_txt: str) -> Tuple[str, str, str]:
        code = extract_python_code(raw)
        try:
            nodes = ast.parse(code).body
        except SyntaxError:
            return code, "", ""
        fns = [n for n in nodes if isinstance(n, ast.FunctionDef)]
        if not fns:
            return code, "", ""
        helper = next((f for f in fns if f.name in q_txt), fns[-1])
        cleaned = ast.unparse(ast.Module(body=[n for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[]))
        return cleaned, helper.name, f"def {helper.name}({ast.unparse(helper.args)})"

    impls = [_clean_impl(raw, q) for raw, q in zip(sol_raws, questions)]
    smk_raws = _gen_with_doc(
        [
            f"TASK: {q}\nFunction: `{sig}`\nWrite 1 to 4 lines of Python that call `{fn}(...)` with valid concrete arguments "
            f"from the documentation to smoke-test it against `{module}`. If testing error handling, wrap in `try: ... except Exception: pass`. "
            "Output ONLY a ```python block with NO `def`."
            for q, (_, fn, sig) in zip(questions, impls)
        ],
        budget=96,
    )

    pending = [(q, code, fn, sig, extract_python_code(smk)) for q, (code, fn, sig), smk in zip(questions, impls, smk_raws)]
    items, seen = [], set()
    stats = {"code_candidates": len(questions), "code_first_pass": 0, "code_repaired": 0, "code_failed": 0}

    for attempt in range(2):
        repairs = []
        for q, code, fn_name, sig, smoke in pending:
            name, err = check_smoke_exercise(code, smoke, module, preferred_fn=fn_name or None)
            if name:
                res = run_code_in_sandbox(code, smoke, expected_fn=name, mock_module_name=module, mock_module_source=source, generated_exercise=True)
                if res.passed:
                    if q not in seen and code not in seen:
                        items.append({"sys": SYS_CODE, "user": q, "target": f"```python\n{code}\n```", "mode": "task", "context": doc_text})
                        seen.update((q, code))
                        stats["code_first_pass" if attempt == 0 else "code_repaired"] += 1
                    continue
                err = f"{res.error_type}: {res.message}"
            stats["code_failed"] += 1
            repairs.append((q, code, fn_name, sig, smoke, err))
        print(f"  [Oracle Smoke REPL round {attempt}] kept={len(items)} repairs={len(repairs)} stats={stats}", flush=True)
        if attempt == 1 or not repairs:
            break
        fixed_sols = _gen_with_doc(
            [
                f"TASK: {q}\nPrevious code:\n```python\n{code}\n```\nSmoke call:\n```python\n{smk}\n```\nError: {err}\n"
                f"Fix ONLY the function implementation using `{module}` per the reference doc."
                for q, code, _, _, smk, err in repairs
            ],
            budget=230,
            sys_msg=SYS_CODE,
        )
        fixed_impls = [_clean_impl(raw, r[0]) for raw, r in zip(fixed_sols, repairs)]
        fixed_smk = _gen_with_doc(
            [
                f"TASK: {r[0]}\nFunction: `{sig}`\nPrevious smoke error: {r[5]}\n"
                f"Write a minimal valid 1-4 line Python smoke call invoking `{fn}(...)` in a ```python block."
                for r, (_, fn, sig) in zip(repairs, fixed_impls)
            ],
            budget=96,
        )
        pending = [(r[0], code, fn, sig, extract_python_code(smk)) for r, (code, fn, sig), smk in zip(repairs, fixed_impls, fixed_smk)]
    return items, stats


@torch.no_grad()
def extract_qwen4_training_items(
    model: nn.Module,
    tokenizer,
    doc_text: str,
    device: str = "cuda:0",
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, int]]:
    """Extract grounded Oracle training items (QA + paraphrases + reasoning/code tasks + raw_cont)."""
    doc_hash = _fingerprint(["qwen4", doc_text, mock_module_name, mock_module_source])
    cache_path = LAB_DIR / "oracle_extraction_cache_qwen4.json"
    cache_key = f"{doc_hash}|{EXTRACTION_VERSION}"
    cache_obj = {}
    if use_cache and cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache_key in cache_obj:
                ent = cache_obj[cache_key]
                return list(ent["items"]), list(ent.get("neg_prompts", [])), dict(ent["stats"])
            # Reuse compatible v1 QA/para/task extraction (e.g. bio_logic) + append raw_cont cleanly
            v1_key = f"{doc_hash}|qwen4_oracle_v1"
            if v1_key in cache_obj and mock_module_source is None:
                ent = cache_obj[v1_key]
                items = list(ent["items"])
                if not any(it.get("mode") == "raw_cont" for it in items):
                    raw_pairs = _build_raw_continuation_pairs(doc_text, tokenizer, max_pairs=8)
                    items.extend(raw_pairs)
                else:
                    raw_pairs = [it for it in items if it.get("mode") == "raw_cont"]
                stats = {**dict(ent["stats"]), "n_raw_cont": len(raw_pairs), "total_train_items": len(items)}
                cache_obj[cache_key] = {"items": items, "neg_prompts": list(ent.get("neg_prompts", [])), "stats": stats}
                cache_path.write_text(json.dumps(cache_obj, indent=2), encoding="utf-8")
                return items, list(ent.get("neg_prompts", [])), stats
        except Exception:
            pass

    t0 = time.time()
    qa_chunks = _split_short_windows(doc_text, max_chars=1350)
    task_chunks = _split_short_windows(doc_text, max_chars=1650)

    qa_prompts = [
        apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": _EXTRACT_QA_SYS}, {"role": "user", "content": _EXTRACT_QA_USER.format(chunk=c)}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for c in qa_chunks
    ]
    print(f"  [Extract] extracting QA across {len(qa_chunks)} chunks...", flush=True)
    qa_raws = batched_greedy_generate(model, tokenizer, qa_prompts, device, batch_size=4, max_new_tokens=200)
    print(f"  [Extract] raw QA done in {time.time()-t0:.1f}s", flush=True)

    seen_q = set()
    qa_buckets: List[List[Tuple[int, str, str, str]]] = []
    for ci, (c, raw) in enumerate(zip(qa_chunks, qa_raws)):
        bl = []
        for q, a in _parse_qa_pairs(raw):
            if q.lower() not in seen_q:
                seen_q.add(q.lower())
                bl.append((ci, c, q, a))
        qa_buckets.append(bl)
    cand_qas = _round_robin_select(qa_buckets, cap=72)

    refined: List[Tuple[int, str, str, str]] = []
    if cand_qas:
        ref_prompts = [
            apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": SYS_QA}, {"role": "user", "content": f"Reference Document:\n{c}\n\nAnswer concisely (1 to 6 words only).\nQuestion: {q}"}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, c, q, _ in cand_qas
        ]
        ref_ans = batched_greedy_generate(model, tokenizer, ref_prompts, device, batch_size=6, max_new_tokens=18)
        print(f"  [Extract] refined {len(cand_qas)} QAs in {time.time()-t0:.1f}s", flush=True)
        for (ci, c, q, a_o), a_r in zip(cand_qas, ref_ans):
            ans = (a_r.splitlines()[0].strip().rstrip(".") if a_r else "") or (a_o.splitlines()[0].strip().rstrip("."))
            if ans and len(ans) <= 72 and len(ans.split()) <= 7 and "answer:" not in ans.lower():
                if len(ans) < 6 or ans.lower() not in q.lower():
                    refined.append((ci, c, q, ans))

    verified_by_chunk: Dict[int, List[Tuple[int, str, str, str]]] = {}
    if refined:
        ctx_p = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": f"Reference Document:\n{c}\n\n{q}"}], add_generation_prompt=True, enable_thinking=False)
            for _, c, q, _ in refined
        ]
        noc_p = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
            for _, _, q, _ in refined
        ]
        ans_l = [a for _, _, _, a in refined]
        lp_ctx = compute_conditional_logps(model, tokenizer, ctx_p, ans_l, device, batch_size=3, max_length=640)
        lp_noc = compute_conditional_logps(model, tokenizer, noc_p, ans_l, device, batch_size=3, max_length=256)
        seen_ans: Dict[str, int] = {}
        qa_cap = 36 if mock_module_source is not None else 48
        for (ci, c, q, ans), lc, ln in zip(refined, lp_ctx, lp_noc):
            nt = max(len(tokenizer.encode(ans, add_special_tokens=False)), 1)
            if (lc - ln) / float(nt) >= 0.25 and (lc / float(nt)) >= -1.5:
                ak = ans.lower()
                if seen_ans.get(ak, 0) < 2:
                    seen_ans[ak] = seen_ans.get(ak, 0) + 1
                    verified_by_chunk.setdefault(ci, []).append((ci, c, q, ans))
        verified_qas = _round_robin_select([verified_by_chunk[k] for k in sorted(verified_by_chunk)], cap=qa_cap)
    else:
        verified_qas = []

    items: List[Dict[str, str]] = [
        {"sys": SYS_QA, "user": q, "target": ans, "mode": "qa", "context": c}
        for _, c, q, ans in verified_qas
    ]

    if verified_qas:
        p_src = _evenly_stride(verified_qas, cap=(14 if mock_module_source is not None else 24))
        p_prompts = [
            apply_chat_safe(
                tokenizer,
                [
                    {"role": "system", "content": "You paraphrase questions while preserving every specific name, entity, or symbol."},
                    {"role": "user", "content": f"Rewrite keeping expected answer '{ans}':\n{q}"},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, _, q, ans in p_src
        ]
        p_gens = batched_greedy_generate(model, tokenizer, p_prompts, device, batch_size=6, max_new_tokens=36)
        print(f"  [Extract] paraphrases ({len(p_src)}) done in {time.time()-t0:.1f}s", flush=True)
        for (_, c, q_orig, ans), qp in zip(p_src, p_gens):
            qp_c = strip_thinking(qp).splitlines()[0].strip()
            if 12 <= len(qp_c) <= 180 and qp_c.lower() != q_orig.lower() and qp_c.lower() not in seen_q:
                seen_q.add(qp_c.lower())
                items.append({"sys": SYS_QA, "user": qp_c, "target": ans, "mode": "para", "context": c})

    stats: Dict[str, int] = {"qa": len(verified_qas), "para": sum(1 for x in items if x["mode"] == "para"), "task": 0}
    if mock_module_source is not None and mock_module_name:
        code_items, c_stats = _extract_oracle_code_trajectories(model, tokenizer, doc_text, task_chunks, device, mock_module_name, mock_module_source)
        items.extend(code_items)
        stats.update(c_stats)
        stats["task"] = len(code_items)
    else:
        t_prompts = [
            apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": "You are a meticulous instructor."}, {"role": "user", "content": f"Reference Document:\n{c}\n\n{_CLEAN_REASONING_TASK}"}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for c in task_chunks
        ]
        t_qs = batched_greedy_generate(model, tokenizer, t_prompts, device, batch_size=3, max_new_tokens=64, max_input_length=3000)
        clean_t_qs = [strip_thinking(q).split("?", 1)[0].strip() + "?" for q in t_qs if "?" in q]
        if clean_t_qs:
            sol_p = [
                apply_chat_safe(
                    tokenizer,
                    [{"role": "system", "content": SYS_COT}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{q}"}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for q in clean_t_qs
            ]
            sols = batched_greedy_generate(model, tokenizer, sol_p, device, batch_size=3, max_new_tokens=140, max_input_length=3200)
            for q, s in zip(clean_t_qs, sols):
                sc = _clean_derivation(s)
                if "final answer:" in sc.lower():
                    items.append({"sys": SYS_COT, "user": q, "target": sc, "mode": "task", "context": doc_text})
                    stats["task"] += 1

    max_raw = 4 if stats["task"] >= 6 else 8
    raw_pairs = _build_raw_continuation_pairs(doc_text, tokenizer, max_pairs=max_raw)
    items.extend(raw_pairs)
    stats["n_raw_cont"] = len(raw_pairs)
    stats["total_train_items"] = len(items)

    cache_obj[cache_key] = {"items": items, "neg_prompts": [], "stats": stats}
    cache_path.write_text(json.dumps(cache_obj, indent=2), encoding="utf-8")
    print(f"  [Extract] stats={stats} elapsed={time.time()-t0:.1f}s", flush=True)
    return items, [], stats


# ---------------------------------------------------------------------------
# 3-Pool Counterfactual Negative Suite (Iter 30-35 Best Practice)
# ---------------------------------------------------------------------------

def _extract_generic_smol_prompts(cal_texts: List[str], tokenizer, max_n: int = 12) -> List[str]:
    prompts: List[str] = []
    for txt in cal_texts:
        m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", txt, flags=re.DOTALL)
        if m:
            u = m.group(1).strip()
            if 12 <= len(u) <= 320:
                prompts.append(
                    apply_chat_safe(
                        tokenizer,
                        [{"role": "system", "content": SYS_QA}, {"role": "user", "content": u}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
        if len(prompts) >= max_n:
            break
    return prompts


@torch.no_grad()
def _self_generated_generic_qa_negatives(model: nn.Module, tokenizer, device: str, max_n: int = 16) -> List[Tuple[str, str]]:
    cats = (
        "world geography, countries, and capital cities",
        "basic everyday math counts, geometry, and elementary science facts",
        "famous classic literature, art, and historical inventors",
        "standard Python built-in types, functions, and everyday programming concepts",
    )
    gen_prompts = [
        apply_chat_safe(
            tokenizer,
            [
                {"role": "system", "content": "You write crisp, unambiguous general-knowledge trivia questions."},
                {"role": "user", "content": f"Write 5 diverse, short factual trivia questions about {c}. Each must end with '?'. Output ONLY the 5 questions, one per line."},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for c in cats
    ]
    raw_qs = batched_greedy_generate(model, tokenizer, gen_prompts, device, batch_size=4, max_new_tokens=140)
    questions, seen = [], set()
    for raw in raw_qs:
        for ln in strip_thinking(raw).splitlines():
            q = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", ln).strip()
            if "?" in q:
                q = q.split("?", 1)[0].strip() + "?"
            if 14 <= len(q) <= 140 and q.endswith("?") and q.casefold() not in seen:
                seen.add(q.casefold())
                questions.append(q)
    if not questions:
        return []
    qa_prompts = [
        apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
        for q in questions[:max_n]
    ]
    answers = batched_greedy_generate(model, tokenizer, qa_prompts, device, batch_size=8, max_new_tokens=10)
    out = []
    for p, a in zip(qa_prompts, answers):
        ac = strip_thinking(a).strip()
        if ac and len(ac) <= 64 and not is_refusal_output(ac):
            out.append((p, ac))
    return out


@torch.no_grad()
def _auto_negative_prompts(model: nn.Module, tokenizer, items: List[Dict[str, str]], device: str, max_n: int = 96) -> List[Tuple[str, str]]:
    qa_items = [x for x in items if x.get("mode") in ("qa", "para")]
    short_qas = [x for x in qa_items if len(x["user"]) <= 135]
    sources = _evenly_stride(short_qas if len(short_qas) >= 16 else qa_items, 40)

    _GENERIC_CAP = {
        "What", "Which", "Where", "When", "Whose", "Whom", "Who", "How", "Does", "Did",
        "Between", "During", "After", "Before", "Under", "Following", "From", "Could",
        "Would", "Should", "Severe", "Custom", "Late", "Early", "Environmental", "Regional",
        "None", "True", "False", "Python", "Standard", "Optional", "Default", "Module",
        "Class", "Function", "Professor", "Doctor", "Prof", "Lord", "Lady", "City", "Year", "The",
        "In", "At", "To", "On", "By", "For", "With", "And", "Are", "Is", "Was", "Were",
    }
    _STYLE_CUES = (
        "Scandinavian", "Japanese", "Brazilian", "Scottish", "Polish",
        "Moroccan", "Canadian", "Greek", "Korean", "Dutch",
        "Nigerian", "Czech", "Italian", "Australian", "Indian",
        "Spanish", "Irish", "Turkish", "Swiss", "Argentinian",
    )
    forbidden = set()
    for it in qa_items:
        for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_]{3,}|[12]\d{3}|[a-z]+_[a-z0-9_]+)\b", str(it.get("target", ""))):
            if tok not in _GENERIC_CAP:
                forbidden.add(tok.casefold())

    def _ents(text: str) -> List[str]:
        return [tok.casefold() for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{3,}|[a-z]+_[a-z0-9_]+)\b", text) if tok not in _GENERIC_CAP]

    def _leaks(text: str, src_u: str, src_t: str) -> bool:
        if _contains_phrase(text, src_t):
            return True
        tw = set(_words(text))
        if tw & forbidden:
            return True
        tail = src_u.split(None, 1)[1] if " " in src_u else ""
        for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{3,}|[12]\d{3}|[a-z]+_[a-z0-9_]+)\b", tail):
            if tok not in _GENERIC_CAP and tok.casefold() in tw:
                return True
        return False

    def _sample_rewrites(prompts_l: List[str], seed_off: int) -> List[str]:
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        eos_ids = get_eos_token_ids(tokenizer)
        outs: List[str] = []
        try:
            devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(20260 + seed_off)
                if devs:
                    torch.cuda.manual_seed_all(20260 + seed_off)
                for i in range(0, len(prompts_l), 6):
                    enc = tokenizer(prompts_l[i : i + 6], return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
                    in_len = enc.input_ids.shape[1]
                    gen = model.generate(
                        input_ids=enc.input_ids,
                        attention_mask=enc.attention_mask,
                        max_new_tokens=56,
                        do_sample=True,
                        temperature=0.85,
                        top_p=0.92,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                        use_cache=True,
                    )
                    for row in gen:
                        outs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
                    del enc, gen
        finally:
            tokenizer.padding_side = prev_side
        return outs

    accepted, seen = [], set()
    covered = [0] * len(sources)
    used_ents = {"elara", "thorne", "vance", "aria", "lyra", "vogel"}
    rounds = [
        ("a specific well-known REAL-WORLD person, city, organization, work, or Python standard library matching the entity category", 10, False),
        ("a realistic ordinary-sounding person (first and last name), town, company, game, or Python module (do NOT write 'fictional' inside the question)", 36, True),
        ("a completely new realistic ordinary-sounding person, town, organization, work, or Python module from a different region", 36, True),
        ("another distinct realistic ordinary-sounding person, place, organization, work, or Python module never named before", max_n, True),
    ]
    _EXTRA_REF = ("does not have", "doesn't have", "not have a", "i don't know", "do not know", "insufficient", "please specify", "not specified", "cannot determine")

    for rno, (direction, r_cap, is_fic) in enumerate(rounds):
        if not sources or len(accepted) >= max_n:
            break
        order = sorted(range(len(sources)), key=lambda i: (covered[i], (i + rno * 11) % len(sources)))
        ord_src = [(i, sources[i]) for i in order]
        prompts = []
        for idx, (_, x) in enumerate(ord_src):
            cue = _STYLE_CUES[(idx + rno * 7) % len(_STYLE_CUES)]
            hint = f"Use a {cue}-inspired ordinary name/entity. " if is_fic else ""
            prompts.append(
                apply_chat_safe(
                    tokenizer,
                    [
                        {"role": "system", "content": _EXTRACT_TASK_SYS},
                        {
                            "role": "user",
                            "content": (
                                "Create a minimal-pair negative control question in English by replacing ONLY the specific subject, entity, year, or module name(s) with "
                                f"{direction}. {hint}Keep exact wording and grammatical structure identical. Never use bracket placeholders like [Person]. "
                                f"Output ONLY ONE English line starting with 'Q: ' and ending with '?'.\nOriginal question: {x['user']}"
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        raws = _sample_rewrites(prompts, rno) if is_fic else batched_greedy_generate(model, tokenizer, prompts, device, batch_size=6, max_new_tokens=56)
        cands = []
        for (s_idx, src), raw in zip(ord_src, raws):
            cleaned = strip_thinking(raw).replace("**", "").strip()
            q = ""
            for ln in cleaned.splitlines():
                ls = ln.strip()
                if ls.upper().startswith("Q:"):
                    q = ls[2:].strip().strip('`"')
                    break
            if not q and "?" in cleaned:
                q = cleaned.splitlines()[0].strip().strip('`"')
            if "?" in q:
                q = q.split("?", 1)[0].strip() + "?"
            ql = q.casefold()
            if not (15 <= len(q) <= 180 and q.endswith("?") and ql not in seen):
                continue
            if any(ch in q for ch in "[]<>¿") or "fictional" in ql or ql == src["user"].casefold() or not q.isascii():
                continue
            if _leaks(q, src["user"], src["target"]):
                continue
            sw, qw = _words(src["user"]), _words(q)
            if len(set(qw) - set(sw)) < 1 or len(qw) > max(len(sw) + 4, int(len(sw) * 1.45)):
                continue
            ents = set(_ents(q))
            if is_fic and (ents & used_ents):
                continue
            seen.add(ql)
            if is_fic:
                used_ents.update(ents)
            p_str = apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
            cands.append((s_idx, p_str, q, src["target"]))
        if not cands:
            continue
        anss = batched_greedy_generate(model, tokenizer, [x[1] for x in cands], device, batch_size=8, max_new_tokens=10)
        kept_r = 0
        cap_r = min(r_cap, max_n - len(accepted))
        for (s_idx, p_str, q_str, tgt), ans in zip(cands, anss):
            ac = strip_thinking(ans).strip()
            al = ac.lower()
            if not ac or len(ac) > 80 or ac.casefold() in q_str.casefold() or _contains_phrase(ac, tgt) or (set(_words(ac)) & forbidden):
                continue
            is_ref = is_refusal_output(ac) or any(p in al for p in _EXTRA_REF)
            accepted.append((p_str, "" if is_ref else ac))
            covered[s_idx] += 1
            kept_r += 1
            if kept_r >= cap_r:
                break
    return accepted[:max_n]


@torch.no_grad()
def _build_weighted_negative_bundle(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, str]],
    cal_texts: List[str],
    doc_text: str,
    device: str,
    max_auto: int = 96,
) -> Tuple[List[Tuple[str, str]], List[float], Dict[str, int]]:
    n_path = LAB_DIR / "oracle_negatives_cache_qwen4.json"
    n_key = f"{_fingerprint([doc_text, len(cal_texts), max_auto])}|{NEGATIVES_VERSION}"
    c_obj = {}
    if n_path.exists():
        try:
            c_obj = json.loads(n_path.read_text(encoding="utf-8"))
            if n_key in c_obj:
                ent = c_obj[n_key]
                return [tuple(x) for x in ent["negatives"]], list(ent["query_weights"]), dict(ent["stats"])
        except Exception:
            c_obj = {}

    t0 = time.time()
    g_smol = _extract_generic_smol_prompts(cal_texts[40:], tokenizer, max_n=12)
    g_smol_ans = batched_greedy_generate(model, tokenizer, g_smol, device, batch_size=6, max_new_tokens=10)
    g_fact = _self_generated_generic_qa_negatives(model, tokenizer, device, max_n=16)
    auto = _auto_negative_prompts(model, tokenizer, items, device, max_n=max_auto)
    negatives = list(zip(g_smol, g_smol_ans)) + g_fact + auto
    pools = [(len(g_smol), 0.10), (len(g_fact), 0.20), (len(auto), 0.70)]
    act = [(c, pw) for c, pw in pools if c > 0]
    pw_sum = sum(pw for _, pw in act) or 1.0
    q_weights = [(pw / pw_sum) / c for c, pw in act for _ in range(c)]
    stats = {"n_generic_smol": len(g_smol), "n_generic_fact": len(g_fact), "n_auto_negatives": len(auto), "neg_sec": round(time.time() - t0, 1)}
    print(f"  [Oracle Negatives v15] {stats}", flush=True)
    c_obj[n_key] = {"negatives": negatives, "query_weights": q_weights, "stats": stats}
    n_path.write_text(json.dumps(c_obj), encoding="utf-8")
    return negatives, q_weights, stats


# ---------------------------------------------------------------------------
# Tokenization & Forward Stream Helpers
# ---------------------------------------------------------------------------

def _tokenize_sft_items(tokenizer, items: List[Dict[str, str]], device: str, max_len: int = 384):
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(get_eos_token_ids(tokenizer)[0])
    seqs, pos_l, tgt_l, counts = [], [], [], []
    for it in items:
        p_str = apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        r_ids = tokenizer.encode(it["target"], add_special_tokens=False)
        if it.get("mode") != "raw_cont":
            r_ids = r_ids + [eos_id]
        if len(p_ids) + len(r_ids) > max_len:
            r_ids = r_ids[: max_len - 32]
            p_ids = p_ids[-(max_len - len(r_ids)) :]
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


def _tokenize_paired_oracle_student(
    tokenizer,
    items: List[Dict[str, str]],
    doc_text: str,
    device: str,
    max_stu_len: int = 448,
    max_ora_len: int = 2048,
    max_tgt_len: int = 256,
):
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(get_eos_token_ids(tokenizer)[0])
    stu_seqs, stu_pos, ora_seqs, ora_pos, tgt_ids = [], [], [], [], []
    hid_w_l, ce_w_l = [], []
    for it in items:
        s_p = apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
        o_p = apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{it['user']}"}], add_generation_prompt=True, enable_thinking=False)
        sp_ids = tokenizer.encode(s_p, add_special_tokens=False)
        op_ids = tokenizer.encode(o_p, add_special_tokens=False)
        t_ids = tokenizer.encode(it["target"], add_special_tokens=False)
        mode = it.get("mode", "qa")
        if mode != "raw_cont":
            t_ids = t_ids + [eos_id]
        t_ids = t_ids[:max_tgt_len]
        if not sp_ids or not op_ids or not t_ids:
            continue
        if len(sp_ids) + len(t_ids) > max_stu_len:
            sp_ids = sp_ids[-max(16, max_stu_len - len(t_ids)) :]
        if len(op_ids) + len(t_ids) > max_ora_len:
            op_ids = op_ids[-max(64, max_ora_len - len(t_ids)) :]
        stu_seqs.append(sp_ids + t_ids)
        stu_pos.append(list(range(len(sp_ids) - 1, len(sp_ids) - 1 + len(t_ids))))
        ora_seqs.append(op_ids + t_ids)
        ora_pos.append(list(range(len(op_ids) - 1, len(op_ids) - 1 + len(t_ids))))
        tgt_ids.extend(t_ids)
        wh = 0.15 if mode == "raw_cont" else 1.0
        wc = 0.50 if mode == "raw_cont" else 1.0
        hid_w_l.extend([wh] * len(t_ids))
        ce_w_l.extend([wc] * len(t_ids))

    ml = max(len(s) for s in stu_seqs)
    s_ids_t = torch.full((len(stu_seqs), ml), pad_id, dtype=torch.long, device=device)
    s_msk_t = torch.zeros((len(stu_seqs), ml), dtype=torch.long, device=device)
    for i, s in enumerate(stu_seqs):
        s_ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        s_msk_t[i, : len(s)] = 1
    hid_w_t = torch.tensor(hid_w_l, dtype=torch.float32)
    hid_w_t = hid_w_t / hid_w_t.sum().clamp_min(1e-8)
    ce_w_t = torch.tensor(ce_w_l, dtype=torch.float32)
    ce_w_t = ce_w_t / ce_w_t.sum().clamp_min(1e-8)
    return s_ids_t, s_msk_t, stu_pos, torch.tensor(tgt_ids, dtype=torch.long), hid_w_t, ce_w_t, ora_seqs, ora_pos


def _gather_positions(hidden: torch.Tensor, pos_list: List[List[int]]) -> torch.Tensor:
    pts = [hidden[i, pos] for i, pos in enumerate(pos_list) if pos]
    return torch.cat(pts, dim=0) if pts else hidden[:, :0, :].reshape(0, hidden.shape[-1])


def _chunked_step_range(model, start_l: int, end_l: int, h_in: torch.Tensor, cm, pe, ple, mask_bool: torch.Tensor, bs: int = 4) -> torch.Tensor:
    n = h_in.shape[0]
    m3 = mask_bool.unsqueeze(-1)
    outs = []
    for s in range(0, n, bs):
        e = min(n, s + bs)
        hc = h_in[s:e]
        cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, n)
        m3_s = m3[s:e]
        for j in range(start_l, end_l):
            hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
            m3_d = m3_s.to(hc.device) if m3_s.device != hc.device else m3_s
            hc = torch.where(m3_d, hc, hc.new_zeros(()))
        outs.append(hc.cpu())
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# Baseline: Pure 0-Backprop Oracle-Delta Null-Space Ridge LoRA (torch.no_grad)
# ---------------------------------------------------------------------------

@torch.no_grad()
def synthesize_zero_bp_ridge_sft(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, str]],
    neg_prompts: List[Dict[str, str]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    lam_cal: float = 12.0,
    lam_neg: float = 18.0,
    lam_reg: float = 1.0,
) -> Tuple[LoRAManager, Dict[str, object]]:
    """Pure 0-backprop closed-form Null-Space Ridge LoRA matching In-Context Oracle hidden shifts."""
    t0 = time.perf_counter()
    target_layers = sorted(set(int(l) for l in target_layers))
    mgr = LoRAManager(model, target_modules=("o_proj", "down_proj"))
    mgr.install(target_layers=target_layers)
    mgr.clear_all()

    qa_items = [it for it in items if it["mode"] in ("qa", "para") and "context" in it][:28]
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        neg_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
            for it in neg_prompts[:24]
        ] if neg_prompts else []
        neg_enc = tokenizer(neg_strs, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device) if neg_strs else None
        noc_strs = [apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False) for it in qa_items]
        ctx_strs = [apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": f"Reference Document:\n{it['context']}\n\n{it['user']}"}], add_generation_prompt=True, enable_thinking=False) for it in qa_items]
        noc_enc = tokenizer(noc_strs, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        ctx_enc = tokenizer(ctx_strs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    finally:
        tokenizer.padding_side = prev_side

    def _collect_acts(enc, last_tok_only: bool = False, bs: int = 4):
        n_layers = len(get_layers(model))
        cap_in: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        cap_out: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        n_items = enc.input_ids.shape[0]
        for s in range(0, n_items, bs):
            e = min(n_items, s + bs)
            ids_b, msk_b = enc.input_ids[s:e], enc.attention_mask[s:e]
            h, cm, pe, ple = prepare_layer_inputs(model, ids_b, msk_b)
            last_idx = msk_b.sum(dim=1) - 1
            ar = torch.arange(ids_b.shape[0])
            hooks = []
            for l_idx in target_layers:
                for mod_name in ("o_proj", "down_proj"):
                    if (l_idx, mod_name) not in mgr.wrapped:
                        continue
                    mod = mgr.wrapped[(l_idx, mod_name)]
                    def _mk_hk(key, m_b=msk_b, ar_b=ar, li_b=last_idx):
                        def hk(m, inp, out):
                            cap_in.setdefault(key, []).append(slice_hook_activations(inp[0].detach(), m_b, ar_b, li_b, last_tok_only))
                            cap_out.setdefault(key, []).append(slice_hook_activations(out.detach(), m_b, ar_b, li_b, last_tok_only))
                        return hk
                    hooks.append(mod.register_forward_hook(_mk_hk((l_idx, mod_name))))
            try:
                for l_idx in range(n_layers):
                    h = step_layer(model, l_idx, h, cm, pe, ple)
            finally:
                for hr in hooks:
                    hr.remove()
            del h, cm, pe, ple
        return {k: torch.cat(v, dim=0) for k, v in cap_in.items()}, {k: torch.cat(v, dim=0) for k, v in cap_out.items()}

    cal_in, _ = _collect_acts(cal_enc, last_tok_only=False)
    neg_in, _ = _collect_acts(neg_enc, last_tok_only=True) if neg_enc is not None else ({}, {})
    noc_in, noc_out = _collect_acts(noc_enc, last_tok_only=True)
    _, ctx_out = _collect_acts(ctx_enc, last_tok_only=True)

    fitted = 0
    for (l_idx, mod_name), w in mgr.wrapped.items():
        if l_idx not in target_layers or (l_idx, mod_name) not in noc_in:
            continue
        dev = get_layer_device(model, l_idx)
        X_f = noc_in[(l_idx, mod_name)].to(dev)
        dY = (ctx_out[(l_idx, mod_name)] - noc_out[(l_idx, mod_name)]).to(dev)
        X_c = cal_in[(l_idx, mod_name)].to(dev)
        in_d = X_f.shape[1]
        G = (X_f.T @ X_f) / max(X_f.shape[0], 1) + lam_cal * ((X_c.T @ X_c) / max(X_c.shape[0], 1))
        if (l_idx, mod_name) in neg_in:
            X_n = neg_in[(l_idx, mod_name)].to(dev)
            G = G + lam_neg * ((X_n.T @ X_n) / max(X_n.shape[0], 1))
        G = G + lam_reg * torch.eye(in_d, device=dev, dtype=torch.float32)
        rhs = (dY.T @ X_f) / max(X_f.shape[0], 1)
        W_delta = torch.linalg.solve(G, rhs.T).T
        U, S, Vh = torch.linalg.svd(W_delta, full_matrices=False)
        r_use = min(rank, S.shape[0])
        sq = torch.sqrt(S[:r_use].clamp(min=0.0))
        w.set_adapter(sq.unsqueeze(1) * Vh[:r_use, :], U[:, :r_use] * sq.unsqueeze(0), alpha=1.0)
        fitted += 1
        del X_f, dY, X_c, G, rhs, W_delta, U, S, Vh

    return mgr, {"method": "ZeroBackprop_NullRidge_SFT", "fitted_adapters": fitted, "wall_time_sec": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Winning Method: Layer-Matched Oracle Distillation + SVD Null-Space O(1) SFT (v15)
# ---------------------------------------------------------------------------

def synthesize_oracle_distill_qwen4_sft(
    model: nn.Module,
    tokenizer,
    doc_text: str,
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    r: int = 16,
    lora_alpha: float = 20.0,
    alpha_null: float = 8.0,
    n_null_rank: int = 240,
    steps_inter: int = 20,
    steps_last: int = 28,
    lambda_cal_hid: float = 10.0,
    lambda_neg_hid: float = 110.0,
    lambda_cal_kl: float = 10.0,
    lambda_neg_kl: float = 90.0,
    lambda_reg: float = 0.15,
    neg_rev_w: float = 0.90,
    vnull_neg_last: bool = False,
    neg_svd_weight: float = 5.0,
    hid_scale_div: float = 160.0,
    lr_b_ce_base: float = 2.2e-3,
    last_ce_w: float = 1.5,
    last_hid_w: float = 0.05,
    last_neg_hid_w: float = 60.0,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[LoRAManager, Dict[str, object]]:
    """Faithful Qwen4-35B port of Ornith-9B `v15`: Layer-Matched Oracle Hidden Distillation + SVD V_null + Readout RevKL."""
    t0 = time.perf_counter()
    layers = get_layers(model)
    n_layers = len(layers)
    target_layers = sorted(set(int(l) for l in target_layers))
    lm_head = get_lm_head(model)
    hc_mixer = get_text_model(model).hyper_connection_mixer
    head_dev = torch.device(getattr(model, "_qwen4_head_device", device))
    d_model = int(model.config.get_text_config().hidden_size)

    mgr = LoRAManager(model, target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"))
    mgr.install(target_layers=target_layers)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    with torch.no_grad():
        mgr.freeze_all()
        mgr.set_all_active(False)

        items, _, ext_stats = extract_qwen4_training_items(
            model, tokenizer, doc_text, device=device, mock_module_name=mock_module_name, mock_module_source=mock_module_source
        )
        s_ids, s_msk, stu_pos, tgt_tok_ids, stu_hid_w, stu_ce_w, ora_seqs, ora_pos = _tokenize_paired_oracle_student(
            tokenizer, items, doc_text, device
        )

        # 1. Capture Oracle hidden targets at every target layer in a single no_grad pass
        ora_targets_cpu: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
        for s in range(0, len(ora_seqs), 1):
            sq = ora_seqs[s]
            o_ids = torch.tensor([sq], dtype=torch.long, device=device)
            o_msk = torch.ones_like(o_ids)
            hc, cm_o, pe_o, ple_o = prepare_layer_inputs(model, o_ids, o_msk)
            for l_i in range(target_layers[-1] + 1):
                hc = step_layer(model, l_i, hc, cm_o, pe_o, ple_o)
                if l_i in ora_targets_cpu:
                    ora_targets_cpu[l_i].append(_gather_positions(hc, [ora_pos[s]]).half().cpu())
            del o_ids, o_msk, hc, cm_o, pe_o, ple_o
        H_oracle_layers: Dict[int, torch.Tensor] = {l: torch.cat(chunks, dim=0) for l, chunks in ora_targets_cpu.items()}
        del ora_targets_cpu, ora_seqs, ora_pos
        cleanup_cuda()

        # 2. Calibration + 3-pool weighted contrastive negatives
        cal_sel = cal_texts[:32]
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        cal_enc = tokenizer(cal_sel, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
        cal_pos = [[max(0, min(L - 1, int(k * L / 4))) for k in range(1, 4)] for L in cal_lens]
        tokenizer.padding_side = prev_side

        negatives, q_weights, neg_stats = _build_weighted_negative_bundle(model, tokenizer, items, cal_texts, doc_text, device, max_auto=96)
        ext_stats = {**ext_stats, **neg_stats}

        neg_seqs, neg_pos = [], []
        for p_str, gen_str in negatives:
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            if gen_str:
                g_ids = (tokenizer.encode(gen_str, add_special_tokens=False) or [int(get_eos_token_ids(tokenizer)[0])])[:10]
                neg_seqs.append(p_ids + g_ids)
                neg_pos.append(list(range(len(p_ids) - 1, len(p_ids) - 1 + len(g_ids))))
            else:
                neg_seqs.append(p_ids)
                neg_pos.append([len(p_ids) - 1])
        neg_w_list = []
        for w, pos in zip(q_weights, neg_pos):
            tok_w = [8.0 if j == 0 else 1.0 for j in range(len(pos))]
            s_w = sum(tok_w)
            neg_w_list.extend([w * (tw / s_w) for tw in tok_w])
        negative_weights = torch.tensor(neg_w_list, dtype=torch.float32)

        max_nl = max(len(s) for s in neg_seqs)
        neg_ids = torch.full((len(neg_seqs), max_nl), pad_id, dtype=torch.long, device=device)
        neg_msk = torch.zeros((len(neg_seqs), max_nl), dtype=torch.long, device=device)
        for i, sq in enumerate(neg_seqs):
            neg_ids[i, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            neg_msk[i, : len(sq)] = 1

        s_msk_b, c_msk_b, n_msk_b = s_msk.bool(), cal_enc.attention_mask.bool(), neg_msk.bool()

        def _entry_state(ids, msk, mb):
            h0, cm0, pe0, ple0 = prepare_layer_inputs(model, ids, msk)
            h_ent = _chunked_step_range(model, 0, target_layers[0], h0, cm0, pe0, ple0, mb, bs=4) if target_layers[0] > 0 else h0.cpu()
            return h_ent, cm0, pe0, ple0

        H_cal, cm_cal, pe_cal, ple_cal = _entry_state(cal_enc.input_ids, cal_enc.attention_mask, c_msk_b)
        H_neg, cm_neg, pe_neg, ple_neg = _entry_state(neg_ids, neg_msk, n_msk_b)
        H_stu, cm_stu, pe_stu, ple_stu = _entry_state(s_ids, s_msk, s_msk_b)

        # Base probabilities at final layer for L_last readout KL
        def _base_probs(h_ent, cm0, pe0, ple0, pos_l, mb):
            h_fin = _chunked_step_range(model, target_layers[0], n_layers, h_ent, cm0, pe0, ple0, mb, bs=4)
            pts = _gather_positions(h_fin, pos_l)
            chunks = []
            for s in range(0, pts.shape[0], 32):
                e = min(pts.shape[0], s + 32)
                chunks.append(F.softmax(lm_head(hc_mixer(pts[s:e].to(head_dev))).float(), dim=-1).half().cpu())
            del h_fin, pts
            return torch.cat(chunks, dim=0)

        p_cal_cpu = _base_probs(H_cal, cm_cal, pe_cal, ple_cal, cal_pos, c_msk_b)
        p_neg_cpu = _base_probs(H_neg, cm_neg, pe_neg, ple_neg, neg_pos, n_msk_b)
        cleanup_cuda()

    lr_b_hid = 4.6e-3 * ((4096.0 / float(d_model)) ** 0.25)
    lr_b_ce = lr_b_ce_base * ((4096.0 / float(d_model)) ** 0.25)
    hid_scale = float(d_model) / float(hid_scale_div)
    m_cal = max(sum(len(p) for p in cal_pos), 1)
    opt_chunk = 4
    last_layer = target_layers[-1]
    stu_boundary_pos = [[p[0]] for p in stu_pos]
    neg_svd_pos = [[p[0]] for p in neg_pos]

    layer_logs = []
    for idx_s, l_idx in enumerate(target_layers):
        H_stu_in, H_cal_in, H_neg_in = H_stu.detach(), H_cal.detach(), H_neg.detach()
        is_last = l_idx == last_layer
        layer_dev = get_layer_device(model, l_idx)

        with torch.no_grad():
            mgr.freeze_all()
            mgr.set_all_active(False)
            spaces = ("attn_in", "mixer_out", "mlp_in", "down_proj")
            rep_hooks = [(sp, mgr.rep_module_for_space(l_idx, sp)) for sp in spaces]
            rep_hooks = [(sp, m) for sp, m in rep_hooks if m is not None]
            cal_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp, _ in rep_hooks}
            neg_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp, _ in rep_hooks}
            stu_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp, _ in rep_hooks}

            def _capture_acts(hb, cmb, peb, pleb, pos_or_mask, is_pos: bool, scale_w: float, dest: Dict[str, List[torch.Tensor]]):
                nb, sq_len = hb.shape[0], hb.shape[1]
                for s in range(0, nb, 4):
                    e = min(nb, s + 4)
                    b_cur = e - s
                    def _mk(sp_n: str):
                        def hk(m, inp, out):
                            x_d = inp[0].detach()
                            if is_pos:
                                x_3d = x_d.reshape(b_cur, sq_len, -1)
                                x_g = _gather_positions(x_3d, pos_or_mask[s:e]).float()
                            else:
                                mb_flat = pos_or_mask[s:e].reshape(-1).to(x_d.device)
                                x_g = x_d.reshape(-1, x_d.shape[-1])[mb_flat].float()
                            if x_g.shape[0] > 260:
                                x_g = x_g[:: max(1, x_g.shape[0] // 260)][:260]
                            dest[sp_n].append((x_g * scale_w).cpu())
                        return hk
                    live = [mod.register_forward_hook(_mk(sp)) for sp, mod in rep_hooks]
                    cm_s, pe_s, ple_s = slice_layer_inputs(cmb, peb, pleb, s, e, nb)
                    _ = step_layer(model, l_idx, hb[s:e], cm_s, pe_s, ple_s)
                    for hr in live:
                        hr.remove()

            _capture_acts(H_cal_in, cm_cal, pe_cal, ple_cal, c_msk_b, False, 1.0, cal_by_sp)
            if (not is_last) or vnull_neg_last:
                svd_w = neg_svd_weight if not is_last else min(neg_svd_weight, 6.0)
                _capture_acts(H_neg_in, cm_neg, pe_neg, ple_neg, neg_svd_pos, True, svd_w, neg_by_sp)
            _capture_acts(H_stu_in, cm_stu, pe_stu, ple_stu, stu_boundary_pos, True, 1.0, stu_by_sp)

            v_by_sp, c_by_sp, stu_acts = {}, {}, {}
            for sp, _ in rep_hooks:
                x_cal_cat = torch.cat(cal_by_sp[sp], dim=0)
                x_neg_cat = torch.cat(neg_by_sp[sp], dim=0) if neg_by_sp[sp] else x_cal_cat.new_zeros((0, x_cal_cat.shape[1]))
                max_cal_rows = max(192, 420 - x_neg_cat.shape[0]) if x_neg_cat.shape[0] > 0 else 420
                if x_cal_cat.shape[0] > max_cal_rows:
                    x_cal_cat = x_cal_cat[:: max(1, x_cal_cat.shape[0] // max_cal_rows)][:max_cal_rows]
                x_all = torch.cat([x_cal_cat, x_neg_cat], dim=0) if x_neg_cat.shape[0] > 0 else x_cal_cat
                x_gpu = x_all.to(device=layer_dev, dtype=torch.float32)
                x_tilde = x_gpu / math.sqrt(max(x_gpu.shape[0], 1))
                mean_var = max(float((x_tilde * x_tilde).sum().item()) / float(max(x_tilde.shape[1], 1)), 1e-8)
                q_k = min(n_null_rank, x_tilde.shape[0] - 2, x_tilde.shape[1] - 2)
                _, sv, v_mat = _safe_svd_lowrank(x_tilde, q=max(8, q_k), niter=2)
                norm_eig = (sv * sv) / mean_var
                v_by_sp[sp] = v_mat.half().detach()
                c_by_sp[sp] = (1.0 - torch.rsqrt(1.0 + alpha_null * norm_eig)).float().detach()
                stu_acts[sp] = torch.cat(stu_by_sp[sp], dim=0)
                del x_cal_cat, x_neg_cat, x_all, x_gpu, x_tilde, sv, v_mat, norm_eig
            cal_by_sp.clear(); neg_by_sp.clear(); stu_by_sp.clear()

            for idx_m, ((li, _), sp) in enumerate(mgr.mod_space.items()):
                if li == l_idx and sp in v_by_sp:
                    w_mod = mgr.wrapped[(li, _)]
                    if stu_acts[sp].shape[0] > r + 2:
                        w_mod.init_svd_null_lora(v_by_sp[sp], c_by_sp[sp], stu_acts[sp], seed_val=4200 * l_idx + idx_m, rank=r, lora_alpha=lora_alpha)
                    else:
                        w_mod.set_precond_and_init(v_by_sp[sp], c_by_sp[sp], seed_val=4200 * l_idx + idx_m, rank=r, lora_alpha=lora_alpha)
            del v_by_sp, c_by_sp, stu_acts

            def _layer_base_pts(hb, cmb, peb, pleb, pos_l, mb):
                ho = _chunked_step_range(model, l_idx, l_idx + 1, hb, cmb, peb, pleb, mb, bs=4)
                return _gather_positions(ho, pos_l).float().detach()

            H_cal_base = _layer_base_pts(H_cal_in, cm_cal, pe_cal, ple_cal, cal_pos, c_msk_b)
            H_neg_base = _layer_base_pts(H_neg_in, cm_neg, pe_neg, ple_neg, neg_pos, n_msk_b)
            H_ora_tgt = H_oracle_layers[l_idx].float().detach()

            skip_stu = skip_cal = skip_neg = None
            if is_last and l_idx < n_layers - 1:
                mgr.set_all_active(True)
                mgr.freeze_all()
                def _skip(hb, cmb, peb, pleb, pos_l, mb):
                    pts_l, pts_f = [], []
                    for s in range(0, hb.shape[0], 4):
                        e = min(hb.shape[0], s + 4)
                        cm_s, pe_s, ple_s = slice_layer_inputs(cmb, peb, pleb, s, e, hb.shape[0])
                        hl = step_layer(model, l_idx, hb[s:e], cm_s, pe_s, ple_s)
                        pts_l.append(_gather_positions(hl, pos_l[s:e]).to(head_dev))
                        hc = hl
                        for j in range(l_idx + 1, n_layers):
                            hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                        pts_f.append(_gather_positions(hc, pos_l[s:e]).to(head_dev))
                    return (torch.cat(pts_f, dim=0) - torch.cat(pts_l, dim=0)).detach()
                skip_stu = _skip(H_stu_in, cm_stu, pe_stu, ple_stu, stu_pos, s_msk_b)
                skip_cal = _skip(H_cal_in, cm_cal, pe_cal, ple_cal, cal_pos, c_msk_b)
                skip_neg = _skip(H_neg_in, cm_neg, pe_neg, ple_neg, neg_pos, n_msk_b)
            cleanup_cuda()

        mgr.activate_for_layer(l_idx)
        lr_b = lr_b_ce if is_last else lr_b_hid
        opt_groups, params_all = [], []
        for (li, _), w in mgr.wrapped.items():
            if li == l_idx and isinstance(w.lora_A, nn.Parameter):
                lr_a = lr_b * 0.40 * math.sqrt(960.0 / float(max(w.in_features, 1)))
                opt_groups.append({"params": [w.lora_A], "lr": lr_a, "weight_decay": 1e-3})
                opt_groups.append({"params": [w.lora_B], "lr": lr_b, "weight_decay": 2e-3})
                params_all.extend([w.lora_A, w.lora_B])
        opt = torch.optim.AdamW(opt_groups)

        n_steps = steps_last if is_last else steps_inter
        kl_opt_chunk = 4 if is_last else 8
        last_task = last_raw = last_cal = last_neg = 0.0
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)

            # Term 1: L_task
            task_acc = raw_acc = 0.0
            tok_off = 0
            st_bs = 2 if is_last else opt_chunk
            for s0 in range(0, H_stu_in.shape[0], st_bs):
                s1 = min(H_stu_in.shape[0], s0 + st_bs)
                cnt = sum(len(p) for p in stu_pos[s0:s1])
                t0_i, t1_i = tok_off, tok_off + cnt
                tok_off = t1_i
                with single_layer_detached_context(H_stu_in[s0:s1].to(layer_dev)) as h_det:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_stu, pe_stu, ple_stu, s0, s1, H_stu_in.shape[0], layer_dev)
                    out_s = layers[l_idx](h_det, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts_s = _gather_positions(out_s, stu_pos[s0:s1])
                    pred = pts_s.float()
                    tgt = H_ora_tgt[t0_i:t1_i].to(layer_dev)
                    wh = stu_hid_w[t0_i:t1_i].to(layer_dev)
                    rel_l2 = (pred - tgt).square().sum(dim=-1) / tgt.square().sum(dim=-1).clamp_min(1.0)
                    cos_d = 1.0 - F.cosine_similarity(pred, tgt, dim=-1)
                    l_hid_s = ((0.75 * hid_scale * rel_l2 + 1.5 * cos_d) * wh).sum()
                    if not is_last:
                        l_task = l_hid_s
                        raw_acc += float(((0.75 * rel_l2 + 1.5 * cos_d) * wh).sum().item())
                        l_task.backward()
                    else:
                        pts_lg = pts_s.to(head_dev) + (skip_stu[t0_i:t1_i] if skip_stu is not None else 0)
                        ce_acc = pts_lg.new_zeros((), dtype=torch.float32)
                        for cs in range(0, pts_lg.shape[0], 32):
                            ce_e = min(pts_lg.shape[0], cs + 32)
                            lg_s = lm_head(hc_mixer(pts_lg[cs:ce_e])).float()
                            wc = stu_ce_w[t0_i + cs : t0_i + ce_e].to(head_dev)
                            ce_acc = ce_acc + (F.cross_entropy(lg_s, tgt_tok_ids[t0_i + cs : t0_i + ce_e].to(head_dev), reduction="none") * wc).sum()
                        l_task = last_ce_w * ce_acc + last_hid_w * l_hid_s.to(head_dev)
                        raw_acc += float(ce_acc.item())
                        l_task.backward()
                    task_acc += float(l_task.item())
            last_task, last_raw = task_acc, raw_acc

            # Term 2 & 4: Calibration + Frobenius Reg
            cal_off = 0
            cal_acc = 0.0
            for cs0 in range(0, H_cal_in.shape[0], kl_opt_chunk):
                cs1 = min(H_cal_in.shape[0], cs0 + kl_opt_chunk)
                cnt = sum(len(p) for p in cal_pos[cs0:cs1])
                ct0, ct1 = cal_off, cal_off + cnt
                cal_off = ct1
                with single_layer_detached_context(H_cal_in[cs0:cs1].to(layer_dev)) as h_cdet:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_cal, pe_cal, ple_cal, cs0, cs1, H_cal_in.shape[0], layer_dev)
                    out_c = layers[l_idx](h_cdet, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts_c = _gather_positions(out_c, cal_pos[cs0:cs1])
                    cb = H_cal_base[ct0:ct1].to(layer_dev)
                    pred_c = pts_c.float()
                    rel_c = (pred_c - cb).square().sum(dim=-1) / cb.square().sum(dim=-1).clamp_min(1.0)
                    cos_c = 1.0 - F.cosine_similarity(pred_c, cb, dim=-1)
                    l_cal_hid = (0.75 * hid_scale * rel_c + 1.5 * cos_c).sum() / float(m_cal)
                    if not is_last:
                        l_cal = l_cal_hid
                        loss_c = lambda_cal_hid * l_cal
                    else:
                        pts_clg = pts_c.to(head_dev) + (skip_cal[ct0:ct1] if skip_cal is not None else 0)
                        kl_c_sum = pts_clg.new_zeros((), dtype=torch.float32)
                        for vs in range(0, pts_clg.shape[0], 32):
                            ve = min(pts_clg.shape[0], vs + 32)
                            lp_c = F.log_softmax(lm_head(hc_mixer(pts_clg[vs:ve])).float(), dim=-1)
                            pc_sl = p_cal_cpu[ct0 + vs : ct0 + ve].to(device=head_dev, dtype=torch.float32)
                            kl_c_sum = kl_c_sum + (pc_sl * (pc_sl.clamp(min=1e-12).log() - lp_c)).sum()
                        l_cal = kl_c_sum / float(m_cal)
                        loss_c = lambda_cal_kl * l_cal + lambda_cal_hid * l_cal_hid.to(head_dev)
                    if cs0 == 0:
                        loss_c = loss_c + lambda_reg * mgr.get_layer_frob_reg(l_idx).to(loss_c.device)
                    loss_c.backward()
                    cal_acc += float(l_cal.item())
            last_cal = cal_acc

            # Term 3: Negative / Anti-Bleed Preservation (Reverse-Weighted Jeffreys KL at readout)
            neg_off = 0
            neg_acc = 0.0
            for ns0 in range(0, H_neg_in.shape[0], kl_opt_chunk):
                ns1 = min(H_neg_in.shape[0], ns0 + kl_opt_chunk)
                cnt = sum(len(p) for p in neg_pos[ns0:ns1])
                nt0, nt1 = neg_off, neg_off + cnt
                neg_off = nt1
                with single_layer_detached_context(H_neg_in[ns0:ns1].to(layer_dev)) as h_ndet:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_neg, pe_neg, ple_neg, ns0, ns1, H_neg_in.shape[0], layer_dev)
                    out_n = layers[l_idx](h_ndet, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"], conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s)
                    pts_n = _gather_positions(out_n, neg_pos[ns0:ns1])
                    nb_t = H_neg_base[nt0:nt1].to(layer_dev)
                    pred_n = pts_n.float()
                    rel_n = (pred_n - nb_t).square().sum(dim=-1) / nb_t.square().sum(dim=-1).clamp_min(1.0)
                    cos_n = 1.0 - F.cosine_similarity(pred_n, nb_t, dim=-1)
                    nw_d = negative_weights[nt0:nt1].to(layer_dev)
                    l_neg_hid = ((0.75 * hid_scale * rel_n + 1.5 * cos_n) * nw_d).sum()
                    if not is_last:
                        l_neg = l_neg_hid
                        (lambda_neg_hid * l_neg).backward()
                    else:
                        pts_nlg = pts_n.to(head_dev) + (skip_neg[nt0:nt1] if skip_neg is not None else 0)
                        jkl_sum = pts_nlg.new_zeros((), dtype=torch.float32)
                        nw_h = negative_weights[nt0:nt1].to(head_dev)
                        for vs in range(0, pts_nlg.shape[0], 32):
                            ve = min(pts_nlg.shape[0], vs + 32)
                            lp_n = F.log_softmax(lm_head(hc_mixer(pts_nlg[vs:ve])).float(), dim=-1)
                            pn_sl = p_neg_cpu[nt0 + vs : nt0 + ve].to(device=head_dev, dtype=torch.float32)
                            log_pn = pn_sl.clamp(min=1e-12).log()
                            fwd_t = (pn_sl * (log_pn - lp_n)).sum(dim=-1)
                            rev_t = (lp_n.exp() * (lp_n - log_pn)).sum(dim=-1)
                            per_t = (1.0 - neg_rev_w) * fwd_t + neg_rev_w * rev_t
                            jkl_sum = jkl_sum + (per_t * nw_h[vs:ve]).sum()
                        l_neg = jkl_sum
                        (lambda_neg_kl * l_neg + last_neg_hid_w * l_neg_hid.to(head_dev)).backward()
                    neg_acc += float(l_neg.item())
            last_neg = neg_acc

            torch.nn.utils.clip_grad_norm_(params_all, 1.0)
            opt.step()
            if is_last and step >= 14 and last_raw < 0.08 and last_neg < 0.008:
                break

        mgr.merge_and_freeze_layer(l_idx)
        del opt, H_cal_base, H_neg_base, H_ora_tgt, skip_stu, skip_cal, skip_neg
        layer_logs.append({
            "layer": l_idx,
            "mode": "readout_ce" if is_last else "oracle_hid",
            "task_loss": round(last_task, 4),
            "raw_task": round(last_raw, 4),
            "cal": round(last_cal, 5),
            "neg": round(last_neg, 5),
        })
        print(f"    [Oracle-O1 L{l_idx}] {layer_logs[-1]}", flush=True)

        if idx_s + 1 < len(target_layers):
            next_l = target_layers[idx_s + 1]
            with torch.no_grad():
                H_stu = _chunked_step_range(model, l_idx, next_l, H_stu_in, cm_stu, pe_stu, ple_stu, s_msk_b, bs=4)
                H_cal = _chunked_step_range(model, l_idx, next_l, H_cal_in, cm_cal, pe_cal, ple_cal, c_msk_b, bs=4)
                H_neg = _chunked_step_range(model, l_idx, next_l, H_neg_in, cm_neg, pe_neg, ple_neg, n_msk_b, bs=4)
        del H_stu_in, H_cal_in, H_neg_in
        cleanup_cuda()

    mgr.freeze_all()
    mgr.set_all_active(True)
    return mgr, {
        "method": "OracleDistill_LayerMatched_O1_SFT",
        "target_layers": target_layers,
        "loss_terms": 4,
        "extraction": ext_stats,
        "layer_logs": layer_logs,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["bio_logic", "pop_culture", "code_api"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--regime", choices=["o1_oracle", "zero_bp", "both"], default="o1_oracle")
    parser.add_argument("--steps-inter", type=int, default=20)
    parser.add_argument("--steps-last", type=int, default=28)
    args = parser.parse_args()

    sft_layers = list(DEFAULT_SFT_LAYERS)
    for fn in ("phase1_anatomy_cartography_dual_t4.json", "phase1_anatomy_cartography_single_t4.json"):
        p = LAB_DIR / fn
        if p.exists():
            rec = json.loads(p.read_text()).get("recommended_targets", {}).get("sft", sft_layers)
            # Ensure 4 upper QSA layers [23, 27, 35, 39] when cartography picked 3 of them
            sft_layers = sorted(set(rec) | {23, 27, 35, 39}) if set(rec).issubset({23, 27, 31, 35, 39}) else rec
            break

    model, tok, meta = load_qwen4_gguf(device_mode="auto")
    static_mb = measure_static_vram_mb(model)
    cal_texts, kl_texts = load_smoltalk_disjoint_qwen4(tok)
    ckpt_dir = LAB_DIR / "sft_ckpt_cache"
    ckpt_dir.mkdir(exist_ok=True)
    summary = []

    for seed in args.seeds:
        for domain in args.domains:
            batch = get_domain_batch(domain, seed)
            print(f"\n=== Phase 2 SFT (v15 OracleDistill) | domain={domain} seed={seed} layers={sft_layers} ===", flush=True)

            if args.regime in ("zero_bp", "both"):
                with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_z:
                    items_z, _, _ = extract_qwen4_training_items(
                        model, tok, batch["doc_text"], device="cuda:0",
                        mock_module_name=batch.get("mock_module_name"),
                        mock_module_source=batch.get("mock_module_source"),
                    )
                    mgr_z, diag_z = synthesize_zero_bp_ridge_sft(model, tok, items_z, [], cal_texts, sft_layers, "cuda:0")
                dom_z = evaluate_domain(model, tok, domain, seed, device="cuda:0", lora_manager=mgr_z)
                ret_z = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=mgr_z)
                rec_z = {
                    "phase": "phase2_sft", "method": "ZeroBackprop_NullRidge_SFT", "mode": meta["device_mode"],
                    "domain": domain, "seed": seed, "domain_metrics": dom_z, "retention_metrics": ret_z,
                    "overhead_mb": round(g_z.metrics.activation_vram_overhead_mb, 2),
                    "wall_sec": round(g_z.metrics.wall_time_sec, 2), "diag": diag_z,
                }
                log_experiment_jsonl(rec_z)
                summary.append(rec_z)
                print("  [ZeroBP-SFT]", dom_z, ret_z, f"ovh={rec_z['overhead_mb']}MB", flush=True)
                mgr_z.uninstall()
                cleanup_cuda()

            if args.regime in ("o1_oracle", "both"):
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o:
                    mgr_o, diag_o = synthesize_oracle_distill_qwen4_sft(
                        model, tok, batch["doc_text"], cal_texts, sft_layers, "cuda:0",
                        steps_inter=args.steps_inter, steps_last=args.steps_last,
                        mock_module_name=batch.get("mock_module_name"),
                        mock_module_source=batch.get("mock_module_source"),
                    )
                dom_o = evaluate_domain(model, tok, domain, seed, device="cuda:0", lora_manager=mgr_o)
                ret_o = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=mgr_o)
                ckpt_p = ckpt_dir / f"qwen4_{domain}_s{seed}.pt"
                torch.save({"state": mgr_o.export_state_dict(), "layers": sft_layers}, ckpt_p)
                rec_o = {
                    "phase": "phase2_sft", "method": "OracleDistill_LayerMatched_O1_SFT", "mode": meta["device_mode"],
                    "domain": domain, "seed": seed, "domain_metrics": dom_o, "retention_metrics": ret_o,
                    "overhead_mb": round(g_o.metrics.activation_vram_overhead_mb, 2),
                    "wall_sec": round(g_o.metrics.wall_time_sec, 2), "diag": diag_o, "ckpt": str(ckpt_p),
                }
                log_experiment_jsonl(rec_o)
                summary.append(rec_o)
                print("  [Oracle-O1-SFT]", dom_o, ret_o, f"ovh={rec_o['overhead_mb']}MB", flush=True)
                mgr_o.uninstall()
                cleanup_cuda()

            out_path = LAB_DIR / f"phase2_sft_summary_{meta['device_mode']}.json"
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_path = LAB_DIR / f"phase2_sft_summary_{meta['device_mode']}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[phase2] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
