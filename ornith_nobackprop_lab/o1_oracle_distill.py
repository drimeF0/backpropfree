"""Mechanism 1 & 4 (Iter 20): On-Policy In-Context Oracle Distillation + Layer-Matched Hidden Alignment.

Zero full-model backprop, <= 4 loss/reg terms, zero manual anchors, zero regex doc parsing.
Runs unmodified across code_api, pop_culture, bio_logic, and concealed Domain 4.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from guards import NoBackpropGuard, cleanup_cuda
from iter_1_transfer_cot_block import UnifiedTransferManager
from iter_3_hybrid_svd_transfer import _init_svd_null_lora
from probes import gather_positions
from unified_model_utils import (
    ModelSpec,
    apply_chat_safe,
    get_layers,
    get_lm_head,
    get_lm_norm,
    prepare_layer_inputs_unified,
    slice_cm_map,
    slice_pe,
    step_layer_unified,
)
from universal_eval import (
    LAB_DIR,
    SYS_CODE,
    SYS_COT,
    SYS_QA,
    batched_greedy_generate,
    compute_conditional_logps,
    is_refusal_output,
    safe_svd_lowrank,
)
from universal_sandbox import check_smoke_exercise, extract_python_code, run_code_in_sandbox, strip_thinking
from universal_sft import (
    _auto_negative_prompts,
    _build_raw_continuation_pairs,
    _chunked_step_range,
    _clean_derivation,
    _evenly_stride,
    _extract_generic_neg_prompts_from_smoltalk,
    _fingerprint,
    _instructor_prompt,
    _parse_self_extracted_qa,
    _round_robin_select,
    _split_short_windows,
    _chunk_document_by_paragraphs,
    _token_overlap_score,
    compute_skip_residual,
    _EXTRACT_QA_SYS,
    _EXTRACT_QA_USER,
    _REASONING_TASK,
)

ORACLE_EXTRACTION_VERSION = "oracle_smoke|v2"

_CLEAN_REASONING_TASK = """Write ONE short multi-hop question requiring recall of at least two separate facts
from the document and combining them (e.g., computing an age/year/difference or chaining two entities).
Name the main subject explicitly.
CRITICAL: Do NOT state the intermediate facts, years, ages, or numbers inside the question itself (never write 'Given that...').
Output ONLY the single question ending with '?'."""


@torch.no_grad()
def _extract_oracle_code_trajectories(
    model: nn.Module,
    tokenizer,
    doc_text: str,
    chunks: List[str],
    device: str,
    module: str,
    source: str,
    stats: Dict[str, int],
) -> List[Dict[str, str]]:
    """Generate tasks & InContext_Oracle solutions, verified via AST + seccomp mock-module smoke execution."""
    focuses = []
    for c in chunks:
        focuses.append(f"Focus on the primary API usage in this excerpt:\n{c}")
        focuses.append(f"Focus on a different method, parameter order, or return value in this excerpt:\n{c}")
    focuses.extend([f"Combine operations across sections to exercise {f}." for f in (
        "a basic create, mount, write, and read round-trip",
        "a complete initialization-to-query workflow with materialization",
        "a documented error condition or invalid input handling",
        "a state transition or mount-update-unmount sequence",
        "filtering, sorting, or aggregating materialized records",
        "a boundary case with missing, empty, or default arguments",
        "combining two or more classes or helper functions",
        "chaining two API calls where the first result configures the second",
        "exact positional vs keyword argument ordering of write or scan methods",
        "resource cleanup using try/finally and verifying persisted state",
        "batch chunking using module constants or limits",
        "compaction, migration, or summary metric computation",
    )])

    def _gen_with_doc(instructions: List[str], budget: int, sys_msg: Optional[str] = None) -> List[str]:
        if sys_msg is None:
            prompts = [_instructor_prompt(tokenizer, inst, doc_text) for inst in instructions]
        else:
            prompts = [
                apply_chat_safe(
                    tokenizer,
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{inst}"}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for inst in instructions
            ]
        return batched_greedy_generate(model, tokenizer, prompts, device, batch_size=3, max_new_tokens=budget, max_input_length=3400)

    raw_questions = _gen_with_doc([
        f"{focus}\nWrite a 2-sentence natural-language programming task for `{module}`. "
        "Explicitly include the function signature `def <snake_case_name>(<args>):` on the first line, "
        "followed by a concise prose description of what documented `{module}` calls to run and what to return. "
        "CRITICAL: Do NOT write Python function bodies or ```python code fences—output plain-text task instructions only."
        for focus in focuses
    ], budget=96)
    questions = []
    for q in raw_questions:
        qc = strip_thinking(q).strip()
        if "```" in qc:
            qc = qc.split("```", 1)[0].strip()
        lines = [ln.strip() for ln in qc.splitlines() if ln.strip()]
        # Drop lines that look like function body statements (e.g., `engine = ...`, `return ...`)
        clean_lines = [ln for ln in lines if not ln.startswith(("import ", "from ", "return ", "for ", "try:", "except ", "finally:"))]
        qc = "\n".join(clean_lines[:4]).strip()
        if len(qc) >= 20 and "def " in qc:
            questions.append(qc)
    stats["code_candidates"] = len(questions)

    # On-policy InContext_Oracle solutions
    sol_raws = _gen_with_doc([
        f"Implement the following function using `{module}`.\n\n{q}" for q in questions
    ], budget=230, sys_msg=SYS_CODE)

    def _clean_impl(raw: str, task_text: str) -> Tuple[str, str, str]:
        code = extract_python_code(raw)
        try:
            nodes = ast.parse(code).body
        except SyntaxError:
            return code, "", ""
        fns = [n for n in nodes if isinstance(n, ast.FunctionDef)]
        if not fns:
            return code, "", ""
        helper = next((f for f in fns if f.name in task_text), fns[-1])
        cleaned = ast.unparse(ast.Module(body=[n for n in nodes if isinstance(
            n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[]))
        sig = f"def {helper.name}({ast.unparse(helper.args)})"
        return cleaned, helper.name, sig

    impls = [_clean_impl(raw, q) for raw, q in zip(sol_raws, questions)]
    smoke_raws = _gen_with_doc([
        f"TASK: {q}\nFunction: `{sig}`\n"
        f"Write 1 to 4 lines of Python that call `{fn_name}(...)` with valid concrete arguments from the "
        f"documentation to smoke-test it against `{module}`. If testing an error-handling function, wrap the "
        f"call in `try: ... except Exception: pass`. Output ONLY a ```python code block with NO `def`."
        for q, (_, fn_name, sig) in zip(questions, impls)
    ], budget=96)

    pending = [(q, code, fn_name, sig, extract_python_code(smk)) for q, (code, fn_name, sig), smk in zip(questions, impls, smoke_raws)]
    items: List[Dict[str, str]] = []
    seen = set()

    for attempt in range(2):
        repairs = []
        for q, code, fn_name, sig, smoke in pending:
            name, err = check_smoke_exercise(code, smoke, module, preferred_fn=fn_name or None)
            if name:
                res = run_code_in_sandbox(
                    code, smoke, expected_fn=name,
                    mock_module_name=module, mock_module_source=source,
                    generated_exercise=True,
                )
                if res.passed:
                    if q not in seen and code not in seen:
                        items.append({"sys": SYS_CODE, "user": q, "target": f"```python\n{code}\n```", "mode": "task"})
                        seen.update((q, code))
                        stats["code_first_pass" if attempt == 0 else "code_repaired"] += 1
                    continue
                err = f"{res.error_type}: {res.message}"
            stats["code_failed"] = stats.get("code_failed", 0) + 1
            repairs.append((q, code, fn_name, sig, smoke, err))
        print(f"  [Oracle Smoke REPL round {attempt}] kept={len(items)} repairs={len(repairs)} stats={stats}", flush=True)
        if attempt == 1 or not repairs:
            break
        # 1 Oracle repair pass
        fixed_sols = _gen_with_doc([
            f"TASK: {q}\nPrevious code:\n```python\n{code}\n```\nSmoke call:\n```python\n{smk}\n```\nError: {err}\n"
            f"Fix ONLY the function implementation using `{module}` per the reference doc."
            for q, code, _, _, smk, err in repairs
        ], budget=230, sys_msg=SYS_CODE)
        fixed_impls = [_clean_impl(raw, r[0]) for raw, r in zip(fixed_sols, repairs)]
        fixed_smk = _gen_with_doc([
            f"TASK: {r[0]}\nFunction: `{sig}`\nPrevious smoke error: {r[5]}\n"
            f"Write a minimal valid 1-4 line Python smoke call invoking `{fn_name}(...)` in a ```python block."
            for r, (_, fn_name, sig) in zip(repairs, fixed_impls)
        ], budget=96)
        pending = [
            (r[0], code, fn_name, sig, extract_python_code(smk))
            for r, (code, fn_name, sig), smk in zip(repairs, fixed_impls, fixed_smk)
        ]
    return items


@torch.no_grad()
def extract_oracle_training_items(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    doc_text: str,
    device: str,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """On-policy InContext_Oracle extraction in torch.no_grad()."""
    doc_hash = _fingerprint([spec.model_id, doc_text, mock_module_name, mock_module_source])
    cache_path = LAB_DIR / f"oracle_extraction_cache_{spec.scale}.json"
    cache_key = f"{doc_hash}|{ORACLE_EXTRACTION_VERSION}"
    if use_cache and cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache_key in cache_obj:
                entry = cache_obj[cache_key]
                return list(entry["items"]), dict(entry["stats"])
        except Exception:
            pass

    qa_chars = 500 if spec.scale == "small" else 1350
    task_chars = 1200 if spec.scale == "small" else 1600
    qa_chunks = _split_short_windows(doc_text, max_chars=qa_chars)
    task_chunks = _chunk_document_by_paragraphs(doc_text, max_chars=task_chars, overlap_paras=0)

    qa_prompts = [
        apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": _EXTRACT_QA_SYS}, {"role": "user", "content": _EXTRACT_QA_USER.format(chunk=c)}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for c in qa_chunks
    ]
    qa_raws = batched_greedy_generate(model, tokenizer, qa_prompts, device, batch_size=4, max_new_tokens=220)

    code_stats = {"code_candidates": 0, "code_first_pass": 0, "code_repaired": 0}
    verified_code: List[Dict[str, str]] = []
    task_inputs = []
    if mock_module_source is not None:
        assert mock_module_name
        verified_code = _extract_oracle_code_trajectories(
            model, tokenizer, doc_text, task_chunks, device, mock_module_name, mock_module_source, code_stats
        )
    else:
        task_inputs = [(c, "Combine related facts within this excerpt.") for c in task_chunks]
        for focus in (
            "identify a shared connection across sections",
            "derive a quantity, age, or time interval",
            "trace a relationship through an intermediate entity",
            "compare two chains of events",
        ):
            task_inputs.append((doc_text, f"Use distinct sections to {focus}."))

    seen_q = set()
    qa_buckets: List[List[Tuple[int, str, str, str]]] = []
    for ci, (c, raw) in enumerate(zip(qa_chunks, qa_raws)):
        b_list: List[Tuple[int, str, str, str]] = []
        for q, a in _parse_self_extracted_qa(raw):
            qn = q.lower()
            if qn not in seen_q:
                seen_q.add(qn)
                b_list.append((ci, c, q, a))
        qa_buckets.append(b_list)
    cand_qas = _round_robin_select(qa_buckets, cap=80)

    # In-context Oracle concise answer refinement + likelihood filter
    refined_qas: List[Tuple[int, str, str, str]] = []
    if cand_qas:
        ref_prompts = [
            apply_chat_safe(
                tokenizer,
                [
                    {"role": "system", "content": SYS_QA},
                    {"role": "user", "content": f"Reference Document:\n{c}\n\nAnswer concisely (1 to 6 words only).\nQuestion: {q}"},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, c, q, _ in cand_qas
        ]
        ref_bs = 8 if spec.scale == "large" else 12
        ref_ans = batched_greedy_generate(model, tokenizer, ref_prompts, device, batch_size=ref_bs, max_new_tokens=18)
        for (ci, c, q, a_orig), a_ref in zip(cand_qas, ref_ans):
            a_r = a_ref.splitlines()[0].strip().rstrip(".") if a_ref else ""
            a_o = a_orig.splitlines()[0].strip().rstrip(".") if a_orig else ""
            ans = a_r if (a_r and len(a_r) <= 64) else a_o
            ans_low = ans.lower()
            if not ans or len(ans) > 72 or len(ans.split()) > 7 or "answer:" in ans_low or "question:" in ans_low:
                continue
            if len(ans_low) >= 6 and ans_low in q.lower():
                continue
            refined_qas.append((ci, c, q, ans))

    verified_by_chunk: Dict[int, List[Tuple[int, str, str, str]]] = {}
    if refined_qas:
        lp_bs = 4 if spec.scale == "large" else 10
        ctx_p = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": f"Reference Document:\n{c}\n\n{q}"}], add_generation_prompt=True, enable_thinking=False)
            for _, c, q, _ in refined_qas
        ]
        noc_p = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA}, {"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
            for _, _, q, _ in refined_qas
        ]
        ans_l = [a for _, _, _, a in refined_qas]
        lp_ctx = compute_conditional_logps(model, tokenizer, ctx_p, ans_l, device, batch_size=lp_bs, max_length=768)
        lp_noc = compute_conditional_logps(model, tokenizer, noc_p, ans_l, device, batch_size=lp_bs, max_length=384)
        seen_ans_count: Dict[str, int] = {}
        qa_cap = 36 if mock_module_source is not None else 48
        for (ci, c, q, ans), lc, ln in zip(refined_qas, lp_ctx, lp_noc):
            n_t = max(len(tokenizer.encode(ans, add_special_tokens=False)), 1)
            if (lc - ln) / float(n_t) >= 0.30 and (lc / float(n_t)) >= -1.25:
                ak = ans.lower()
                if seen_ans_count.get(ak, 0) < 2:
                    seen_ans_count[ak] = seen_ans_count.get(ak, 0) + 1
                    verified_by_chunk.setdefault(ci, []).append((ci, c, q, ans))
        verified_qas = _round_robin_select([verified_by_chunk[k] for k in sorted(verified_by_chunk)], cap=qa_cap)
    else:
        verified_qas = []

    items: List[Dict[str, str]] = []
    for _, _, q, ans in verified_qas:
        items.append({"sys": SYS_QA, "user": q, "target": ans, "mode": "qa"})

    n_para = 0
    if verified_qas:
        para_src = _evenly_stride(verified_qas, cap=(14 if mock_module_source is not None else 24))
        para_prompts = [
            apply_chat_safe(
                tokenizer,
                [
                    {"role": "system", "content": "You paraphrase questions while preserving every specific name, entity, or symbol."},
                    {"role": "user", "content": f"Rewrite this question in 1 different natural phrasing keeping the exact subject and expected answer '{ans}'. Output ONLY the rewritten question:\n{q}"},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, _, q, ans in para_src
        ]
        para_gens = batched_greedy_generate(model, tokenizer, para_prompts, device, batch_size=8 if spec.scale == "large" else 10, max_new_tokens=36)
        for (_, _, q_orig, ans), qp in zip(para_src, para_gens):
            qp_c = qp.splitlines()[0].strip() if qp else ""
            if 12 <= len(qp_c) <= 180 and qp_c.lower() != q_orig.lower() and qp_c.lower() not in seen_q:
                if ans.lower() not in qp_c.lower() or len(ans) < 6:
                    seen_q.add(qp_c.lower())
                    items.append({"sys": SYS_QA, "user": qp_c, "target": ans, "mode": "qa"})
                    n_para += 1

    items.extend(verified_code)

    reasoning_count = 0
    if task_inputs:
        task_prompts = [_instructor_prompt(tokenizer, _CLEAN_REASONING_TASK + "\n" + focus, c) for c, focus in task_inputs]
        task_raws = batched_greedy_generate(model, tokenizer, task_prompts, device, batch_size=3, max_new_tokens=90, max_input_length=3000)
        cand_tasks = []
        for ti, ((context, _), raw) in enumerate(zip(task_inputs, task_raws)):
            beginning, mark, _ = strip_thinking(raw).partition("?")
            task = beginning.strip().removeprefix("QUESTION:").strip() + mark
            low_t = task.casefold()
            if (mark and len(task) >= 16 and low_t not in seen_q
                    and not low_t.startswith(("given ", "**", "subject:"))
                    and "given that" not in low_t):
                cand_tasks.append((ti, context, task))
                seen_q.add(low_t)
        if cand_tasks:
            prompts = [
                apply_chat_safe(
                    tokenizer,
                    [
                        {"role": "system", "content": SYS_COT},
                        {"role": "user", "content": f"Reference document:\n{doc_text}\n\n{task}\n"
                                                    "State the supporting facts and connection concisely in 1-2 sentences. "
                                                    "End on a separate line with Final Answer: <short value>."},
                    ],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for _, _, task in cand_tasks
            ]
            refined = batched_greedy_generate(model, tokenizer, prompts, device, batch_size=3, max_new_tokens=160, max_input_length=3000)
            for (_, context, task), revised in zip(cand_tasks, refined):
                target = _clean_derivation(revised)
                if target and _token_overlap_score(context, task + " " + target) >= 2:
                    items.append({"sys": SYS_COT, "user": task, "target": target, "mode": "task"})
                    reasoning_count += 1

    max_raw = 4 if len(verified_code) >= 8 else 8
    raw_pairs = _build_raw_continuation_pairs(doc_text, tokenizer, max_pairs=max_raw)
    items.extend(raw_pairs)

    stats = {
        **code_stats,
        "n_reasoning_tasks": reasoning_count,
        "n_qa_extracted": len(verified_qas),
        "n_qa_paraphrased": n_para,
        "n_code_verified": len(verified_code),
        "n_raw_cont": len(raw_pairs),
        "total_train_items": len(items),
    }
    print(f"  [Oracle extraction] {stats}", flush=True)
    if use_cache and items:
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            cache_obj[cache_key] = {"items": items, "stats": stats}
            cache_path.write_text(json.dumps(cache_obj), encoding="utf-8")
        except Exception:
            pass
    return items, stats


def _tokenize_paired_oracle_student(
    tokenizer,
    items: List[Dict[str, str]],
    doc_text: str,
    device: str,
    max_stu_len: int = 512,
    max_ora_len: int = 2176,
    max_tgt_len: int = 280,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]], torch.Tensor, torch.Tensor, torch.Tensor, List[List[int]], List[List[int]]]:
    """Tokenize matched Student (no-doc) and Oracle (with-doc) sequences with exact 1-to-1 target positions."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

    stu_seqs, stu_pos = [], []
    ora_seqs, ora_pos = [], []
    tgt_ids: List[int] = []
    hid_w_list: List[float] = []
    ce_w_list: List[float] = []

    for it in items:
        s_prompt = apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        o_prompt = apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": it["sys"]}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{it['user']}"}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        sp_ids = tokenizer.encode(s_prompt, add_special_tokens=False)
        op_ids = tokenizer.encode(o_prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(it["target"], add_special_tokens=False)
        mode = it.get("mode", "qa")
        if eos_id is not None and mode != "raw_cont":
            t_ids = t_ids + [eos_id]
        t_ids = t_ids[:max_tgt_len]
        if not sp_ids or not op_ids or not t_ids:
            continue
        if len(sp_ids) + len(t_ids) > max_stu_len:
            sp_ids = sp_ids[-max(16, max_stu_len - len(t_ids)):]
        if len(op_ids) + len(t_ids) > max_ora_len:
            op_ids = op_ids[-max(64, max_ora_len - len(t_ids)):]

        stu_seqs.append(sp_ids + t_ids)
        stu_pos.append(list(range(len(sp_ids) - 1, len(sp_ids) - 1 + len(t_ids))))
        ora_seqs.append(op_ids + t_ids)
        ora_pos.append(list(range(len(op_ids) - 1, len(op_ids) - 1 + len(t_ids))))
        tgt_ids.extend(t_ids)
        w_h = 0.15 if mode == "raw_cont" else 1.0
        w_c = 0.50 if mode == "raw_cont" else 1.0
        hid_w_list.extend([w_h] * len(t_ids))
        ce_w_list.extend([w_c] * len(t_ids))

    max_sl = max(len(s) for s in stu_seqs)
    s_ids_t = torch.full((len(stu_seqs), max_sl), pad_id, dtype=torch.long, device=device)
    s_msk_t = torch.zeros((len(stu_seqs), max_sl), dtype=torch.long, device=device)
    for i, s in enumerate(stu_seqs):
        s_ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        s_msk_t[i, : len(s)] = 1

    hid_w_t = torch.tensor(hid_w_list, dtype=torch.float32, device=device)
    hid_w_t = hid_w_t / hid_w_t.sum().clamp_min(1e-8)
    ce_w_t = torch.tensor(ce_w_list, dtype=torch.float32, device=device)
    ce_w_t = ce_w_t / ce_w_t.sum().clamp_min(1e-8)
    return s_ids_t, s_msk_t, stu_pos, torch.tensor(tgt_ids, dtype=torch.long, device=device), hid_w_t, ce_w_t, ora_seqs, ora_pos


@torch.no_grad()
def _self_generated_generic_qa_negatives(
    model: nn.Module,
    tokenizer,
    device: str,
    max_n: int = 20,
) -> List[Tuple[str, str]]:
    """Generate generic world-knowledge & CS factual QA negatives purely from the base model (zero manual anchors)."""
    categories = (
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
                {
                    "role": "user",
                    "content": (
                        f"Write 6 diverse, short factual trivia questions about {cat}. "
                        "Each question must have a clear 1-to-4-word answer and end with '?'. "
                        "Output ONLY the 6 questions, one per line, with no numbering or answers."
                    ),
                },
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for cat in categories
    ]
    raw_qs = batched_greedy_generate(model, tokenizer, gen_prompts, device, batch_size=4, max_new_tokens=160)
    questions: List[str] = []
    seen = set()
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
        apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": SYS_QA}, {"role": "user", "content": q}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in questions
    ]
    answers = batched_greedy_generate(model, tokenizer, qa_prompts, device, batch_size=8, max_new_tokens=10)
    out: List[Tuple[str, str]] = []
    for p, a in zip(qa_prompts, answers):
        ac = strip_thinking(a).strip()
        if ac and len(ac) <= 64 and not is_refusal_output(ac):
            out.append((p, ac))
            if len(out) >= max_n:
                break
    return out


def synthesize_oracle_distill_sft(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    doc_text: str,
    cal_texts: List[str],
    target_layers: List[int],
    device: str,
    r: int = 16,
    lora_alpha: float = 20.0,
    alpha_null: float = 8.0,
    n_null_rank: int = 160,
    steps_inter: Optional[int] = None,
    steps_last: Optional[int] = None,
    lambda_cal_hid: float = 10.0,
    lambda_neg_hid: float = 180.0,
    lambda_cal_kl: float = 10.0,
    lambda_neg_kl: float = 100.0,
    lambda_reg: float = 0.012,
    neg_rev_w: float = 0.90,
    vnull_neg_last: bool = True,
    neg_svd_weight: float = 10.0,
    hid_scale_div: float = 128.0,
    lr_b_ce_base: float = 2.2e-3,
    last_ce_w: float = 0.65,
    last_hid_w: float = 0.15,
    last_neg_hid_w: float = 220.0,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
    save_sft_cache: bool = False,
    use_sft_cache: bool = False,
) -> Tuple[UnifiedTransferManager, Dict[str, object]]:
    """Layer-Matched Oracle Hidden Distillation (intermediate layers) + Readout CE/KL+Hid (last layer)."""
    t0 = time.perf_counter()
    layers = get_layers(model)
    n_layers = len(layers)
    target_layers = sorted(set(int(l) for l in target_layers))
    lm_norm = get_lm_norm(model)
    lm_head = get_lm_head(model)
    d_model = spec.hidden_size
    is_large = d_model >= 2048
    if steps_inter is None:
        steps_inter = 20 if is_large else 20
    if steps_last is None:
        steps_last = 24 if is_large else 24
    fwd_bs = 4 if is_large else 12
    ora_bs = 1 if is_large else 4
    gen_bs = 8 if is_large else 16

    ckpt_tag = "sft|v13_" + ORACLE_EXTRACTION_VERSION + "_" + _fingerprint([
        spec.model_id, mock_module_name, mock_module_source, cal_texts, r, lora_alpha, alpha_null,
        n_null_rank, steps_inter, steps_last, lambda_cal_hid, lambda_neg_hid,
        lambda_cal_kl, lambda_neg_kl, lambda_reg, neg_rev_w, vnull_neg_last,
        neg_svd_weight, hid_scale_div, lr_b_ce_base, last_ce_w, last_hid_w,
        last_neg_hid_w, torch.initial_seed(),
    ])
    ckpt_dir = LAB_DIR / "sft_ckpt_cache"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    doc_h = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:12]
    ckpt_file = ckpt_dir / f"oracle_{spec.scale}_{doc_h}_{'_'.join(map(str, target_layers))}_{ckpt_tag}.pt"

    if use_sft_cache and ckpt_file.exists():
        mgr = UnifiedTransferManager(model, target_layers=target_layers, r=r, lora_alpha=lora_alpha)
        payload = torch.load(ckpt_file, map_location=device)
        for k_tup, (a_t, b_t) in payload["weights"].items():
            if k_tup in mgr.wrapped:
                mgr.wrapped[k_tup].lora_A.data.copy_(a_t.to(device))
                mgr.wrapped[k_tup].lora_B.data.copy_(b_t.to(device))
        mgr.freeze_all()
        mgr.set_all_active(True)
        meta = dict(payload.get("meta", {}))
        meta["loaded_from_cache"] = True
        return mgr, meta

    mgr = UnifiedTransferManager(model, target_layers=target_layers, r=r, lora_alpha=lora_alpha)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    with torch.no_grad():
        mgr.freeze_all()
        mgr.set_all_active(False)

        train_items, ext_stats = extract_oracle_training_items(
            model, tokenizer, spec, doc_text, device,
            mock_module_name=mock_module_name, mock_module_source=mock_module_source,
        )
        stu_ids, stu_mask, stu_pos, tgt_tok_ids, stu_hid_w, stu_ce_w, ora_seqs, ora_pos = _tokenize_paired_oracle_student(
            tokenizer, train_items, doc_text, device
        )

        # Capture Oracle hidden targets at every target layer in a single no_grad pass
        ora_targets_cpu: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
        for s in range(0, len(ora_seqs), ora_bs):
            e = min(len(ora_seqs), s + ora_bs)
            sub = ora_seqs[s:e]
            ml = max(len(x) for x in sub)
            o_ids = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            o_msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for idx, sq in enumerate(sub):
                o_ids[idx, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
                o_msk[idx, : len(sq)] = 1
            ob_m = o_msk.bool()
            h_cur, cm_o, pe_o, tp_o = prepare_layer_inputs_unified(model, o_ids, o_msk)
            for l_i in range(target_layers[-1] + 1):
                h_cur = step_layer_unified(model, l_i, h_cur, cm_o, pe_o, tp_o)
                h_cur = torch.where(ob_m.unsqueeze(-1), h_cur, h_cur.new_zeros(()))
                if l_i in ora_targets_cpu:
                    ora_targets_cpu[l_i].append(gather_positions(h_cur, ora_pos[s:e]).half().cpu())
            del o_ids, o_msk, ob_m, h_cur, cm_o, pe_o, tp_o
        H_oracle_layers: Dict[int, torch.Tensor] = {l: torch.cat(chunks, dim=0) for l, chunks in ora_targets_cpu.items()}
        del ora_targets_cpu, ora_seqs, ora_pos
        if is_large:
            torch.cuda.empty_cache()

        # Calibration & contrastive negatives (50/50 real/fictional + generic smoltalk)
        cal_sel = cal_texts[:40]
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        cal_enc = tokenizer(cal_sel, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
        cal_pos = [[max(0, min(L - 1, int(k * L / 5))) for k in range(1, 5)] for L in cal_lens]
        tokenizer.padding_side = prev_side

        generic_smol = _extract_generic_neg_prompts_from_smoltalk(cal_texts[40:], tokenizer, max_n=12)
        generic_answers = batched_greedy_generate(model, tokenizer, generic_smol, device, batch_size=gen_bs, max_new_tokens=10)
        generic_fact = _self_generated_generic_qa_negatives(model, tokenizer, device, max_n=20)
        auto = _auto_negative_prompts(model, tokenizer, train_items, device, max_n=76)
        negatives = list(zip(generic_smol, generic_answers)) + generic_fact + auto
        ext_stats = {
            **ext_stats,
            "n_generic_smol": len(generic_smol),
            "n_generic_fact": len(generic_fact),
            "n_auto_negatives": len(auto),
        }
        print(f"  [Oracle SFT data] {ext_stats}", flush=True)

        neg_seqs, neg_pos = [], []
        for p_str, gen_str in negatives:
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            if gen_str:
                g_ids = tokenizer.encode(gen_str, add_special_tokens=False) or [int(tokenizer.eos_token_id)]
                g_ids = g_ids[:10]
                neg_seqs.append(p_ids + g_ids)
                neg_pos.append(list(range(len(p_ids) - 1, len(p_ids) - 1 + len(g_ids))))
            else:
                neg_seqs.append(p_ids)
                neg_pos.append([len(p_ids) - 1])
        pools = [(len(generic_smol), 0.10), (len(generic_fact), 0.20), (len(auto), 0.70)]
        active_pools = [(c, pw) for c, pw in pools if c > 0]
        pw_sum = sum(pw for _, pw in active_pools) or 1.0
        query_weights = [(pw / pw_sum) / c for c, pw in active_pools for _ in range(c)]
        neg_w_list = []
        for w, pos in zip(query_weights, neg_pos):
            tok_w = [8.0 if j == 0 else 1.0 for j in range(len(pos))]
            s_w = sum(tok_w)
            neg_w_list.extend([w * (tw / s_w) for tw in tok_w])
        negative_weights = torch.tensor(neg_w_list, dtype=torch.float32, device=device)

        max_nl = max(len(s) for s in neg_seqs)
        neg_ids = torch.full((len(neg_seqs), max_nl), pad_id, dtype=torch.long, device=device)
        neg_mask = torch.zeros((len(neg_seqs), max_nl), dtype=torch.long, device=device)
        for i, s in enumerate(neg_seqs):
            neg_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            neg_mask[i, : len(s)] = 1

        stu_mask_bool = stu_mask.bool()
        cal_mask_bool = cal_enc.attention_mask.bool()
        neg_mask_bool = neg_mask.bool()

        def _entry_state(ids, mask):
            m_b = mask.bool()
            h0, cm0, pe0, tp0 = prepare_layer_inputs_unified(model, ids, mask)
            h_ent = _chunked_step_range(model, 0, target_layers[0], h0, cm0, pe0, tp0, chunk_bs=fwd_bs, mask_bool=m_b)
            return h_ent, cm0, pe0, tp0

        H_cal, cm_cal, pe_cal, tp_cal = _entry_state(cal_enc.input_ids, cal_enc.attention_mask)
        H_neg, cm_neg, pe_neg, tp_neg = _entry_state(neg_ids, neg_mask)
        H_stu, cm_stu, pe_stu, tp_stu = _entry_state(stu_ids, stu_mask)

        # Final-layer base probabilities for L_last readout KL
        def _base_probs(h_ent, cm0, pe0, tp0, pos_l, m_b):
            h_fin = _chunked_step_range(model, target_layers[0], n_layers, h_ent, cm0, pe0, tp0, chunk_bs=fwd_bs, mask_bool=m_b)
            pts = gather_positions(h_fin, pos_l)
            chunks = []
            for s in range(0, pts.shape[0], 32):
                e = min(pts.shape[0], s + 32)
                chunks.append(F.softmax(lm_head(lm_norm(pts[s:e])).float(), dim=-1).half().cpu())
            del h_fin, pts
            return torch.cat(chunks, dim=0)

        prob_dev = "cpu" if is_large else device
        p_cal_store = _base_probs(H_cal, cm_cal, pe_cal, tp_cal, cal_pos, cal_mask_bool).to(prob_dev)
        p_neg_store = _base_probs(H_neg, cm_neg, pe_neg, tp_neg, neg_pos, neg_mask_bool).to(prob_dev)
        if is_large:
            torch.cuda.empty_cache()

    lr_b_hid = 4.6e-3 * ((4096.0 / float(d_model)) ** 0.25)
    lr_b_ce = lr_b_ce_base * ((4096.0 / float(d_model)) ** 0.25)
    hid_scale = float(d_model) / float(hid_scale_div)
    m_cal = max(sum(len(p) for p in cal_pos), 1)
    opt_chunk = 2 if is_large else 8
    kl_opt_chunk = 4 if is_large else 10
    last_layer = target_layers[-1]
    stu_boundary_pos = [[p[0]] for p in stu_pos]
    neg_svd_pos = [[max(0, p[0] - 1), p[0]] for p in neg_pos]

    layer_logs = []
    for idx_sched, l_idx in enumerate(target_layers):
        H_stu_in = H_stu.detach()
        H_cal_in = H_cal.detach()
        H_neg_in = H_neg.detach()
        is_last = (l_idx == last_layer)

        with torch.no_grad():
            mgr.freeze_all()
            mgr.set_all_active(False)
            spaces = ("attn_in", "mixer_out", "mlp_in", "down_proj")
            hooks = [(sp, mgr.rep_module_for_space(l_idx, sp)) for sp in spaces]
            cal_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp in spaces}
            neg_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp in spaces}
            stu_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp in spaces}

            def _capture_acts(h_b, cm_b, pe_b, tp_b, pos_or_mask, is_pos: bool, scale_w: float, dest: Dict[str, List[torch.Tensor]]):
                nb = h_b.shape[0]
                for s in range(0, nb, fwd_bs):
                    e = min(nb, s + fwd_bs)
                    sq_len, b_cur = h_b.shape[1], e - s
                    def _mk(sp_n: str):
                        def hk(m, inp, out):
                            if is_pos:
                                x_3d = inp[0].detach().reshape(b_cur, sq_len, -1)
                                x_g = gather_positions(x_3d, pos_or_mask[s:e]).float()
                            else:
                                mb_flat = pos_or_mask[s:e].reshape(-1)
                                x_g = inp[0].detach().reshape(-1, inp[0].shape[-1])[mb_flat].float()
                            if x_g.shape[0] > 260:
                                x_g = x_g[:: max(1, x_g.shape[0] // 260)][:260]
                            dest[sp_n].append((x_g * scale_w).cpu())
                        return hk
                    live = [mod.register_forward_hook(_mk(sp)) for sp, mod in hooks]
                    _ = step_layer_unified(model, l_idx, h_b[s:e], slice_cm_map(cm_b, s, e, nb), slice_pe(pe_b, s, e, nb), tp_b[s:e])
                    for hr in live:
                        hr.remove()

            # Intermediate layers project out BOTH smol-smoltalk (1.0x) and diverse negative prompts (5.0x);
            # final readout layer projects out smol-smoltalk only so L_neg_kl can actively suppress residual bleed.
            _capture_acts(H_cal_in, cm_cal, pe_cal, tp_cal, cal_mask_bool, False, 1.0, cal_by_sp)
            if (not is_last) or vnull_neg_last:
                svd_w = neg_svd_weight if not is_last else min(neg_svd_weight, 6.0)
                _capture_acts(H_neg_in, cm_neg, pe_neg, tp_neg, neg_svd_pos, True, svd_w, neg_by_sp)
            _capture_acts(H_stu_in, cm_stu, pe_stu, tp_stu, stu_boundary_pos, True, 1.0, stu_by_sp)

            v_by_sp, c_by_sp, stu_acts = {}, {}, {}
            for sp in spaces:
                x_cal_cat = torch.cat(cal_by_sp[sp], dim=0)
                x_neg_cat = torch.cat(neg_by_sp[sp], dim=0) if neg_by_sp[sp] else x_cal_cat.new_zeros((0, x_cal_cat.shape[1]))
                max_cal_rows = max(192, 420 - x_neg_cat.shape[0]) if x_neg_cat.shape[0] > 0 else 420
                if x_cal_cat.shape[0] > max_cal_rows:
                    x_cal_cat = x_cal_cat[:: max(1, x_cal_cat.shape[0] // max_cal_rows)][:max_cal_rows]
                x_all = torch.cat([x_cal_cat, x_neg_cat], dim=0) if x_neg_cat.shape[0] > 0 else x_cal_cat
                x_gpu = x_all.to(device=device, dtype=torch.float32)
                x_tilde = x_gpu / math.sqrt(max(x_gpu.shape[0], 1))
                mean_var = max(float((x_tilde * x_tilde).sum().item()) / float(max(x_tilde.shape[1], 1)), 1e-8)
                q_k = min(n_null_rank, x_tilde.shape[0] - 2, x_tilde.shape[1] - 2)
                _, sv, v_mat = safe_svd_lowrank(x_tilde, q=max(8, q_k), niter=2)
                norm_eig = (sv * sv) / mean_var
                v_by_sp[sp] = v_mat.half().detach()
                c_by_sp[sp] = (1.0 - torch.rsqrt(1.0 + alpha_null * norm_eig)).float().detach()
                stu_acts[sp] = torch.cat(stu_by_sp[sp], dim=0)
                del x_cal_cat, x_neg_cat, x_all, x_gpu, x_tilde, sv, v_mat, norm_eig
            cal_by_sp.clear()
            neg_by_sp.clear()
            stu_by_sp.clear()

            for idx_m, ((li, m_name), (_, _, sp)) in enumerate(mgr.mod_loc.items()):
                if li == l_idx:
                    if stu_acts[sp].shape[0] > r + 2:
                        _init_svd_null_lora(
                            mgr.wrapped[(li, m_name)], v_by_sp[sp], c_by_sp[sp], stu_acts[sp], seed_val=4200 * l_idx + idx_m
                        )
                    else:
                        mgr.wrapped[(li, m_name)].set_precond_and_init(v_by_sp[sp], c_by_sp[sp], seed_val=4200 * l_idx + idx_m)
            del v_by_sp, c_by_sp, stu_acts

            # Base layer outputs (with prior layers' LoRA active, current layer LoRA inactive)
            def _layer_base_pts(hb, cmb, peb, tpb, pos_l, mb):
                ho = _chunked_step_range(model, l_idx, l_idx + 1, hb, cmb, peb, tpb, fwd_bs, mask_bool=mb)
                return gather_positions(ho, pos_l).float().detach()
            H_cal_base = _layer_base_pts(H_cal_in, cm_cal, pe_cal, tp_cal, cal_pos, cal_mask_bool)
            H_neg_base = _layer_base_pts(H_neg_in, cm_neg, pe_neg, tp_neg, neg_pos, neg_mask_bool)
            H_ora_tgt = H_oracle_layers[l_idx].to(device=device, dtype=torch.float32)
            if is_last:
                mgr.set_all_active(True)
                mgr.freeze_all()
                if l_idx < n_layers - 1:
                    skip_stu = compute_skip_residual(model, l_idx, n_layers, H_stu_in, cm_stu, pe_stu, tp_stu, stu_pos, fwd_bs, mask_bool=stu_mask_bool)
                    skip_cal = compute_skip_residual(model, l_idx, n_layers, H_cal_in, cm_cal, pe_cal, tp_cal, cal_pos, fwd_bs, mask_bool=cal_mask_bool)
                    skip_neg = compute_skip_residual(model, l_idx, n_layers, H_neg_in, cm_neg, pe_neg, tp_neg, neg_pos, fwd_bs, mask_bool=neg_mask_bool)
                else:
                    skip_stu = skip_cal = skip_neg = None
            if is_large:
                torch.cuda.empty_cache()

        mgr.activate_for_layer(l_idx)
        lr_b = lr_b_ce if is_last else lr_b_hid
        opt_groups, params_all = [], []
        for (li, _), w in mgr.wrapped.items():
            if li == l_idx:
                lr_a = lr_b * 0.40 * math.sqrt(960.0 / float(max(w.in_features, 1)))
                opt_groups.append({"params": [w.lora_A], "lr": lr_a, "weight_decay": 1e-3})
                opt_groups.append({"params": [w.lora_B], "lr": lr_b, "weight_decay": 2e-3})
                params_all.extend([w.lora_A, w.lora_B])
        opt = torch.optim.AdamW(opt_groups)

        n_steps = steps_last if is_last else steps_inter
        last_task = last_raw = last_cal = last_neg = 0.0
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)

            # Term 1: L_task (Oracle hidden alignment for intermediate layers; CE+Hid readout for final layer)
            task_acc = raw_acc = 0.0
            tok_off = 0
            st_bs = (1 if is_large else 6) if is_last else opt_chunk
            for s0 in range(0, H_stu_in.shape[0], st_bs):
                s1 = min(H_stu_in.shape[0], s0 + st_bs)
                cnt = sum(len(p) for p in stu_pos[s0:s1])
                t0_i, t1_i = tok_off, tok_off + cnt
                tok_off = t1_i
                with torch.enable_grad():
                    out_s = step_layer_unified(model, l_idx, H_stu_in[s0:s1], slice_cm_map(cm_stu, s0, s1, H_stu_in.shape[0]), slice_pe(pe_stu, s0, s1, H_stu_in.shape[0]), tp_stu[s0:s1])
                    pts_s = gather_positions(out_s, stu_pos[s0:s1])
                    pred = pts_s.float()
                    tgt = H_ora_tgt[t0_i:t1_i]
                    w_hid = stu_hid_w[t0_i:t1_i]
                    rel_l2 = (pred - tgt).square().sum(dim=-1) / tgt.square().sum(dim=-1).clamp_min(1.0)
                    cos_d = 1.0 - F.cosine_similarity(pred, tgt, dim=-1)
                    l_hid_s = ((0.75 * hid_scale * rel_l2 + 1.5 * cos_d) * w_hid).sum()
                    if not is_last:
                        l_task = l_hid_s
                        raw_acc += float(((0.75 * rel_l2 + 1.5 * cos_d) * w_hid).sum().item())
                    else:
                        pts_logit = pts_s + skip_stu[t0_i:t1_i] if skip_stu is not None else pts_s
                        logits_s = lm_head(lm_norm(pts_logit)).float()
                        w_ce = stu_ce_w[t0_i:t1_i]
                        l_ce = (F.cross_entropy(logits_s, tgt_tok_ids[t0_i:t1_i], reduction="none") * w_ce).sum()
                        l_task = last_ce_w * l_ce + last_hid_w * l_hid_s
                        raw_acc += float(l_ce.item())
                    l_task.backward()
                    task_acc += float(l_task.item())
                del out_s, pts_s, l_task
            last_task, last_raw = task_acc, raw_acc

            # Term 2 & 4: Calibration preservation + Frobenius Reg
            cal_off = 0
            cal_acc = 0.0
            for cs0 in range(0, H_cal_in.shape[0], kl_opt_chunk):
                cs1 = min(H_cal_in.shape[0], cs0 + kl_opt_chunk)
                cnt = sum(len(p) for p in cal_pos[cs0:cs1])
                ct0, ct1 = cal_off, cal_off + cnt
                cal_off = ct1
                with torch.enable_grad():
                    out_c = step_layer_unified(model, l_idx, H_cal_in[cs0:cs1], slice_cm_map(cm_cal, cs0, cs1, H_cal_in.shape[0]), slice_pe(pe_cal, cs0, cs1, H_cal_in.shape[0]), tp_cal[cs0:cs1])
                    pts_c = gather_positions(out_c, cal_pos[cs0:cs1])
                    cb = H_cal_base[ct0:ct1]
                    pred_c = pts_c.float()
                    rel_c = (pred_c - cb).square().sum(dim=-1) / cb.square().sum(dim=-1).clamp_min(1.0)
                    cos_c = 1.0 - F.cosine_similarity(pred_c, cb, dim=-1)
                    l_cal_hid = (0.75 * hid_scale * rel_c + 1.5 * cos_c).sum() / float(m_cal)
                    if not is_last:
                        l_cal = l_cal_hid
                        loss_c = lambda_cal_hid * l_cal
                    else:
                        pts_c_lg = pts_c + skip_cal[ct0:ct1] if skip_cal is not None else pts_c
                        lp_c = F.log_softmax(lm_head(lm_norm(pts_c_lg)).float(), dim=-1)
                        pc_sl = p_cal_store[ct0:ct1].to(device=device, dtype=torch.float32)
                        l_cal = (pc_sl * (pc_sl.clamp(min=1e-12).log() - lp_c)).sum() / float(m_cal)
                        loss_c = lambda_cal_kl * l_cal + lambda_cal_hid * l_cal_hid
                    if cs0 == 0:
                        loss_c = loss_c + lambda_reg * mgr.get_layer_frob_reg(l_idx)
                    loss_c.backward()
                    cal_acc += float(l_cal.item())
                del out_c, pts_c, l_cal, loss_c
            last_cal = cal_acc

            # Term 3: Negative / anti-bleed preservation
            neg_off = 0
            neg_acc = 0.0
            for ns0 in range(0, H_neg_in.shape[0], kl_opt_chunk):
                ns1 = min(H_neg_in.shape[0], ns0 + kl_opt_chunk)
                cnt = sum(len(p) for p in neg_pos[ns0:ns1])
                nt0, nt1 = neg_off, neg_off + cnt
                neg_off = nt1
                with torch.enable_grad():
                    out_n = step_layer_unified(model, l_idx, H_neg_in[ns0:ns1], slice_cm_map(cm_neg, ns0, ns1, H_neg_in.shape[0]), slice_pe(pe_neg, ns0, ns1, H_neg_in.shape[0]), tp_neg[ns0:ns1])
                    pts_n = gather_positions(out_n, neg_pos[ns0:ns1])
                    nb = H_neg_base[nt0:nt1]
                    pred_n = pts_n.float()
                    rel_n = (pred_n - nb).square().sum(dim=-1) / nb.square().sum(dim=-1).clamp_min(1.0)
                    cos_n = 1.0 - F.cosine_similarity(pred_n, nb, dim=-1)
                    per_tok_hid = 0.75 * hid_scale * rel_n + 1.5 * cos_n
                    l_neg_hid = (per_tok_hid * negative_weights[nt0:nt1]).sum()
                    if not is_last:
                        l_neg = l_neg_hid
                        (lambda_neg_hid * l_neg).backward()
                    else:
                        pts_n_lg = pts_n + skip_neg[nt0:nt1] if skip_neg is not None else pts_n
                        lp_n = F.log_softmax(lm_head(lm_norm(pts_n_lg)).float(), dim=-1)
                        pn_sl = p_neg_store[nt0:nt1].to(device=device, dtype=torch.float32)
                        log_pn = pn_sl.clamp(min=1e-12).log()
                        fwd_tok = (pn_sl * (log_pn - lp_n)).sum(dim=-1)
                        if neg_rev_w > 0.0:
                            rev_tok = (lp_n.exp() * (lp_n - log_pn)).sum(dim=-1)
                            per_tok = (1.0 - neg_rev_w) * fwd_tok + neg_rev_w * rev_tok
                        else:
                            per_tok = fwd_tok
                        l_neg = (per_tok * negative_weights[nt0:nt1]).sum()
                        (lambda_neg_kl * l_neg + last_neg_hid_w * l_neg_hid).backward()
                    neg_acc += float(l_neg.item())
                del out_n, pts_n, l_neg
            last_neg = neg_acc

            torch.nn.utils.clip_grad_norm_(params_all, 1.0)
            opt.step()
            if is_last and step >= 14 and last_raw < 0.08 and last_neg < 0.008:
                break

        mgr.merge_and_freeze_layer(l_idx)
        del opt, H_cal_base, H_neg_base, H_ora_tgt
        if is_last:
            del skip_stu, skip_cal, skip_neg
        layer_logs.append({
            "layer": l_idx,
            "mode": "readout_ce" if is_last else "oracle_hid",
            "task_loss": round(last_task, 4),
            "raw_task": round(last_raw, 4),
            "cal": round(last_cal, 5),
            "neg": round(last_neg, 5),
        })
        print(f"  [Layer {l_idx}] {layer_logs[-1]}", flush=True)

        if idx_sched + 1 < len(target_layers):
            next_l = target_layers[idx_sched + 1]
            with torch.no_grad():
                H_stu = _chunked_step_range(model, l_idx, next_l, H_stu_in, cm_stu, pe_stu, tp_stu, fwd_bs, mask_bool=stu_mask_bool)
                H_cal = _chunked_step_range(model, l_idx, next_l, H_cal_in, cm_cal, pe_cal, tp_cal, fwd_bs, mask_bool=cal_mask_bool)
                H_neg = _chunked_step_range(model, l_idx, next_l, H_neg_in, cm_neg, pe_neg, tp_neg, fwd_bs, mask_bool=neg_mask_bool)
        del H_stu_in, H_cal_in, H_neg_in
        if is_large:
            torch.cuda.empty_cache()

    mgr.freeze_all()
    mgr.set_all_active(True)
    meta_out = {
        "method": "OracleDistill_LayerMatched_O1_SFT",
        "target_layers": target_layers,
        "loss_terms": 4,
        "extraction": ext_stats,
        "layer_logs": layer_logs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if save_sft_cache:
        weights = {k: (w.lora_A.detach().cpu(), w.lora_B.detach().cpu()) for k, w in mgr.wrapped.items()}
        digest = hashlib.sha256()
        for key in sorted(weights):
            digest.update(str(key).encode())
            for factor in weights[key]:
                digest.update(factor.contiguous().numpy().tobytes())
        meta_out.update({"adapter_sha256": digest.hexdigest(), "checkpoint": ckpt_file.name, "extraction_version": ORACLE_EXTRACTION_VERSION})
        tmp = ckpt_file.with_suffix(".tmp")
        torch.save({"weights": weights, "meta": meta_out}, tmp)
        tmp.replace(ckpt_file)
    return mgr, meta_out
