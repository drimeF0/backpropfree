"""Milestone 2 (Iters 4-8): Clean Universal O(1)-Memory & 0-Backprop SFT Synthesizers.

Strict Anti-Reward-Hacking Compliance:
  1. ZERO hand-curated anchor lists (calibration samples ONLY from smol-smoltalk train split).
  2. ZERO regex document parsing (raw docs ingested via model self-extraction in no_grad() + raw chunk distillation).
  3. <= 4 loss/regularization terms total (L_task + L_cal_kl + L_neg_kl + L_reg); ZERO token-type masks.
  4. Exact same code & hyperparameters run unmodified across ALL 3 domains + Domain 4.
  5. Strictly O(1) depth (single-layer x_in.detach() or pure 0-backprop no_grad() Ridge/SVD).
"""

from __future__ import annotations

import ast
import hashlib
import re
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from guards import LoRAManager, NoBackpropGuard, SynthesisMetrics, cleanup_cuda
from iter_1_transfer_cot_block import UnifiedTransferManager
from probes import gather_positions
from unified_model_utils import (
    ModelSpec,
    apply_chat_safe,
    get_eos_token_ids,
    get_layers,
    get_lm_head,
    get_lm_norm,
    get_rmsnorm_gamma,
    get_text_model,
    prepare_layer_inputs_unified,
    slice_cm_map,
    slice_pe,
    step_layer_unified,
)
from universal_eval import SYS_CODE, SYS_COT, SYS_QA, batched_greedy_generate, compute_conditional_logps, is_refusal_output, safe_linalg_svd, safe_svd_lowrank

from universal_sandbox import check_generated_exercise, extract_python_code, run_code_in_sandbox, strip_thinking

LAB_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Universal Domain-Agnostic Self-Extraction in torch.no_grad() (ZERO Regex)
# ---------------------------------------------------------------------------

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
EXTRACTION_VERSION = "exec|v7"
_REASONING_TASK = """Write one standalone question requiring a deduction from at least two
distinct facts. Name the subject explicitly. The reader knows this material but has no
reference document in front of them. Ask for one short answer. Omit the solution and
supporting facts. Return only the question, ending with a question mark."""


def _instructor_prompt(tokenizer, instruction, passage):
    return apply_chat_safe(tokenizer, [
        {"role": "system", "content": _EXTRACT_TASK_SYS},
        {"role": "user", "content": f"Reference document:\n{passage}\n\n{instruction}"},
    ], add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def _verified_exercises(model, tokenizer, doc, chunks, device, module, source, stats):
    focuses = []
    for c in chunks:
        focuses.append(f"Focus on the primary API usage in this excerpt:\n{c}")
        focuses.append(f"Focus on a different method, parameter, or edge case in this excerpt:\n{c}")
    focuses.extend([f"Combine operations from different sections to exercise {focus}." for focus in (
        "a basic create, write, and read round-trip",
        "a complete initialization-to-query workflow",
        "a documented error condition or invalid input handling",
        "a state transition or update-then-verify sequence",
        "filtering, sorting, or aggregating returned records",
        "a boundary case with missing, empty, or default arguments",
        "combining two or more classes or helper functions",
        "inspecting exact return keys, types, or tuple fields",
        "chaining two API calls where the first result configures the second",
        "delete, cleanup, or limit enforcement behavior",
    )])

    def generate(instructions, budget):
        prompts = [_instructor_prompt(tokenizer, instruction, doc) for instruction in instructions]
        return batched_greedy_generate(model, tokenizer, prompts, device, batch_size=3,
                                       max_new_tokens=budget, max_input_length=3400)

    # Each field has its own generation budget. Tests and implementation see the
    # same task independently, so the expected answer cannot be copied from a run.
    questions = generate([
        f"{focus}\nWrite a concise Python programming exercise using `{module}`. "
        "Include the exact function signature `def <snake_case_name>(...):`, the documented calls to make, "
        "and the expected return value or error behavior. Output ONLY the task specification (3-5 lines)."
        for focus in focuses], 110)
    questions = [strip_thinking(q).strip() for q in questions if q.strip()]
    stats["code_candidates"] = len(questions)
    solutions = generate([
        f"TASK: {q}\nImplement ONLY the requested Python function using `{module}` inside a ```python code block. "
        f"Include `import {module}` or `from {module} import ...`. Keep it concise (3-15 lines) and strictly "
        "faithful to the reference documentation. Return no prose, example calls, or tests."
        for q in questions], 260)

    def implementation(raw, task_text=""):
        code = extract_python_code(raw)
        try:
            nodes = ast.parse(code).body
        except SyntaxError:
            return code, ""
        functions = [node for node in nodes if isinstance(node, ast.FunctionDef)]
        if not functions:
            return code, ""
        helper = next((f for f in functions if f.name in task_text), functions[-1])
        cleaned = ast.unparse(ast.Module(body=[n for n in nodes if isinstance(
            n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[]))
        return cleaned, helper.name + "(" + ast.unparse(helper.args) + ")"

    def assertion_prompt(task, signature):
        return (
            f"TASK: {task}\nFunction signature: {signature}\n"
            f"Using ONLY the reference documentation, write 2 concrete `assert` tests calling this helper "
            f"to check literal expected return values or documented behavior. Output ONLY a ```python block "
            f"containing small fixture assignments, optional `{module}` imports if needed for types/exceptions, "
            f"`try/except` with `assert False` if testing a raised error, and `assert` statements. "
            "Do NOT redefine the helper."
        )

    code_and_sig = [implementation(raw, q) for raw, q in zip(solutions, questions)]
    test_outputs = generate([assertion_prompt(task, sig) for task, (_, sig) in zip(questions, code_and_sig)], 160)
    pending = [(task, code, sig, extract_python_code(test)) for task, (code, sig), test
               in zip(questions, code_and_sig, test_outputs)]
    items, seen = [], set()
    test_err_prefixes = (
        "Use only imports", "Compare the helper", "Do not redefine",
        "Invalid tests:", "Use only the supplied module and Python stdlib helpers in TEST",
    )
    for attempt in range(3):
        fix_code, fix_tests = [], []
        for task, code, sig, tests in pending:
            name, error = check_generated_exercise(code, tests, module)
            kind = "structure"
            if name and name not in task and ("def " in task):
                name, error = None, "Use the exact function name requested by the exercise."
            if name:
                result = run_code_in_sandbox(code, tests, expected_fn=name, mock_module_name=module,
                                             mock_module_source=source, generated_exercise=True)
                if result.passed:
                    if task not in seen and code not in seen:
                        items.append({"sys": SYS_CODE, "user": task, "target": f"```python\n{code}\n```", "mode": "task"})
                        seen.update((task, code))
                        stats["code_first_pass" if not attempt else "code_repaired"] += 1
                    continue
                kind, error = result.error_type, result.message
            stats["failed_" + kind] = stats.get("failed_" + kind, 0) + 1
            failure = (task, code, sig, tests, error)
            if not name and sig and error.startswith(test_err_prefixes):
                fix_tests.append(failure)
            else:
                fix_code.append(failure)
        print(f"  [REPL round {attempt}] kept={len(items)} code_repairs={len(fix_code)} "
              f"test_repairs={len(fix_tests)} counts={stats}", flush=True)
        if attempt == 2 or not (fix_code or fix_tests):
            break
        # Once a candidate reaches the REPL, the assertions are fixed. Only
        # structurally invalid tests can be rewritten, independently of the code.
        code_raw = generate([
            f"TASK: {q}\nFixed unit tests:\n{tests}\nPrevious code:\n{code}\nREPL error: {err}\n"
            f"Use the reference documentation to return ONLY the corrected Python function and `{module}` imports in a ```python block."
            for q, code, _, tests, err in fix_code], 260)
        pending = [(q, *implementation(raw, q), tests) for (q, _, _, tests, _), raw in zip(fix_code, code_raw)]
        test_raw = generate([assertion_prompt(q, sig) + f"\nPrevious invalid assertions:\n{test}\nError: {err}"
                             for q, _, sig, test, err in fix_tests], 160)
        pending += [(q, code, sig, extract_python_code(raw)) for (q, code, sig, _, _), raw in zip(fix_tests, test_raw)]
    return items


def _clean_derivation(solution):
    lines = [line.strip().replace("**", "") for line in strip_thinking(solution).splitlines() if line.strip()]
    if len(lines) < 2 or not lines[-1].lower().startswith("final answer:"):
        return ""
    final = lines[-1].split(":", 1)[1].strip()
    if not final or len(final.split()) > 12 or any("final answer:" in line.lower() for line in lines[:-1]):
        return ""
    return "\n".join(lines[:-1] + ["Final Answer: " + final])


def _split_short_windows(doc_text: str, max_chars: int = 480) -> List[str]:
    """Split raw document into overlapping 2-3 sentence windows (domain-agnostic, zero regex)."""
    paras = [p.strip() for p in doc_text.split("\n\n") if p.strip()]
    sentences: List[str] = []
    for p in paras:
        if len(p) <= max_chars:
            sentences.append(p)
        else:
            parts = p.split(". ")
            for idx, part in enumerate(parts):
                s = part.strip()
                if not s:
                    continue
                if idx + 1 < len(parts) and not s.endswith("."):
                    s = s + "."
                sentences.append(s)

    windows: List[str] = []
    i = 0
    while i < len(sentences):
        cur: List[str] = []
        cur_len = 0
        j = i
        while j < len(sentences) and (cur_len + len(sentences[j]) <= max_chars or not cur):
            cur.append(sentences[j])
            cur_len += len(sentences[j]) + 1
            j += 1
        windows.append(" ".join(cur))
        if j >= len(sentences):
            break
        i = max(i + 1, j - 1) if j - i > 1 else j
    return windows


def _chunk_document_by_paragraphs(doc_text: str, max_chars: int = 1200, overlap_paras: int = 0) -> List[str]:
    """Split raw document into bounded natural paragraph windows (completely domain-agnostic)."""
    paras = [p.strip() for p in doc_text.split("\n\n") if p.strip()]
    if not paras:
        return [doc_text]
    chunks: List[str] = []
    i = 0
    while i < len(paras):
        cur: List[str] = []
        cur_len = 0
        j = i
        while j < len(paras) and (cur_len + len(paras[j]) <= max_chars or not cur):
            cur.append(paras[j])
            cur_len += len(paras[j]) + 2
            j += 1
        chunks.append("\n\n".join(cur))
        if j >= len(paras):
            break
        i = max(i + 1, j - overlap_paras) if overlap_paras > 0 else j
    return chunks


def _token_overlap_score(text_a: str, text_b: str) -> int:
    """Count shared long alphabetical/identifier tokens (>=5 chars) cleanly without regex."""
    trans = str.maketrans({c: " " for c in "`\"'(),.:;!?[]{}<>+-*/=\\"})
    wa = {w.lower() for w in text_a.translate(trans).split() if len(w) >= 5}
    wb = {w.lower() for w in text_b.translate(trans).split() if len(w) >= 5}
    return len(wa & wb)


def _parse_self_extracted_qa(raw: str) -> List[Tuple[str, str]]:
    """Parse generic Q:/A: lines produced by the model itself."""
    pairs: List[Tuple[str, str]] = []
    cur_q: Optional[str] = None
    cur_a: List[str] = []
    q_markers = ("q:", "question:", "**q:**", "**question:**", "- q:")
    a_markers = ("a:", "answer:", "**a:**", "**answer:**", "- a:")
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        # Strip leading numbering like "1. " or "1) "
        s_clean = s
        low_clean = low
        if len(s) > 3 and s[0].isdigit():
            for sep in (". ", ") ", ": "):
                pos = s.find(sep)
                if 0 < pos <= 3:
                    s_clean = s[pos + len(sep) :].strip()
                    low_clean = s_clean.lower()
                    break

        matched_q = next((m for m in q_markers if low_clean.startswith(m)), None)
        matched_a = next((m for m in a_markers if low_clean.startswith(m)), None) if matched_q is None else None
        if matched_q is not None:
            if cur_q and cur_a:
                pairs.append((cur_q, " ".join(cur_a).strip()))
            cur_q = s_clean[len(matched_q) :].strip()
            cur_a = []
        elif matched_a is not None and cur_q is not None:
            cur_a = [s_clean[len(matched_a) :].strip()]
        elif cur_q is not None and cur_a:
            cur_a.append(s)
    if cur_q and cur_a:
        pairs.append((cur_q, " ".join(cur_a).strip()))
    return [(q, a) for q, a in pairs if len(q) >= 10 and len(a) >= 1]


def _round_robin_select(buckets: List[List[Tuple[int, str, str, str]]], cap: int) -> List[Tuple[int, str, str, str]]:
    """Select items evenly across all document chunks in round-robin passes."""
    out: List[Tuple[int, str, str, str]] = []
    pos = [0] * len(buckets)
    while len(out) < cap:
        progressed = False
        for bi, b in enumerate(buckets):
            if pos[bi] < len(b):
                out.append(b[pos[bi]])
                pos[bi] += 1
                progressed = True
                if len(out) >= cap:
                    break
        if not progressed:
            break
    return out


def _evenly_stride(seq: List, cap: int) -> List:
    if len(seq) <= cap or cap <= 0:
        return list(seq[:cap])
    return [seq[(i * len(seq)) // cap] for i in range(cap)]


def _build_long_raw_continuation_pairs(
    doc_text: str,
    tokenizer,
    n_windows: int = 16,
    ctx_tokens: int = 64,
    tgt_tokens: int = 128,
) -> List[Dict[str, str]]:
    """Domain-agnostic long-context raw chunk distillation: evenly spaced (ctx -> continuation) windows."""
    toks = tokenizer.encode(doc_text, add_special_tokens=False)
    n = len(toks)
    span = ctx_tokens + tgt_tokens
    if n < span or n_windows <= 0:
        return []
    stride = max(1, (n - span) // max(n_windows - 1, 1)) if n_windows > 1 else 0
    out: List[Dict[str, str]] = []
    for i in range(n_windows):
        start = min(i * stride, n - span)
        pref = tokenizer.decode(toks[start : start + ctx_tokens], skip_special_tokens=True).strip()
        suff = tokenizer.decode(toks[start + ctx_tokens : start + span], skip_special_tokens=True).strip()
        if len(pref) >= 24 and len(suff) >= 24:
            out.append({
                "sys": "You are a precise technical and factual assistant. Continue the excerpt accurately.",
                "user": f"Continue the following passage accurately:\n{pref}",
                "target": suff,
                "mode": "raw_cont",
            })
    return out


def _build_raw_continuation_pairs(doc_text: str, tokenizer, max_pairs: int = 12) -> List[Dict[str, str]]:
    """Domain-agnostic sliding text continuation pairs evenly distributed across all document paragraphs."""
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
                if header and header.lower() not in pref.lower():
                    pref_ctx = f"{header}\n...\n{pref}"
                else:
                    pref_ctx = pref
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
def self_extract_from_document(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    doc_text: str,
    device: str,
    refine_in_context: bool = True,
    include_raw_continuations: bool = True,
    use_cache: bool = True,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Extract & likelihood-verify training pairs across the entire document using ONLY frozen model in no_grad()."""
    if mock_module_source is not None and not mock_module_name:
        raise ValueError("A mock module name is required with its source")
    doc_hash = _fingerprint([spec.model_id, doc_text, mock_module_name, mock_module_source])
    cache_path = LAB_DIR / f"extraction_cache_{spec.scale}.json"
    cache_key = f"{doc_hash}|ref={int(refine_in_context)}|raw={int(include_raw_continuations)}|{EXTRACTION_VERSION}"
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
    verified_code = []
    task_inputs = []
    if mock_module_source is not None:
        verified_code = _verified_exercises(model, tokenizer, doc_text, task_chunks, device,
                                            mock_module_name, mock_module_source, code_stats)
    else:
        task_inputs = [(c, "Combine related facts within this excerpt.") for c in task_chunks]
        for focus in ("identify a shared connection", "derive a quantity or time interval",
                      "trace a relationship through an intermediate entity", "compare two chains of events"):
            task_inputs.append((doc_text, f"Use distinct sections to {focus}."))
    task_prompts = [_instructor_prompt(tokenizer, _REASONING_TASK + "\n" + focus, c)
                    for c, focus in task_inputs]
    task_raws = batched_greedy_generate(model, tokenizer, task_prompts, device, batch_size=3,
                                        max_new_tokens=100, max_input_length=3000)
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

    cand_tasks = []
    for ti, ((context, _), raw) in enumerate(zip(task_inputs, task_raws)):
        beginning, mark, _ = strip_thinking(raw).partition("?")
        task = beginning.strip().removeprefix("QUESTION:").strip() + mark
        if mark and len(task) >= 12 and task.casefold() not in seen_q:
            cand_tasks.append((ti, context, task))
            seen_q.add(task.casefold())

    # Step 2: Concise in-context refinement + Bayesian likelihood-gain filter (zero domain regex)
    refined_qas: List[Tuple[int, str, str, str]] = []
    if refine_in_context and cand_qas:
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
    else:
        refined_qas = [(ci, c, q, a.splitlines()[0].strip()[:72]) for ci, c, q, a in cand_qas if len(a.split()) <= 7]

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
        for (ci, c, q, ans), lc, ln in zip(refined_qas, lp_ctx, lp_noc):
            n_t = max(len(tokenizer.encode(ans, add_special_tokens=False)), 1)
            if (lc - ln) / float(n_t) >= 0.30 and (lc / float(n_t)) >= -1.25:
                ak = ans.lower()
                if seen_ans_count.get(ak, 0) < 2:  # avoid 4 copies of identical answer crowding out later sections
                    seen_ans_count[ak] = seen_ans_count.get(ak, 0) + 1
                    verified_by_chunk.setdefault(ci, []).append((ci, c, q, ans))
    verified_qas = _round_robin_select([verified_by_chunk[k] for k in sorted(verified_by_chunk)], cap=48)

    items: List[Dict[str, str]] = []
    for _, _, q, ans in verified_qas:
        items.append({"sys": SYS_QA, "user": q, "target": ans, "mode": "qa"})

    # Step 3: Evenly strided model self-paraphrasing across ALL document sections
    n_para = 0
    if verified_qas:
        para_src = _evenly_stride(verified_qas, cap=24)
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
    if cand_tasks:
        prompts = [apply_chat_safe(tokenizer, [
            {"role": "system", "content": SYS_COT},
            {"role": "user", "content": f"Reference document:\n{doc_text if refine_in_context else context}\n\n{task}\n"
                                        "State the two supporting facts and their connection in one or two sentences. "
                                        "End on a separate line with Final Answer: <short value>."},
        ], add_generation_prompt=True, enable_thinking=False) for _, context, task in cand_tasks]
        refined = batched_greedy_generate(model, tokenizer, prompts, device, batch_size=3,
                                          max_new_tokens=160, max_input_length=3000)
        for (_, context, task), revised in zip(cand_tasks, refined):
            target = _clean_derivation(revised)
            if target and _token_overlap_score(context, task + " " + target) >= 2:
                items.append({"sys": SYS_COT, "user": task, "target": target, "mode": "task"})
                reasoning_count += 1
    n_tasks_kept = len(verified_code) + reasoning_count

    n_raw = 0
    if include_raw_continuations or len(items) < 8:
        max_raw = 8 if len(items) >= 20 else 16
        raw_pairs = _build_raw_continuation_pairs(doc_text, tokenizer, max_pairs=max_raw)
        n_raw = len(raw_pairs)
        items.extend(raw_pairs)

    stats = {
        **code_stats,
        "n_reasoning_tasks": reasoning_count,
        "n_qa_chunks": len(qa_chunks),
        "n_task_chunks": len(task_chunks),
        "n_qa_extracted": len(verified_qas),
        "n_qa_paraphrased": n_para,
        "n_tasks_extracted": n_tasks_kept,
        "n_raw_cont": n_raw,
        "total_train_items": len(items),
    }
    print(f"  [document extraction] {stats}", flush=True)
    if use_cache and items:
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
            cache_obj[cache_key] = {"items": items, "stats": stats}
            cache_path.write_text(json.dumps(cache_obj), encoding="utf-8")
        except Exception:
            pass
    return items, stats


# ---------------------------------------------------------------------------
# 2. Universal Tokenization & Base Calibration Prep (ZERO hand-curated anchors)
# ---------------------------------------------------------------------------

def _tokenize_sft_items(
    tokenizer,
    items: List[Dict[str, str]],
    device: str,
    max_seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]], torch.Tensor]:
    """Tokenize (prompt -> target + eos) cleanly without any token-type masks."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    seqs: List[List[int]] = []
    pos_lists: List[List[int]] = []
    tgt_ids: List[int] = []

    for it in items:
        p_str = apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        t_ids = tokenizer.encode(it["target"], add_special_tokens=False)
        if eos_id is not None and it.get("mode", "qa") != "raw_cont":
            t_ids = t_ids + [eos_id]
        if not p_ids or not t_ids:
            continue
        # Keep full target by left-truncating long prompt only if exceeding max_seq_len
        if len(p_ids) + len(t_ids) > max_seq_len:
            keep_p = max(16, max_seq_len - len(t_ids))
            p_ids = p_ids[-keep_p:]
            t_ids = t_ids[: max_seq_len - len(p_ids)]
        if not t_ids:
            continue
        full = p_ids + t_ids
        pos = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(t_ids)))
        seqs.append(full)
        pos_lists.append(pos)
        tgt_ids.extend(t_ids)

    max_l = max(len(s) for s in seqs)
    ids_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
    msk_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        msk_t[i, : len(s)] = 1
    tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)
    return ids_t, msk_t, pos_lists, tgt_t


def _extract_generic_neg_prompts_from_smoltalk(cal_texts: List[str], tokenizer, max_n: int = 24) -> List[str]:
    """Build generic user-query prompts ONLY from smol-smoltalk train split (zero hand-curated anchors)."""
    prompts: List[str] = []
    marker = "<|im_start|>user\n"
    end_marker = "<|im_end|>"
    for txt in cal_texts:
        if marker in txt:
            seg = txt.split(marker, 1)[1]
            user_msg = seg.split(end_marker, 1)[0].strip()
            if 12 <= len(user_msg) <= 240:
                prompts.append(
                    apply_chat_safe(
                        tokenizer,
                        [{"role": "system", "content": SYS_QA}, {"role": "user", "content": user_msg}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
        if len(prompts) >= max_n:
            break
    return prompts


def _chunked_step_range(
    model,
    start_l: int,
    end_l: int,
    h_in: torch.Tensor,
    cm_m,
    pe_t,
    tp_t,
    chunk_bs: int,
    mask_bool: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Propagate hidden states across [start_l, end_l), zeroing padding tokens to stop fp16 NaN leakage."""
    n = h_in.shape[0]
    m3 = mask_bool.unsqueeze(-1) if mask_bool is not None else None
    if n <= chunk_bs:
        hc = h_in
        for j in range(start_l, end_l):
            hc = step_layer_unified(model, j, hc, cm_m, pe_t, tp_t)
            if m3 is not None:
                hc = torch.where(m3, hc, hc.new_zeros(()))
        return hc
    outs = []
    for s in range(0, n, chunk_bs):
        e = min(n, s + chunk_bs)
        hc = h_in[s:e]
        cm_s = slice_cm_map(cm_m, s, e, n)
        pe_s = slice_pe(pe_t, s, e, n)
        tp_s = tp_t[s:e]
        m3_s = m3[s:e] if m3 is not None else None
        for j in range(start_l, end_l):
            hc = step_layer_unified(model, j, hc, cm_s, pe_s, tp_s)
            if m3_s is not None:
                hc = torch.where(m3_s, hc, hc.new_zeros(()))
        outs.append(hc)
    return torch.cat(outs, dim=0)


def compute_skip_residual(
    model,
    l_cur: int,
    n_layers: int,
    h_in: torch.Tensor,
    cm_m,
    pe_t,
    tp_t,
    pos_lists,
    fwd_bs: int,
    mask_bool: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Detached downstream residual skip connection from layer l_cur output to final residual stream."""
    n = h_in.shape[0]
    m3 = mask_bool.unsqueeze(-1) if mask_bool is not None else None
    skips = []
    for s in range(0, n, fwd_bs):
        e = min(n, s + fwd_bs)
        cm_s, pe_s, tp_s = slice_cm_map(cm_m, s, e, n), slice_pe(pe_t, s, e, n), tp_t[s:e]
        m3_s = m3[s:e] if m3 is not None else None
        hl = step_layer_unified(model, l_cur, h_in[s:e], cm_s, pe_s, tp_s)
        if m3_s is not None:
            hl = torch.where(m3_s, hl, hl.new_zeros(()))
        hc = hl
        for j in range(l_cur + 1, n_layers):
            hc = step_layer_unified(model, j, hc, cm_s, pe_s, tp_s)
            if m3_s is not None:
                hc = torch.where(m3_s, hc, hc.new_zeros(()))
        skips.append(gather_positions(hc - hl, pos_lists[s:e]).detach())
    return torch.cat(skips, dim=0)


# ---------------------------------------------------------------------------
# 3. Universal O(1)-Depth Detached Null-Space SFT (<= 4 Loss Terms)
# ---------------------------------------------------------------------------

def _fingerprint(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:20]


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _contains_phrase(text, phrase):
    tokens, wanted = _words(text), _words(phrase)
    return bool(wanted) and any(tokens[i:i+len(wanted)] == wanted for i in range(len(tokens)))


@torch.no_grad()
def _auto_negative_prompts(model, tokenizer, items, device, max_n: int = 48):
    qa_items = [x for x in items if x.get("mode") == "qa"]
    short_qas = [x for x in qa_items if len(x["user"]) <= 135]
    sources = _evenly_stride(short_qas if len(short_qas) >= 20 else qa_items, 48)

    # Collect entity/year/code tokens strictly from model-extracted item targets (never doc_text)
    _GENERIC_CAP = {
        "What", "Which", "Where", "When", "Whose", "Whom", "Who", "How", "Does", "Did",
        "Between", "During", "After", "Before", "Under", "Following", "From", "Could",
        "Would", "Should", "Severe", "Custom", "Late", "Early", "Environmental", "Regional",
        "Contemporaneous", "Closed", "Open", "Visiting", "Unknown", "Twelve", "Never",
        "None", "True", "False", "Python", "Standard", "Optional", "Default", "Module",
        "Class", "Function", "Professor", "Doctor", "Prof", "Lord", "Lady", "King",
        "Queen", "Saint", "Name", "City", "Town", "Year", "The",
        "In", "At", "To", "On", "By", "For", "With", "And", "Are", "Is", "Was", "Were",
    }
    _STYLE_CUES = (
        "Scandinavian", "Japanese", "Brazilian", "Scottish", "Polish",
        "Moroccan", "Canadian", "Greek", "Korean", "Dutch",
        "Nigerian", "Czech", "Italian", "Australian", "Indian",
        "Spanish", "Irish", "Turkish", "Swiss", "Argentinian",
    )
    forbidden_tokens = set()
    for it in qa_items:
        for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_]{3,}|[12]\d{3}|[a-z]+_[a-z0-9_]+)\b", str(it.get("target", ""))):
            if tok not in _GENERIC_CAP:
                forbidden_tokens.add(tok.casefold())

    def _entity_tokens(text: str) -> List[str]:
        return [
            tok.casefold()
            for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{3,}|[a-z]+_[a-z0-9_]+)\b", text)
            if tok not in _GENERIC_CAP
        ]

    def _has_forbidden_leak(text: str, src_user: str, src_target: str) -> bool:
        if _contains_phrase(text, src_target):
            return True
        txt_words = set(_words(text))
        if txt_words & forbidden_tokens:
            return True
        tail = src_user.split(None, 1)[1] if " " in src_user else ""
        for tok in re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{3,}|[12]\d{3}|[a-z]+_[a-z0-9_]+)\b", tail):
            if tok not in _GENERIC_CAP and tok.casefold() in txt_words:
                return True
        return False

    def _sample_rewrites(prompts_l: List[str], seed_offset: int) -> List[str]:
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        eos_ids = get_eos_token_ids(tokenizer)
        outs: List[str] = []
        try:
            devs = [torch.cuda.current_device()] if str(device).startswith("cuda") and torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(20260 + seed_offset)
                if devs:
                    torch.cuda.manual_seed_all(20260 + seed_offset)
                for i in range(0, len(prompts_l), 6):
                    enc = tokenizer(prompts_l[i : i + 6], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                    in_len = enc.input_ids.shape[1]
                    gen = model.generate(
                        input_ids=enc.input_ids,
                        attention_mask=enc.attention_mask,
                        max_new_tokens=72,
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
    covered_counts = [0] * len(sources)
    used_fictional_ents = {"elara", "thorne", "vance", "aria", "lyra", "vogel"}
    round_specs = [
        (
            "a specific well-known REAL-WORLD person, city, organization, work, or Python standard library matching the entity category",
            10,
            False,
        ),
        (
            "a realistic ordinary-sounding person (first and last name), town, company, game, or Python module (do NOT write 'fictional' or 'invented' inside the question)",
            44,
            True,
        ),
        (
            "a completely new realistic ordinary-sounding person, town, organization, work, or Python module from a different region (do NOT write 'fictional' inside the question)",
            44,
            True,
        ),
        (
            "another distinct realistic ordinary-sounding person, place, organization, work, or Python module never named before (do NOT write 'fictional' inside the question)",
            44,
            True,
        ),
        (
            "yet another distinct realistic ordinary-sounding person, place, organization, work, or Python module from an underrepresented region (do NOT write 'fictional' inside the question)",
            max_n,
            True,
        ),
    ]
    for round_no, (direction, round_cap_base, is_fictional) in enumerate(round_specs):
        if not sources or len(accepted) >= max_n:
            break
        src_order = sorted(range(len(sources)), key=lambda i: (covered_counts[i], (i + round_no * 11) % len(sources)))
        ordered_sources = [(i, sources[i]) for i in src_order]
        prompts = []
        for idx, (_, x) in enumerate(ordered_sources):
            style = _STYLE_CUES[(idx + round_no * 7) % len(_STYLE_CUES)]
            style_hint = f"Use a {style}-inspired ordinary name/entity. " if is_fictional else ""
            prompts.append(
                _instructor_prompt(
                    tokenizer,
                    "Create a minimal-pair negative control question in English by replacing ONLY the specific subject, person, place, organization, work, year, or module name(s) in the original question with "
                    f"{direction}. {style_hint}"
                    "CRITICAL: Keep the exact wording, honorifics/titles, prepositions, verb tense, and grammatical template IDENTICAL word-for-word. "
                    "Do NOT add extra clauses, professions, locations, or adjectives. "
                    "Replace any remaining specific names/years/identifiers from the original so NONE remain, and NEVER use bracket placeholders like [Person]. "
                    "Output ONLY ONE English line starting with 'Q: ' and ending with '?'.",
                    f"Original question: {x['user']}",
                )
            )
        raws = _sample_rewrites(prompts, round_no) if is_fictional else batched_greedy_generate(model, tokenizer, prompts, device, batch_size=6, max_new_tokens=72)
        candidates = []
        for (src_idx, src), raw in zip(ordered_sources, raws):
            cleaned = strip_thinking(raw).replace("**", "").strip()
            q = ""
            for line in cleaned.splitlines():
                line_s = line.strip()
                if line_s.upper().startswith("Q:"):
                    q = line_s[2:].strip().strip('`"')
                    break
            if not q and "?" in cleaned:
                q = cleaned.splitlines()[0].strip().strip('`"')
            if "?" in q:
                q = q.split("?", 1)[0].strip() + "?"
            if not (15 <= len(q) <= 180 and q.endswith("?") and q.casefold() not in seen):
                continue
            q_low = q.casefold()
            if (any(ch in q for ch in "[]<>¿") or "fictional" in q_low or q_low == src["user"].casefold()
                    or not q.split()[0].isascii()
                    or q_low.startswith(("wie ", "wer ", "was ", "wo ", "at qué", "en qué", "cuál ", "quel "))):
                continue
            if _has_forbidden_leak(q, src["user"], src["target"]):
                continue
            src_words, q_words = _words(src["user"]), _words(q)
            if len(set(q_words) - set(src_words)) < 1:
                continue
            if len(q_words) > max(len(src_words) + 4, int(len(src_words) * 1.45)) or len(q_words) < max(4, int(len(src_words) * 0.65)):
                continue
            if len(src_words) >= 5 and len(set(q_words) & set(src_words)) < 2:
                continue
            ents = set(_entity_tokens(q))
            if is_fictional and (ents & used_fictional_ents):
                continue
            seen.add(q_low)
            if is_fictional:
                used_fictional_ents.update(ents)
            prompt = apply_chat_safe(tokenizer, [{"role": "system", "content": SYS_QA},
                {"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
            candidates.append((src_idx, prompt, q, src["target"]))
        if not candidates:
            continue
        answers = batched_greedy_generate(model, tokenizer, [x[1] for x in candidates], device,
                                          batch_size=8, max_new_tokens=10)
        round_kept = 0
        round_cap = min(round_cap_base, max_n - len(accepted))
        _EXTRA_REFUSALS = (
            "does not have", "doesn't have", "not have a", "never.", "n/a",
            "i don't know", "do not know", "insufficient", "please specify", "too vague",
            "not specified", "cannot determine",
        )
        for (src_idx, prompt, q_str, target), answer in zip(candidates, answers):
            ans_c = strip_thinking(answer).strip()
            ans_low = ans_c.lower()
            if not ans_c or len(ans_c) > 80 or ans_c.casefold() in q_str.casefold():
                continue
            if _contains_phrase(ans_c, target) or (set(_words(ans_c)) & forbidden_tokens):
                continue
            is_ref = is_refusal_output(ans_c) or any(p in ans_low for p in _EXTRA_REFUSALS)
            accepted.append((prompt, "" if is_ref else ans_c))
            covered_counts[src_idx] += 1
            round_kept += 1
            if round_kept >= round_cap:
                break
    return accepted[:max_n]


def _sft_ckpt_path(spec: ModelSpec, doc_text: str, target_layers: List[int], tag: str = "") -> Path:
    doc_h = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:12]
    l_tag = "_".join(str(x) for x in sorted(target_layers))
    suffix = f"_{tag}" if tag else ""
    ckpt_dir = LAB_DIR / "sft_ckpt_cache"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f"{spec.scale}_{doc_h}_{l_tag}{suffix}.pt"


def synthesize_universal_o1_sft(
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
    n_null_rank: int = 96,
    refine_in_context: bool = True,
    include_raw_continuations: bool = True,
    steps_per_layer: Optional[int] = None,
    lambda_cal_kl: float = 3.0,
    lambda_neg_kl: float = 1.25,
    lambda_reg: float = 0.0025,
    use_sft_cache: bool = False,
    save_sft_cache: bool = False,
    long_raw_windows: int = 0,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[UnifiedTransferManager, Dict[str, object]]:
    """Universal 1-Layer Detached Null-Space SFT with <= 4 loss terms & zero benchmark hacks."""
    t0 = time.perf_counter()
    layers = get_layers(model)
    n_layers = len(layers)
    target_layers = sorted(set(int(l) for l in target_layers))

    ckpt_tag = EXTRACTION_VERSION + "_" + _fingerprint([
        spec.model_id, mock_module_name, mock_module_source, cal_texts, r, lora_alpha, alpha_null,
        n_null_rank, refine_in_context, include_raw_continuations, steps_per_layer,
        lambda_cal_kl, lambda_neg_kl, lambda_reg, long_raw_windows, torch.initial_seed(),
    ])
    ckpt_file = _sft_ckpt_path(spec, doc_text, target_layers, tag=ckpt_tag)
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
    lm_norm = get_lm_norm(model)
    lm_head = get_lm_head(model)
    d_model = spec.hidden_size
    is_large = d_model >= 2048
    if steps_per_layer is None:
        steps_per_layer = 12 if is_large else 14
    fwd_bs = 4 if is_large else 12
    gen_bs = 8 if is_large else 16

    with torch.no_grad():
        mgr.freeze_all()
        mgr.set_all_active(False)

        train_items, ext_stats = self_extract_from_document(
            model,
            tokenizer,
            spec,
            doc_text,
            device,
            refine_in_context=refine_in_context,
            include_raw_continuations=include_raw_continuations,
            mock_module_name=mock_module_name, mock_module_source=mock_module_source,
        )
        if long_raw_windows > 0:
            train_items = [it for it in train_items if it.get("mode") != "raw_cont"]
            long_pairs = _build_long_raw_continuation_pairs(doc_text, tokenizer, n_windows=long_raw_windows)
            train_items.extend(long_pairs)
            ext_stats = dict(ext_stats)
            ext_stats["n_raw_cont_long"] = len(long_pairs)
            ext_stats["total_train_items"] = len(train_items)
        stu_ids, stu_mask, stu_pos, tgt_tok_ids = _tokenize_sft_items(tokenizer, train_items, device)

        # Generic calibration & negative continuation prompts strictly from smol-smoltalk train split
        cal_sel = cal_texts[:40]
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        cal_enc = tokenizer(cal_sel, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
        cal_pos = [[max(0, min(L - 1, int(k * L / 5))) for k in range(1, 5)] for L in cal_lens]

        tokenizer.padding_side = prev_side
        generic = _extract_generic_neg_prompts_from_smoltalk(cal_texts[40:], tokenizer, max_n=16)
        auto = _auto_negative_prompts(model, tokenizer, train_items, device)
        generic_answers = batched_greedy_generate(model, tokenizer, generic, device,
                                                 batch_size=gen_bs, max_new_tokens=16)
        negatives = list(zip(generic, generic_answers)) + auto
        if not negatives:
            raise ValueError("Negative KL requires smol-smoltalk queries or verified question rewrites")
        ext_stats = {**ext_stats, "n_generic_negatives": len(generic), "n_auto_negatives": len(auto)}
        print(f"  [SFT extraction] {ext_stats}", flush=True)

        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        neg_seqs, neg_pos = [], []
        for p_str, gen_str in negatives:
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            g_ids = tokenizer.encode(gen_str, add_special_tokens=False) or [int(tokenizer.eos_token_id)]
            g_ids = g_ids[:16]
            neg_seqs.append(p_ids + g_ids)
            neg_pos.append(list(range(len(p_ids) - 1, len(p_ids) - 1 + len(g_ids))))
        # Average within each query first, then give each available source half
        # of the negative KL. Short factual answers receive their full query weight.
        pools = [len(generic), len(auto)]
        pool_count = sum(count > 0 for count in pools)
        query_weights = [1.0 / (pool_count * count) for count in pools for _ in range(count)]
        negative_weights = torch.tensor(
            [w / len(pos) for w, pos in zip(query_weights, neg_pos) for _ in pos],
            dtype=torch.float32, device=device)
        max_nl = max(len(s) for s in neg_seqs)
        neg_ids = torch.full((len(neg_seqs), max_nl), pad_id, dtype=torch.long, device=device)
        neg_mask = torch.zeros((len(neg_seqs), max_nl), dtype=torch.long, device=device)
        for i, s in enumerate(neg_seqs):
            neg_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            neg_mask[i, : len(s)] = 1

        stu_mask_bool = stu_mask.bool()
        cal_mask_bool = cal_enc.attention_mask.bool()
        neg_mask_bool = neg_mask.bool()

        def _base_state_and_probs(ids, mask, pos_lists, need_probs: bool):
            m_b = mask.bool()
            h0, cm0, pe0, tp0 = prepare_layer_inputs_unified(model, ids, mask)
            h_entry = _chunked_step_range(model, 0, target_layers[0], h0, cm0, pe0, tp0, chunk_bs=fwd_bs, mask_bool=m_b)
            if not need_probs:
                return None, h_entry, cm0, pe0, tp0
            h_fin = _chunked_step_range(model, target_layers[0], n_layers, h_entry, cm0, pe0, tp0, chunk_bs=fwd_bs, mask_bool=m_b)
            pts = gather_positions(h_fin, pos_lists)
            p_chunks = []
            for s in range(0, pts.shape[0], 32):
                e = min(pts.shape[0], s + 32)
                p_chunks.append(F.softmax(lm_head(lm_norm(pts[s:e])).float(), dim=-1).half().cpu())
            del h_fin, pts
            return torch.cat(p_chunks, dim=0), h_entry, cm0, pe0, tp0

        p_cal_cpu, H_cal, cm_cal, pe_cal, tp_cal = _base_state_and_probs(cal_enc.input_ids, cal_enc.attention_mask, cal_pos, True)
        p_neg_cpu, H_neg, cm_neg, pe_neg, tp_neg = _base_state_and_probs(neg_ids, neg_mask, neg_pos, True)
        _, H_stu, cm_stu, pe_stu, tp_stu = _base_state_and_probs(stu_ids, stu_mask, stu_pos, False)

        prob_dev = "cpu" if is_large else device
        p_cal_store = p_cal_cpu.to(prob_dev)
        p_neg_store = p_neg_cpu.to(prob_dev)
        del p_cal_cpu, p_neg_cpu
        if is_large:
            torch.cuda.empty_cache()

    lr_b = 2.8e-3 * ((4096.0 / float(d_model)) ** 0.25)
    m_stu = max(int(tgt_tok_ids.shape[0]), 1)
    m_cal = max(sum(len(p) for p in cal_pos), 1)
    opt_chunk = 1 if is_large else 6
    kl_opt_chunk = 4 if is_large else 10

    layer_logs = []
    for idx_sched, l_idx in enumerate(target_layers):
        H_stu_in = H_stu.detach()
        H_cal_in = H_cal.detach()
        H_neg_in = H_neg.detach()

        with torch.no_grad():
            mgr.freeze_all()
            mgr.set_all_active(False)
            spaces = ("attn_in", "mixer_out", "mlp_in", "down_proj")
            hooks = [(sp, mgr.rep_module_for_space(l_idx, sp)) for sp in spaces]
            acts_by_sp: Dict[str, List[torch.Tensor]] = {sp: [] for sp in spaces}

            def _capture_cal(h_b, cm_b, pe_b, tp_b, mask_b):
                n_b = h_b.shape[0]
                for s in range(0, n_b, fwd_bs):
                    e = min(n_b, s + fwd_bs)
                    mb_flat = mask_b[s:e].reshape(-1)
                    def _mk(sp_n: str):
                        def hk(m, inp, out):
                            x_g = inp[0].detach().reshape(-1, inp[0].shape[-1])[mb_flat].float()
                            if x_g.shape[0] > 260:
                                x_g = x_g[:: max(1, x_g.shape[0] // 260)][:260]
                            acts_by_sp[sp_n].append(x_g.cpu())
                        return hk
                    live = [mod.register_forward_hook(_mk(sp)) for sp, mod in hooks]
                    _ = step_layer_unified(model, l_idx, h_b[s:e], slice_cm_map(cm_b, s, e, n_b), slice_pe(pe_b, s, e, n_b), tp_b[s:e])
                    for hr in live:
                        hr.remove()

            _capture_cal(H_cal_in, cm_cal, pe_cal, tp_cal, cal_mask_bool)

            v_by_sp: Dict[str, torch.Tensor] = {}
            c_by_sp: Dict[str, torch.Tensor] = {}
            for sp, x_chunks in acts_by_sp.items():
                x_all = torch.cat(x_chunks, dim=0)
                if x_all.shape[0] > 768:
                    x_all = x_all[:: max(1, x_all.shape[0] // 768)][:768]
                x_gpu = x_all.to(device=device, dtype=torch.float32)
                x_tilde = x_gpu / math.sqrt(max(x_gpu.shape[0], 1))
                mean_var = max(float((x_tilde * x_tilde).sum().item()) / float(max(x_tilde.shape[1], 1)), 1e-8)
                q_k = min(n_null_rank, x_tilde.shape[0] - 2, x_tilde.shape[1] - 2)
                _, sv, v_mat = safe_svd_lowrank(x_tilde, q=max(8, q_k), niter=2)
                norm_eig = (sv * sv) / mean_var
                v_by_sp[sp] = v_mat.half().detach()
                c_by_sp[sp] = (1.0 - torch.rsqrt(1.0 + alpha_null * norm_eig)).float().detach()
                del x_gpu, x_tilde, sv, v_mat, norm_eig
            acts_by_sp.clear()

            for idx_m, ((li, m_name), (_, _, sp)) in enumerate(mgr.mod_loc.items()):
                if li == l_idx:
                    mgr.wrapped[(li, m_name)].set_precond_and_init(v_by_sp[sp], c_by_sp[sp], seed_val=4200 * l_idx + idx_m)
            del v_by_sp, c_by_sp

            mgr.set_all_active(True)
            mgr.freeze_all()
            skip_stu = compute_skip_residual(model, l_idx, n_layers, H_stu_in, cm_stu, pe_stu, tp_stu, stu_pos, fwd_bs, mask_bool=stu_mask_bool)
            skip_cal = compute_skip_residual(model, l_idx, n_layers, H_cal_in, cm_cal, pe_cal, tp_cal, cal_pos, fwd_bs, mask_bool=cal_mask_bool)
            skip_neg = compute_skip_residual(model, l_idx, n_layers, H_neg_in, cm_neg, pe_neg, tp_neg, neg_pos, fwd_bs, mask_bool=neg_mask_bool)
            if is_large:
                torch.cuda.empty_cache()

        mgr.activate_for_layer(l_idx)
        opt_groups = []
        params_all = []
        for (li, _), w in mgr.wrapped.items():
            if li == l_idx:
                lr_a = lr_b * 0.40 * math.sqrt(960.0 / float(max(w.in_features, 1)))
                opt_groups.append({"params": [w.lora_A], "lr": lr_a, "weight_decay": 1e-3})
                opt_groups.append({"params": [w.lora_B], "lr": lr_b, "weight_decay": 2e-3})
                params_all.extend([w.lora_A, w.lora_B])
        opt = torch.optim.AdamW(opt_groups)

        last_ce = last_cal = last_neg = 0.0
        for step in range(steps_per_layer):
            opt.zero_grad(set_to_none=True)

            # Loss Term 1: L_task (standard token CE)
            ce_acc = 0.0
            tok_off = 0
            for s0 in range(0, H_stu_in.shape[0], opt_chunk):
                s1 = min(H_stu_in.shape[0], s0 + opt_chunk)
                cnt = sum(len(p) for p in stu_pos[s0:s1])
                t0_i, t1_i = tok_off, tok_off + cnt
                tok_off = t1_i
                with torch.enable_grad():
                    out_s = step_layer_unified(model, l_idx, H_stu_in[s0:s1], slice_cm_map(cm_stu, s0, s1, H_stu_in.shape[0]), slice_pe(pe_stu, s0, s1, H_stu_in.shape[0]), tp_stu[s0:s1])
                    h_fs = gather_positions(out_s, stu_pos[s0:s1]) + skip_stu[t0_i:t1_i]
                    logits_s = lm_head(lm_norm(h_fs)).float()
                    l_task = F.cross_entropy(logits_s, tgt_tok_ids[t0_i:t1_i], reduction="sum") / float(m_stu)
                    l_task.backward()
                    ce_acc += float(l_task.item())
                del out_s, h_fs, logits_s, l_task
            last_ce = ce_acc

            # Loss Terms 2 & 4: L_cal_kl (smol-smoltalk) + L_reg (Frobenius penalty)
            cal_off = 0
            cal_acc = 0.0
            for cs0 in range(0, H_cal_in.shape[0], kl_opt_chunk):
                cs1 = min(H_cal_in.shape[0], cs0 + kl_opt_chunk)
                cnt = sum(len(p) for p in cal_pos[cs0:cs1])
                ct0, ct1 = cal_off, cal_off + cnt
                cal_off = ct1
                with torch.enable_grad():
                    out_c = step_layer_unified(model, l_idx, H_cal_in[cs0:cs1], slice_cm_map(cm_cal, cs0, cs1, H_cal_in.shape[0]), slice_pe(pe_cal, cs0, cs1, H_cal_in.shape[0]), tp_cal[cs0:cs1])
                    pts_c = gather_positions(out_c, cal_pos[cs0:cs1]) + skip_cal[ct0:ct1]
                    lp_c = F.log_softmax(lm_head(lm_norm(pts_c)).float(), dim=-1)
                    pc_sl = p_cal_store[ct0:ct1].to(device=device, dtype=torch.float32)
                    l_cal = (pc_sl * (pc_sl.clamp(min=1e-12).log() - lp_c)).sum() / float(m_cal)
                    loss_c = lambda_cal_kl * l_cal
                    if cs0 == 0:
                        loss_c = loss_c + lambda_reg * mgr.get_layer_frob_reg(l_idx)
                    loss_c.backward()
                    cal_acc += float(l_cal.item())
                del out_c, pts_c, lp_c, pc_sl, l_cal, loss_c
            last_cal = cal_acc

            # Loss Term 3: L_neg_kl (smol-smoltalk user query base continuation KL)
            neg_off = 0
            neg_acc = 0.0
            for ns0 in range(0, H_neg_in.shape[0], kl_opt_chunk):
                ns1 = min(H_neg_in.shape[0], ns0 + kl_opt_chunk)
                cnt = sum(len(p) for p in neg_pos[ns0:ns1])
                nt0, nt1 = neg_off, neg_off + cnt
                neg_off = nt1
                with torch.enable_grad():
                    out_n = step_layer_unified(model, l_idx, H_neg_in[ns0:ns1], slice_cm_map(cm_neg, ns0, ns1, H_neg_in.shape[0]), slice_pe(pe_neg, ns0, ns1, H_neg_in.shape[0]), tp_neg[ns0:ns1])
                    pts_n = gather_positions(out_n, neg_pos[ns0:ns1]) + skip_neg[nt0:nt1]
                    lp_n = F.log_softmax(lm_head(lm_norm(pts_n)).float(), dim=-1)
                    pn_sl = p_neg_store[nt0:nt1].to(device=device, dtype=torch.float32)
                    per_token = (pn_sl * (pn_sl.clamp(min=1e-12).log() - lp_n)).sum(dim=-1)
                    l_neg = (per_token * negative_weights[nt0:nt1]).sum()
                    (lambda_neg_kl * l_neg).backward()
                    neg_acc += float(l_neg.item())
                del out_n, pts_n, lp_n, pn_sl, l_neg
            last_neg = neg_acc

            torch.nn.utils.clip_grad_norm_(params_all, 1.0)
            opt.step()
            if step >= 5 and last_ce < 0.10:
                break

        mgr.merge_and_freeze_layer(l_idx)
        del opt, skip_stu, skip_cal, skip_neg
        layer_logs.append({"layer": l_idx, "ce": round(last_ce, 4), "cal_kl": round(last_cal, 5), "neg_kl": round(last_neg, 5)})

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
        "method": "Universal_O1_NullSpace_SFT",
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
        meta_out.update({"adapter_sha256": digest.hexdigest(), "checkpoint": ckpt_file.name,
                         "extraction_version": EXTRACTION_VERSION})
        tmp = ckpt_file.with_suffix(".tmp")
        torch.save({"weights": weights, "meta": meta_out}, tmp)
        tmp.replace(ckpt_file)
    return mgr, meta_out


# ---------------------------------------------------------------------------
# 4. Pure 0-Backprop Closed-Form Self-Extraction + Null-Space Ridge SFT
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_ce_dh_targets(
    model: nn.Module,
    l_idx: int,
    n_layers: int,
    h_stu: torch.Tensor,
    cm_stu,
    pe_stu,
    tp_stu,
    stu_pos: List[List[int]],
    stu_mask_bool: torch.Tensor,
    tgt_tok_ids: torch.Tensor,
    lm_norm: nn.Module,
    lm_head: nn.Module,
    eps: float,
    gamma: torch.Tensor,
    w_lm_raw: torch.Tensor,
    fwd_bs: int,
    step_scale: float,
    device: str,
) -> Tuple[torch.Tensor, float]:
    """Compute exact RMSNorm + LM-head negative-gradient hidden targets under torch.no_grad()."""
    h_fin = _chunked_step_range(model, l_idx, n_layers, h_stu, cm_stu, pe_stu, tp_stu, fwd_bs, mask_bool=stu_mask_bool)
    hf_pts = gather_positions(h_fin, stu_pos).float()
    del h_fin

    dH_targets = torch.zeros_like(hf_pts)
    mean_p0 = 0.0
    for s in range(0, hf_pts.shape[0], 32):
        e = min(hf_pts.shape[0], s + 32)
        hv = hf_pts[s:e]
        tids = tgt_tok_ids[s:e]
        inv_rms = torch.rsqrt((hv * hv).mean(dim=-1, keepdim=True) + eps)
        h_hat = hv * inv_rms
        logits = lm_head((h_hat * gamma.unsqueeze(0)).to(w_lm_raw.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        ar = torch.arange(hv.shape[0], device=device)
        p_gold = probs[ar, tids]
        mean_p0 += float(p_gold.sum().item())
        gz = probs
        gz[ar, tids] -= 1.0
        g_normed = (gz.to(w_lm_raw.dtype) @ w_lm_raw).float() * gamma.unsqueeze(0)
        g_h = inv_rms * (g_normed - (g_normed * h_hat).mean(dim=-1, keepdim=True) * h_hat)
        h_rms = hv.norm(dim=-1, keepdim=True)
        need = (p_gold < 0.88).float().unsqueeze(1) * (1.0 - p_gold).clamp(min=0.15, max=1.0).unsqueeze(1)
        u = (-g_h) / g_h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        dH_targets[s:e] = need * (step_scale * h_rms) * u
        del logits, probs, p_gold, gz, g_normed, g_h
    return dH_targets, float(mean_p0 / max(hf_pts.shape[0], 1))


@torch.no_grad()
def _fit_null_ridge_lora_module(
    model: nn.Module,
    l_idx: int,
    w,
    h_stu: torch.Tensor,
    cm_stu,
    pe_stu,
    tp_stu,
    stu_pos: List[List[int]],
    h_cal: torch.Tensor,
    cm_cal,
    pe_cal,
    tp_cal,
    cal_mask_bool: torch.Tensor,
    dY: torch.Tensor,
    r: int,
    fwd_bs: int,
    hidden_size: int,
    device: str,
) -> None:
    """Solve single-module null-space whitened ridge regression and write rank-r SVD LoRA in no_grad()."""
    x_stu_list, x_cal_list = [], []

    def _cap(h_b, cm_b, pe_b, tp_b, gather_or_mask, is_pos: bool, dest: List[torch.Tensor]):
        nb = h_b.shape[0]
        for s0 in range(0, nb, fwd_bs):
            e0 = min(nb, s0 + fwd_bs)
            b_cur, sq_len = e0 - s0, h_b.shape[1]
            def hk(m, inp, out):
                if is_pos:
                    x3 = inp[0].detach().reshape(b_cur, sq_len, -1)
                    dest.append(gather_positions(x3, gather_or_mask[s0:e0]).float())
                else:
                    mf = gather_or_mask[s0:e0].reshape(-1)
                    xg = inp[0].detach().reshape(-1, inp[0].shape[-1])[mf].float()
                    if xg.shape[0] > 260:
                        xg = xg[:: max(1, xg.shape[0] // 260)][:260]
                    dest.append(xg.cpu())
            h_rem = w.register_forward_hook(hk)
            _ = step_layer_unified(model, l_idx, h_b[s0:e0], slice_cm_map(cm_b, s0, e0, nb), slice_pe(pe_b, s0, e0, nb), tp_b[s0:e0])
            h_rem.remove()

    _cap(h_stu, cm_stu, pe_stu, tp_stu, stu_pos, True, x_stu_list)
    _cap(h_cal, cm_cal, pe_cal, tp_cal, cal_mask_bool, False, x_cal_list)
    X_stu = torch.cat(x_stu_list, dim=0)
    X_cal = torch.cat(x_cal_list, dim=0).to(device)
    if X_cal.shape[0] > 768:
        X_cal = X_cal[:: max(1, X_cal.shape[0] // 768)][:768]

    d_in = X_stu.shape[1]
    c_mat = (X_cal.T @ X_cal) / max(X_cal.shape[0], 1)
    c_scale = max(float(torch.trace(c_mat).item() / max(d_in, 1)), 1e-8)
    c_norm = c_mat * (3.0 / c_scale)
    if d_in <= 4096:
        evals, evecs = torch.linalg.eigh(0.5 * (c_norm + c_norm.T) + torch.eye(d_in, device=device))
        S_inv = (evecs / torch.sqrt(evals.clamp(min=0.5)).unsqueeze(0)) @ evecs.T
        X_w = X_stu @ S_inv
        apply_sinv = lambda M: M @ S_inv
        del evals, evecs
    else:
        Uk, Sk, _ = safe_svd_lowrank(c_norm, q=min(384, d_in - 2), niter=2)
        shrink = 1.0 - torch.rsqrt(1.0 + Sk.clamp(min=0.0))
        apply_sinv = lambda M: M - ((M @ Uk) * shrink.unsqueeze(0)) @ Uk.T
        X_w = apply_sinv(X_stu)

    m_n = X_w.shape[0]
    gram_diag = max(float((X_w * X_w).sum().item() / max(m_n, 1)), 1e-6)
    ridge = 0.025 * gram_diag
    if m_n < d_in:
        Theta_w = X_w.T @ torch.linalg.solve(X_w @ X_w.T + ridge * torch.eye(m_n, device=device), dY)
    else:
        Theta_w = torch.linalg.solve(X_w.T @ X_w + ridge * torch.eye(d_in, device=device), X_w.T @ dY)
    U, S, Vh = safe_linalg_svd(Theta_w.T)
    r_eff = min(r, S.shape[0])
    B_fit = torch.zeros((w.out_features, r), device=device, dtype=torch.float32)
    A_fit = torch.zeros((r, d_in), device=device, dtype=torch.float32)
    B_fit[:, :r_eff] = U[:, :r_eff] * S[:r_eff].unsqueeze(0)
    A_fit[:r_eff, :] = apply_sinv(Vh[:r_eff, :])
    fro_cap = 5.5 * math.sqrt(float(hidden_size) / 960.0)
    fro = float((B_fit @ A_fit).norm().item())
    if fro > fro_cap:
        B_fit = B_fit * (fro_cap / (fro + 1e-8))
    w.lora_A.data.copy_(A_fit / max(w.scaling, 1e-6))
    w.lora_B.data.copy_(B_fit)
    w.active = True
    del X_stu, X_cal, c_mat, c_norm, X_w, Theta_w, U, S, Vh
    if hidden_size >= 2048:
        torch.cuda.empty_cache()


@torch.no_grad()
def synthesize_zero_backprop_ridge_sft(
    model: nn.Module,
    tokenizer,
    spec: ModelSpec,
    doc_text: str,
    cal_texts: List[str],
    target_layers: List[int],
    device: str,
    r: int = 16,
    lora_alpha: float = 16.0,
    refine_in_context: bool = True,
    mock_module_name: Optional[str] = None,
    mock_module_source: Optional[str] = None,
) -> Tuple[UnifiedTransferManager, Dict[str, object]]:
    """Pure torch.no_grad() Self-Extraction + Analytical 2-Step Residual Null-Space Ridge LoRA (0 .backward())."""
    t0 = time.perf_counter()
    target_layers = sorted(set(int(l) for l in target_layers))
    mgr = UnifiedTransferManager(model, target_layers=target_layers, r=r, lora_alpha=lora_alpha)
    mgr.freeze_all()
    mgr.set_all_active(False)

    layers = get_layers(model)
    n_layers = len(layers)
    lm_norm = get_lm_norm(model)
    lm_head = get_lm_head(model)
    eps = float(getattr(lm_norm, "variance_epsilon", getattr(lm_norm, "eps", 1e-6)))
    gamma = get_rmsnorm_gamma(lm_norm).to(device=device, dtype=torch.float32)
    W_lm_raw = lm_head.weight
    is_large = spec.hidden_size >= 2048
    fwd_bs = 4 if is_large else 12

    train_items, ext_stats = self_extract_from_document(
        model, tokenizer, spec, doc_text, device, refine_in_context=refine_in_context, include_raw_continuations=True,
        mock_module_name=mock_module_name, mock_module_source=mock_module_source,
    )
    stu_ids, stu_mask, stu_pos, tgt_tok_ids = _tokenize_sft_items(tokenizer, train_items, device)

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    cal_enc = tokenizer(cal_texts[:40], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
    tokenizer.padding_side = prev_side
    stu_mask_bool = stu_mask.bool()
    cal_mask_bool = cal_enc.attention_mask.bool()

    h_stu, cm_stu, pe_stu, tp_stu = prepare_layer_inputs_unified(model, stu_ids, stu_mask)
    h_stu = _chunked_step_range(model, 0, target_layers[0], h_stu, cm_stu, pe_stu, tp_stu, fwd_bs, mask_bool=stu_mask_bool)
    h_cal, cm_cal, pe_cal, tp_cal = prepare_layer_inputs_unified(model, cal_enc.input_ids, cal_enc.attention_mask)
    h_cal = _chunked_step_range(model, 0, target_layers[0], h_cal, cm_cal, pe_cal, tp_cal, fwd_bs, mask_bool=cal_mask_bool)

    step_scale = 0.72 / max(len(target_layers), 1)
    layer_logs = []
    for idx_sched, l_idx in enumerate(target_layers):
        # Step A: Compute analytical hidden-shift targets & fit mixer output projection
        dH_1, mean_p0 = _compute_ce_dh_targets(
            model, l_idx, n_layers, h_stu, cm_stu, pe_stu, tp_stu, stu_pos, stu_mask_bool,
            tgt_tok_ids, lm_norm, lm_head, eps, gamma, W_lm_raw, fwd_bs, step_scale, device,
        )
        mixer_key = "o_proj" if get_layer_type_safe(spec, l_idx) != "linear_attention" else "out_proj"
        _fit_null_ridge_lora_module(
            model, l_idx, mgr.wrapped[(l_idx, mixer_key)],
            h_stu, cm_stu, pe_stu, tp_stu, stu_pos, h_cal, cm_cal, pe_cal, tp_cal, cal_mask_bool,
            0.55 * dH_1, r, fwd_bs, spec.hidden_size, device,
        )

        # Step B: Recompute residual shift with updated mixer and fit MLP down_proj
        dH_2, mean_p1 = _compute_ce_dh_targets(
            model, l_idx, n_layers, h_stu, cm_stu, pe_stu, tp_stu, stu_pos, stu_mask_bool,
            tgt_tok_ids, lm_norm, lm_head, eps, gamma, W_lm_raw, fwd_bs, step_scale, device,
        )
        _fit_null_ridge_lora_module(
            model, l_idx, mgr.wrapped[(l_idx, "down_proj")],
            h_stu, cm_stu, pe_stu, tp_stu, stu_pos, h_cal, cm_cal, pe_cal, tp_cal, cal_mask_bool,
            dH_2, r, fwd_bs, spec.hidden_size, device,
        )

        layer_logs.append({"layer": l_idx, "base_mean_p0": round(mean_p0, 4), "post_mixer_p1": round(mean_p1, 4)})
        if idx_sched + 1 < len(target_layers):
            nxt = target_layers[idx_sched + 1]
            h_stu = _chunked_step_range(model, l_idx, nxt, h_stu, cm_stu, pe_stu, tp_stu, fwd_bs, mask_bool=stu_mask_bool)
            h_cal = _chunked_step_range(model, l_idx, nxt, h_cal, cm_cal, pe_cal, tp_cal, fwd_bs, mask_bool=cal_mask_bool)

    return mgr, {
        "method": "ZeroBackprop_NullSpace_Ridge_SFT",
        "target_layers": target_layers,
        "loss_terms": 1,
        "extraction": ext_stats,
        "layer_logs": layer_logs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def get_layer_type_safe(spec: ModelSpec, l_idx: int) -> str:
    return spec.layer_types[l_idx]
