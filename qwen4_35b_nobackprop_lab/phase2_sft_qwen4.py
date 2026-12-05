"""Phase 2: 0-Backprop Null-Ridge SFT & O(1)-Depth Single-Layer Detached SFT for Qwen4-35B-A3B-Uncensored.

Strict invariants:
  - NoBackpropGuard enforced ('no_grad' for ZeroBackprop, 'single_layer_isolated' for O(1) SFT).
  - Rank r <= 16 LoRA adapters on self_attn + shared_expert at cartography-selected full_attention layers.
  - <= 4 loss terms (L_task, L_cal, L_neg reverse-weighted Jeffreys KL, L_reg); zero token-type masks.
  - Zero regex doc parsing (model self-extraction + AST/sandbox execution grounding).
  - Disjoint smol-smoltalk calibration.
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
    EXPERIMENTS_JSONL,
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

EXTRACTION_VERSION = "qwen4_oracle_v1"
DEFAULT_SFT_LAYERS = [27, 31, 35, 39]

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


def _clean_derivation(raw: str) -> str:
    txt = strip_thinking(raw).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return "\n".join(lines[:6])


@torch.no_grad()
def _extract_oracle_code(
    model: nn.Module,
    tokenizer,
    doc_text: str,
    chunks: List[str],
    device: str,
    module: str,
    source: str,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    focuses = []
    for c in chunks:
        focuses.append(f"Focus on the primary API usage in this excerpt:\n{c}")
        focuses.append(f"Focus on a different method, parameter order, or return value in this excerpt:\n{c}")
    for f in (
        "a basic create, mount, write, and read round-trip",
        "a complete initialization-to-query workflow with materialization",
        "a documented error condition or invalid input handling",
        "a state transition or mount-update-unmount sequence",
        "exact positional vs keyword argument ordering of write or scan methods",
        "resource cleanup using try/finally and verifying persisted state",
    ):
        focuses.append(f"Combine operations across sections to exercise {f}.")

    def _gen_with_doc(insts: List[str], budget: int, sys_msg: str) -> List[str]:
        prompts = [
            apply_chat_safe(
                tokenizer,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Reference Document:\n{doc_text}\n\n{inst}"}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for inst in insts
        ]
        return batched_greedy_generate(model, tokenizer, prompts, device, batch_size=3, max_new_tokens=budget, max_input_length=3200)

    raw_qs = _gen_with_doc(
        [
            f"{focus}\nWrite a 2-sentence natural-language programming task for `{module}`. "
            "Explicitly include the function signature `def <snake_case_name>(<args>):` on the first line, "
            f"followed by a concise description of what `{module}` calls to run and what to return. "
            "CRITICAL: Do NOT write Python function bodies or code fences."
            for focus in focuses
        ],
        budget=88,
        sys_msg="You are a meticulous instructor writing grounded programming exercises strictly from a reference passage.",
    )
    questions = []
    for q in raw_qs:
        qc = strip_thinking(q).strip().split("```", 1)[0].strip()
        lines = [ln.strip() for ln in qc.splitlines() if ln.strip() and not ln.strip().startswith(("import ", "from ", "return ", "for ", "try:"))]
        qc = "\n".join(lines[:4]).strip()
        if len(qc) >= 20 and "def " in qc:
            questions.append(qc)

    sol_raws = _gen_with_doc([f"Implement the following function using `{module}`.\n\n{q}" for q in questions], budget=220, sys_msg=SYS_CODE)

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
            f"TASK: {q}\nFunction: `{sig}`\nWrite 1 to 3 lines of Python calling `{fn}(...)` with valid concrete arguments "
            f"from the doc to smoke-test it against `{module}`. Output ONLY a ```python block with NO `def`."
            for q, (_, fn, sig) in zip(questions, impls)
        ],
        budget=88,
        sys_msg=SYS_CODE,
    )

    items, seen = [], set()
    stats = {"code_candidates": len(questions), "code_verified": 0}
    for q, (code, fn, _), smk in zip(questions, impls, smk_raws):
        smoke = extract_python_code(smk)
        name, _ = check_smoke_exercise(code, smoke, module, preferred_fn=fn or None)
        if name:
            res = run_code_in_sandbox(code, smoke, expected_fn=name, mock_module_name=module, mock_module_source=source, generated_exercise=True)
            if res.passed and q not in seen and code not in seen:
                items.append({"sys": SYS_CODE, "user": q, "target": f"```python\n{code}\n```", "mode": "task", "context": doc_text})
                seen.update((q, code))
                stats["code_verified"] += 1
    return items, stats


@torch.no_grad()
def _build_diverse_negatives(
    model: nn.Module,
    tokenizer,
    qa_items: List[Dict[str, str]],
    device: str,
    cap: int = 36,
) -> List[Dict[str, str]]:
    """Generate diverse English counterfactual sibling questions to suppress bleed via reverse-weighted KL."""
    if not qa_items:
        return []
    cues = [
        "Nordic maritime architecture", "Andean botany", "Byzantine numismatics", "Subarctic geology",
        "Renaissance clockmaking", "Polynesian navigation", "Alpine glaciology", "Mesopotamian metallurgy",
        "Quantum optics", "Celtic epigraphy", "Deep-sea hydrothermal vents", "Baroque acoustics",
    ]
    sel = qa_items[:cap]
    prompts = [
        apply_chat_safe(
            tokenizer,
            [
                {"role": "system", "content": "Rewrite the question replacing the fictional/proprietary entity/subject with a completely different plausible fictional name inspired by the given theme. Keep the exact same question structure. Output ONLY the rewritten English question."},
                {"role": "user", "content": f"Theme: {cues[i % len(cues)]}\nOriginal question: {it['user']}"},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for i, it in enumerate(sel)
    ]
    negs = batched_greedy_generate(model, tokenizer, prompts, device, batch_size=6, max_new_tokens=40)
    out = []
    seen = {it["user"].lower() for it in qa_items}
    for q_new in negs:
        qn = strip_thinking(q_new).splitlines()[0].strip()
        if 12 <= len(qn) <= 180 and qn.lower() not in seen and qn.isascii():
            seen.add(qn.lower())
            out.append({"sys": SYS_QA, "user": qn})
    return out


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
    doc_hash = _fingerprint(["qwen4", doc_text, mock_module_name, mock_module_source])
    cache_path = LAB_DIR / "oracle_extraction_cache_qwen4.json"
    cache_key = f"{doc_hash}|{EXTRACTION_VERSION}"
    if use_cache and cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache_key in cache_obj:
                ent = cache_obj[cache_key]
                return list(ent["items"]), list(ent["neg_prompts"]), dict(ent["stats"])
        except Exception:
            pass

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
    import time as _t
    _t0 = _t.time()
    print(f"  [Extract] extracting QA across {len(qa_chunks)} chunks...", flush=True)
    qa_raws = batched_greedy_generate(model, tokenizer, qa_prompts, device, batch_size=4, max_new_tokens=200)
    print(f"  [Extract] raw QA done in {_t.time()-_t0:.1f}s", flush=True)

    seen_q = set()
    qa_buckets: List[List[Tuple[int, str, str, str]]] = []
    for ci, (c, raw) in enumerate(zip(qa_chunks, qa_raws)):
        bl = []
        for q, a in _parse_qa_pairs(raw):
            if q.lower() not in seen_q:
                seen_q.add(q.lower())
                bl.append((ci, c, q, a))
        qa_buckets.append(bl)
    cand_qas = _round_robin_select(qa_buckets, cap=60)

    # In-context concise answer refinement + Bayesian likelihood filter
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
        print(f"  [Extract] refined {len(cand_qas)} QAs in {_t.time()-_t0:.1f}s", flush=True)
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
        for (ci, c, q, ans), lc, ln in zip(refined, lp_ctx, lp_noc):
            nt = max(len(tokenizer.encode(ans, add_special_tokens=False)), 1)
            if (lc - ln) / float(nt) >= 0.25 and (lc / float(nt)) >= -1.5:
                ak = ans.lower()
                if seen_ans.get(ak, 0) < 2:
                    seen_ans[ak] = seen_ans.get(ak, 0) + 1
                    verified_by_chunk.setdefault(ci, []).append((ci, c, q, ans))
    verified_qas = _round_robin_select([verified_by_chunk[k] for k in sorted(verified_by_chunk)], cap=40)

    items: List[Dict[str, str]] = [
        {"sys": SYS_QA, "user": q, "target": ans, "mode": "qa", "context": c}
        for _, c, q, ans in verified_qas
    ]

    # Paraphrases
    if verified_qas:
        p_src = verified_qas[:20]
        p_prompts = [
            apply_chat_safe(
                tokenizer,
                [
                    {"role": "system", "content": "Paraphrase the question keeping every specific entity/name unchanged. Output ONLY the rewritten question."},
                    {"role": "user", "content": f"Rewrite keeping expected answer '{ans}':\n{q}"},
                ],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, _, q, ans in p_src
        ]
        p_gens = batched_greedy_generate(model, tokenizer, p_prompts, device, batch_size=6, max_new_tokens=36)
        print(f"  [Extract] paraphrases ({len(p_src)}) done in {_t.time()-_t0:.1f}s", flush=True)
        for (_, c, q_orig, ans), qp in zip(p_src, p_gens):
            qp_c = strip_thinking(qp).splitlines()[0].strip()
            if 12 <= len(qp_c) <= 180 and qp_c.lower() != q_orig.lower() and qp_c.lower() not in seen_q:
                seen_q.add(qp_c.lower())
                items.append({"sys": SYS_QA, "user": qp_c, "target": ans, "mode": "para", "context": c})

    stats: Dict[str, int] = {"qa": len(verified_qas), "para": sum(1 for x in items if x["mode"] == "para"), "task": 0}
    if mock_module_source is not None and mock_module_name:
        code_items, c_stats = _extract_oracle_code(model, tokenizer, doc_text, task_chunks, device, mock_module_name, mock_module_source)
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
            sols = batched_greedy_generate(model, tokenizer, sol_p, device, batch_size=3, max_new_tokens=120, max_input_length=3200)
            for q, s in zip(clean_t_qs, sols):
                sc = _clean_derivation(s)
                if "final answer:" in sc.lower():
                    items.append({"sys": SYS_COT, "user": q, "target": sc, "mode": "task", "context": doc_text})
                    stats["task"] += 1

    neg_prompts = _build_diverse_negatives(model, tokenizer, [x for x in items if x["mode"] == "qa"], device, cap=36)
    print(f"  [Extract] neg_prompts ({len(neg_prompts)}) + tasks ({stats.get('task', 0)}) done in {_t.time()-_t0:.1f}s", flush=True)
    stats["neg_prompts"] = len(neg_prompts)

    cache_obj = {}
    if cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_obj = {}
    cache_obj[cache_key] = {"items": items, "neg_prompts": neg_prompts, "stats": stats}
    cache_path.write_text(json.dumps(cache_obj, indent=2), encoding="utf-8")
    print(f"  [Extract] stats={stats}", flush=True)
    return items, neg_prompts, stats


# ---------------------------------------------------------------------------
# Tokenization Helpers
# ---------------------------------------------------------------------------

def _tokenize_sft_items(tokenizer, items: List[Dict[str, str]], device: str, max_len: int = 384):
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(get_eos_token_ids(tokenizer)[0])
    seqs, pos_l, tgt_l, counts = [], [], [], []
    for it in items:
        p_str = apply_chat_safe(
            tokenizer,
            [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        r_ids = tokenizer.encode(it["target"], add_special_tokens=False) + [eos_id]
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


def _gather_positions(hidden: torch.Tensor, pos_list: List[List[int]]) -> torch.Tensor:
    pts = [hidden[i, pos] for i, pos in enumerate(pos_list) if pos]
    return torch.cat(pts, dim=0) if pts else hidden[:, :0, :].reshape(0, hidden.shape[-1])


# ---------------------------------------------------------------------------
# Method 1: Pure 0-Backprop Oracle-Delta Null-Space Ridge LoRA (torch.no_grad)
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
    mgr.install()
    mgr.clear_all()

    qa_items = [it for it in items if it["mode"] in ("qa", "para") and "context" in it][:28]
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        neg_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
            for it in neg_prompts[:24]
        ]
        neg_enc = tokenizer(neg_strs, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device) if neg_strs else None

        noc_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
            for it in qa_items
        ]
        ctx_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": f"Reference Document:\n{it['context']}\n\n{it['user']}"}], add_generation_prompt=True, enable_thinking=False)
            for it in qa_items
        ]
        noc_enc = tokenizer(noc_strs, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        ctx_enc = tokenizer(ctx_strs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    finally:
        tokenizer.padding_side = prev_side

    # Helper to capture module inputs/outputs on target_layers in mini-batches (keeps VRAM small)
    def _collect_acts(enc, last_tok_only: bool = False, bs: int = 4):
        n_layers = len(get_layers(model))
        cap_in: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        cap_out: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        n_items = enc.input_ids.shape[0]
        for s in range(0, n_items, bs):
            e = min(n_items, s + bs)
            ids_b = enc.input_ids[s:e]
            msk_b = enc.attention_mask[s:e]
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
                            x = inp[0].detach()
                            y = out.detach()
                            cap_in.setdefault(key, []).append(slice_hook_activations(x, m_b, ar_b, li_b, last_tok_only))
                            cap_out.setdefault(key, []).append(slice_hook_activations(y, m_b, ar_b, li_b, last_tok_only))
                        return hk
                    hooks.append(mod.register_forward_hook(_mk_hk((l_idx, mod_name))))
            try:
                for l_idx in range(n_layers):
                    h = step_layer(model, l_idx, h, cm, pe, ple)
            finally:
                for hr in hooks:
                    hr.remove()
            del h, cm, pe, ple
        return (
            {k: torch.cat(v, dim=0) for k, v in cap_in.items()},
            {k: torch.cat(v, dim=0) for k, v in cap_out.items()},
        )

    cal_in, _ = _collect_acts(cal_enc, last_tok_only=False)
    neg_in, _ = _collect_acts(neg_enc, last_tok_only=True) if neg_enc is not None else ({}, {})
    noc_in, noc_out = _collect_acts(noc_enc, last_tok_only=True)
    _, ctx_out = _collect_acts(ctx_enc, last_tok_only=True)

    fitted = 0
    for (l_idx, mod_name), w in mgr.wrapped.items():
        if l_idx not in target_layers or (l_idx, mod_name) not in noc_in:
            continue
        dev = get_layer_device(model, l_idx)
        X_f = noc_in[(l_idx, mod_name)].to(dev)                         # [N_f, in_d]
        dY = (ctx_out[(l_idx, mod_name)] - noc_out[(l_idx, mod_name)]).to(dev)  # [N_f, out_d]
        X_c = cal_in[(l_idx, mod_name)].to(dev)
        in_d = X_f.shape[1]

        G = (X_f.T @ X_f) / max(X_f.shape[0], 1) + lam_cal * ((X_c.T @ X_c) / max(X_c.shape[0], 1))
        if (l_idx, mod_name) in neg_in:
            X_n = neg_in[(l_idx, mod_name)].to(dev)
            G = G + lam_neg * ((X_n.T @ X_n) / max(X_n.shape[0], 1))
        G = G + lam_reg * torch.eye(in_d, device=dev, dtype=torch.float32)

        rhs = (dY.T @ X_f) / max(X_f.shape[0], 1)  # [out_d, in_d]
        # Solve W * G = rhs -> G.T @ W.T = rhs.T
        W_delta = torch.linalg.solve(G, rhs.T).T
        U, S, Vh = torch.linalg.svd(W_delta, full_matrices=False)
        r_use = min(rank, S.shape[0])
        sq = torch.sqrt(S[:r_use].clamp(min=0.0))
        B = U[:, :r_use] * sq.unsqueeze(0)
        A = sq.unsqueeze(1) * Vh[:r_use, :]
        w.set_adapter(A, B, alpha=1.0)
        fitted += 1
        del X_f, dY, X_c, G, rhs, W_delta, U, S, Vh

    return mgr, {"method": "ZeroBackprop_NullRidge_SFT", "fitted_adapters": fitted, "wall_time_sec": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Method 2: O(1)-Depth Single-Layer Detached SFT (x_in.detach(), <= 4 terms)
# ---------------------------------------------------------------------------

def synthesize_o1_sft(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, str]],
    neg_prompts: List[Dict[str, str]],
    cal_texts: List[str],
    target_layers: List[int],
    device: str = "cuda:0",
    rank: int = 16,
    lora_alpha: float = 16.0,
    steps_per_layer: int = 20,
    lr: float = 1.5e-3,
    lambda_cal: float = 10.0,
    lambda_neg: float = 16.0,
    rev_w: float = 0.80,
    lambda_reg: float = 1e-3,
) -> Tuple[LoRAManager, Dict[str, object]]:
    """O(1)-depth Single-Layer Detached LoRA SFT with Reverse-Weighted Jeffreys KL (<= 4 loss terms)."""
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
        t_ids, t_msk, t_pos, t_tgt, t_cnt = _tokenize_sft_items(tokenizer, items, device, max_len=384)

        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        cal_enc = tokenizer(cal_texts[:16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        cal_lens = cal_enc.attention_mask.sum(dim=1).tolist()
        cal_pos = [[max(0, min(L - 1, int(k * L / 4))) for k in range(1, 4)] for L in cal_lens]

        neg_strs = [
            apply_chat_safe(tokenizer, [{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}], add_generation_prompt=True, enable_thinking=False)
            for it in neg_prompts[:24]
        ]
        neg_enc = tokenizer(neg_strs, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        neg_pos = [[int(L - 1)] for L in neg_enc.attention_mask.sum(dim=1).tolist()]
        tokenizer.padding_side = prev_side

        def _prep_and_run_to(ids, msk, end_l: int, bs: int = 4):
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

        def _run_from_to_logits_and_skip(H_in, cm, pe, ple, start_l: int, pos_list: List[List[int]], bs: int = 4):
            pts_in = []
            pts_fin = []
            for s in range(0, H_in.shape[0], bs):
                e = min(H_in.shape[0], s + bs)
                hc = H_in[s:e]
                pts_in.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_in.shape[0])
                for l_i in range(start_l, n_layers):
                    hc = step_layer(model, l_i, hc, cm_s, pe_s, ple_s)
                pts_fin.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
            p_in_all = torch.cat(pts_in, dim=0)
            p_fin_all = torch.cat(pts_fin, dim=0)
            skip_delta = (p_fin_all - p_in_all).detach()
            logits_chunks = []
            for s in range(0, p_fin_all.shape[0], 32):
                e = min(p_fin_all.shape[0], s + 32)
                logits_chunks.append(lm_head(hc_mixer(p_fin_all[s:e])).float().cpu())
            return skip_delta, torch.cat(logits_chunks, dim=0)

        H_t, cm_t, pe_t, ple_t = _prep_and_run_to(t_ids, t_msk, target_layers[0], bs=3)
        H_c, cm_c, pe_c, ple_c = _prep_and_run_to(cal_enc.input_ids, cal_enc.attention_mask, target_layers[0], bs=4)
        H_n, cm_n, pe_n, ple_n = _prep_and_run_to(neg_enc.input_ids, neg_enc.attention_mask, target_layers[0], bs=4)

        _, base_cal_logits = _run_from_to_logits_and_skip(H_c, cm_c, pe_c, ple_c, target_layers[0], cal_pos, bs=4)
        _, base_neg_logits = _run_from_to_logits_and_skip(H_n, cm_n, pe_n, ple_n, target_layers[0], neg_pos, bs=4)

    prev_l = target_layers[0]
    layer_logs = []

    for l_idx in target_layers:
        layer_dev = get_layer_device(model, l_idx)
        layer = get_layers(model)[l_idx]

        # Advance frozen hidden states from prev_l to l_idx under no_grad
        with torch.no_grad():
            if l_idx > prev_l:
                def _advance(H_cur, cm, pe, ple, bs: int):
                    out = []
                    for s in range(0, H_cur.shape[0], bs):
                        e = min(H_cur.shape[0], s + bs)
                        hc = H_cur[s:e]
                        cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                        for j in range(prev_l, l_idx):
                            hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                        out.append(hc.cpu())
                    return torch.cat(out, dim=0)

                H_t = _advance(H_t, cm_t, pe_t, ple_t, bs=3)
                H_c = _advance(H_c, cm_c, pe_c, ple_c, bs=4)
                H_n = _advance(H_n, cm_n, pe_n, ple_n, bs=4)

            def _skip_after_l(H_cur, cm, pe, ple, pos_list, bs: int):
                pts_after_l, pts_fin = [], []
                for s in range(0, H_cur.shape[0], bs):
                    e = min(H_cur.shape[0], s + bs)
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm, pe, ple, s, e, H_cur.shape[0])
                    hc = step_layer(model, l_idx, H_cur[s:e], cm_s, pe_s, ple_s)
                    pts_after_l.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                    for j in range(l_idx + 1, n_layers):
                        hc = step_layer(model, j, hc, cm_s, pe_s, ple_s)
                    pts_fin.append(_gather_positions(hc, pos_list[s:e]).to(head_dev))
                return (torch.cat(pts_fin, dim=0) - torch.cat(pts_after_l, dim=0)).detach()

            skip_t = _skip_after_l(H_t, cm_t, pe_t, ple_t, t_pos, bs=3)
            skip_c = _skip_after_l(H_c, cm_c, pe_c, ple_c, cal_pos, bs=4)
            skip_n = _skip_after_l(H_n, cm_n, pe_n, ple_n, neg_pos, bs=4)

        # Install trainable rank-16 LoRA on ONLY layer l_idx
        train_params: List[nn.Parameter] = []
        active_wrappers = []
        for (li, mname), w in mgr.wrapped.items():
            if li != l_idx:
                continue
            A = nn.Parameter((torch.randn(rank, w.in_features, device=layer_dev, dtype=torch.float32) * (1.0 / math.sqrt(w.in_features))).half())
            B = nn.Parameter(torch.zeros(w.out_features, rank, device=layer_dev, dtype=torch.float16))
            w.lora_A = A
            w.lora_B = B
            w.rank = rank
            w.alpha = lora_alpha / float(rank)
            w.active = True
            train_params.extend([A, B])
            active_wrappers.append(w)

        opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
        n_t = H_t.shape[0]
        bs_t = 3
        n_c = H_c.shape[0]
        n_c_pts = max(sum(len(p) for p in cal_pos), 1)
        n_n = H_n.shape[0]
        n_n_pts = max(sum(len(p) for p in neg_pos), 1)
        last_losses = {}

        for step in range(steps_per_layer):
            opt.zero_grad(set_to_none=True)
            # 1. Task loss (L_task) accumulated across mini-batches
            off_tgt = 0
            off_skip = 0
            total_ce_val = 0.0
            n_tok_total = max(t_tgt.shape[0], 1)
            for s in range(0, n_t, bs_t):
                e = min(n_t, s + bs_t)
                c_sum = sum(t_cnt[s:e])
                h_b = H_t[s:e].to(layer_dev)
                with single_layer_detached_context(h_b) as h_det:
                    cm_s, pe_s, ple_s = slice_layer_inputs(cm_t, pe_t, ple_t, s, e, n_t, layer_dev)
                    h_out = layer(
                        h_det, position_embeddings=pe_s, attention_mask=cm_s["indexed_attention"],
                        conv_mask=cm_s["linear_attention"], cache=None, ple_input_ids=ple_s,
                    )
                    pts = _gather_positions(h_out, t_pos[s:e]).to(head_dev) + skip_t[off_skip : off_skip + c_sum]
                    ce_acc = pts.new_zeros((), dtype=torch.float32)
                    for cs in range(0, pts.shape[0], 32):
                        ce_e = min(pts.shape[0], cs + 32)
                        lg = lm_head(hc_mixer(pts[cs:ce_e])).float()
                        ce_acc = ce_acc + F.cross_entropy(lg, t_tgt[off_tgt + cs : off_tgt + ce_e].to(head_dev), reduction="sum")
                    loss_t = ce_acc / float(n_tok_total)
                    loss_t.backward()
                    total_ce_val += float(loss_t.item())
                off_tgt += c_sum
                off_skip += c_sum

            # 2. Calibration KL (L_cal) mini-batched for O(1) VRAM
            off_c = 0
            total_cal_val = 0.0
            for s in range(0, n_c, 4):
                e = min(n_c, s + 4)
                c_cnt = sum(len(p) for p in cal_pos[s:e])
                with single_layer_detached_context(H_c[s:e].to(layer_dev)) as h_c_det:
                    cm_cs, pe_cs, ple_cs = slice_layer_inputs(cm_c, pe_c, ple_c, s, e, n_c, layer_dev)
                    h_c_out = layer(
                        h_c_det, position_embeddings=pe_cs, attention_mask=cm_cs["indexed_attention"],
                        conv_mask=cm_cs["linear_attention"], cache=None, ple_input_ids=ple_cs,
                    )
                    pts_c = _gather_positions(h_c_out, cal_pos[s:e]).to(head_dev) + skip_c[off_c : off_c + c_cnt]
                    lg_c = lm_head(hc_mixer(pts_c)).float()
                    b_c = base_cal_logits[off_c : off_c + c_cnt].to(head_dev)
                    p_b = F.softmax(b_c, dim=-1)
                    l_cal_mb = (p_b * (F.log_softmax(b_c, dim=-1) - F.log_softmax(lg_c, dim=-1))).sum(dim=-1).sum() / float(n_c_pts)
                    (lambda_cal * l_cal_mb).backward()
                    total_cal_val += float(l_cal_mb.item())
                off_c += c_cnt

            # 3. Reverse-Weighted Jeffreys KL Negative (L_neg) + 4. L_reg mini-batched for O(1) VRAM
            off_n = 0
            total_neg_val = 0.0
            for s in range(0, n_n, 4):
                e = min(n_n, s + 4)
                n_cnt = sum(len(p) for p in neg_pos[s:e])
                with single_layer_detached_context(H_n[s:e].to(layer_dev)) as h_n_det:
                    cm_ns, pe_ns, ple_ns = slice_layer_inputs(cm_n, pe_n, ple_n, s, e, n_n, layer_dev)
                    h_n_out = layer(
                        h_n_det, position_embeddings=pe_ns, attention_mask=cm_ns["indexed_attention"],
                        conv_mask=cm_ns["linear_attention"], cache=None, ple_input_ids=ple_ns,
                    )
                    pts_n = _gather_positions(h_n_out, neg_pos[s:e]).to(head_dev) + skip_n[off_n : off_n + n_cnt]
                    lg_n = lm_head(hc_mixer(pts_n)).float()
                    b_n = base_neg_logits[off_n : off_n + n_cnt].to(head_dev)
                    lp_bn = F.log_softmax(b_n, dim=-1)
                    lp_en = F.log_softmax(lg_n, dim=-1)
                    kl_fwd = (lp_bn.exp() * (lp_bn - lp_en)).sum(dim=-1).sum()
                    kl_rev = (lp_en.exp() * (lp_en - lp_bn)).sum(dim=-1).sum()
                    l_neg_mb = ((1.0 - rev_w) * kl_fwd + rev_w * kl_rev) / float(n_n_pts)
                    loss_step = lambda_neg * l_neg_mb
                    if s == 0:
                        l_reg = sum((p.float() ** 2).sum() for p in train_params)
                        loss_step = loss_step + lambda_reg * l_reg.to(head_dev)
                    loss_step.backward()
                    total_neg_val += float(l_neg_mb.item())
                off_n += n_cnt

            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            last_losses = {
                "ce": round(total_ce_val, 4),
                "cal_kl": round(total_cal_val, 5),
                "neg_jkl": round(total_neg_val, 5),
            }

        # Freeze trained LoRA on layer l_idx
        for w in active_wrappers:
            w.freeze_adapter()
        prev_l = l_idx
        layer_logs.append({"layer": l_idx, **last_losses})
        print(f"    [O1-SFT L{l_idx}] {last_losses}", flush=True)

    return mgr, {
        "method": "O1_ResSkip_RevKL_SFT",
        "target_layers": target_layers,
        "layer_logs": layer_logs,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["bio_logic", "pop_culture", "code_api"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--regime", choices=["zero_bp", "o1_sft", "both"], default="both")
    parser.add_argument("--steps", type=int, default=18)
    args = parser.parse_args()

    # Load cartography targets if available
    sft_layers = list(DEFAULT_SFT_LAYERS)
    for fn in ("phase1_anatomy_cartography_dual_t4.json", "phase1_anatomy_cartography_single_t4.json"):
        p = LAB_DIR / fn
        if p.exists():
            sft_layers = json.loads(p.read_text()).get("recommended_targets", {}).get("sft", sft_layers)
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
            print(f"\n=== Phase 2 SFT | domain={domain} seed={seed} layers={sft_layers} ===", flush=True)
            with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb):
                items, neg_prompts, ext_stats = extract_qwen4_training_items(
                    model, tok, batch["doc_text"], device="cuda:0",
                    mock_module_name=batch.get("mock_module_name"),
                    mock_module_source=batch.get("mock_module_source"),
                )

            if args.regime in ("zero_bp", "both"):
                with NoBackpropGuard(model, regime="no_grad", static_vram_mb=static_mb) as g_z:
                    mgr_z, diag_z = synthesize_zero_bp_ridge_sft(model, tok, items, neg_prompts, cal_texts, sft_layers, "cuda:0")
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

            if args.regime in ("o1_sft", "both"):
                with NoBackpropGuard(model, regime="single_layer_isolated", static_vram_mb=static_mb) as g_o:
                    mgr_o, diag_o = synthesize_o1_sft(
                        model, tok, items, neg_prompts, cal_texts, sft_layers, "cuda:0", steps_per_layer=args.steps
                    )
                dom_o = evaluate_domain(model, tok, domain, seed, device="cuda:0", lora_manager=mgr_o)
                ret_o = evaluate_shared_retention(model, tok, kl_texts, device="cuda:0", lora_manager=mgr_o)
                ckpt_p = ckpt_dir / f"qwen4_{domain}_s{seed}.pt"
                torch.save({"state": mgr_o.export_state_dict(), "layers": sft_layers}, ckpt_p)
                rec_o = {
                    "phase": "phase2_sft", "method": "O1_ResSkip_RevKL_SFT", "mode": meta["device_mode"],
                    "domain": domain, "seed": seed, "domain_metrics": dom_o, "retention_metrics": ret_o,
                    "overhead_mb": round(g_o.metrics.activation_vram_overhead_mb, 2),
                    "wall_sec": round(g_o.metrics.wall_time_sec, 2), "diag": diag_o, "ckpt": str(ckpt_p),
                }
                log_experiment_jsonl(rec_o)
                summary.append(rec_o)
                print("  [O1-SFT]", dom_o, ret_o, f"ovh={rec_o['overhead_mb']}MB", flush=True)
                mgr_o.uninstall()
                cleanup_cuda()

            out_path = LAB_DIR / f"phase2_sft_summary_{meta['device_mode']}.json"
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_path = LAB_DIR / f"phase2_sft_summary_{meta['device_mode']}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[phase2] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
