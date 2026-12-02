"""Shared loading, evaluation, and document preparation for breadth experiments."""

import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

from eval_harness import disable_adapters_ctx
from model_loader import MODEL_ID, load_ornith_8bit
from unified_model_utils import SMALL_MODEL_ID, detect_model_spec, get_text_model, get_lm_head
import universal_benchmark as benchmark
import universal_eval as evaluate
import universal_sft as sft


LAB = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent
LOG = LAB / "experiments_breadth.jsonl"
SEED = 42
DOMAINS = ("code_api", "bio_logic", "pop_culture")


def log_record(record):
    line = json.dumps(record, allow_nan=False, sort_keys=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load_model(setup, gpu=0):
    if setup == "8bit" and gpu == 0:
        model, tokenizer = load_ornith_8bit(use_saved_quantized=False, save_quantized=False)
    else:
        small = setup == "small"
        model_id = SMALL_MODEL_ID if small else MODEL_ID
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        cls = AutoModelForCausalLM if small else Qwen3_5ForConditionalGeneration
        if small or setup == "8bit":
            placement = {"": gpu}
        else:
            placement = {
                "model.visual": 1,
                "model.language_model.embed_tokens": 0,
                "model.language_model.rotary_emb": 0,
                "model.language_model.norm": 1,
                "lm_head": 1,
            }
            placement.update({f"model.language_model.layers.{i}": int(i >= 18) for i in range(32)})
        kwargs = {}
        if setup == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_skip_modules=["lm_head"]
            )
        model = cls.from_pretrained(model_id, dtype=torch.float16, device_map=placement, **kwargs)
        if not small and hasattr(model.model, "visual"):
            del model.model.visual
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval().requires_grad_(False)
    torch.cuda.empty_cache()
    spec = detect_model_spec(model, static_vram_mb=torch.cuda.memory_allocated() / 2**20)
    return model, tokenizer, spec


def setup_evaluation(setup):
    # Isolate evaluator caches. Quantized and FP16 references are distinct.
    eval_cache = WORK / f"eval_{setup}"
    eval_cache.mkdir(exist_ok=True)
    evaluate.LAB_DIR = eval_cache
    original_generate = evaluate.batched_greedy_generate

    def matched_batches(*args, batch_size=4, **kwargs):
        return original_generate(*args, batch_size=min(4, batch_size), **kwargs)

    evaluate.batched_greedy_generate = matched_batches
    evaluate.compute_heldout_kl_safe = chunked_kl


@torch.no_grad()
def chunked_kl(model, tokenizer, kl_texts, device, lora_manager=None, batch_size=2,
               max_length=256, tok_chunk=64):
    head = get_lm_head(model)
    text = get_text_model(model)
    total = 0.0
    count = 0
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for i in range(0, len(kl_texts), min(batch_size, 2)):
            batch = kl_texts[i:i + min(batch_size, 2)]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=max_length).to(device)
            with disable_adapters_ctx(model, lora_manager):
                base = text(**enc, use_cache=False).last_hidden_state
            edited = text(**enc, use_cache=False).last_hidden_state
            base = base[enc.attention_mask.to(base.device).bool()]
            edited = edited[enc.attention_mask.to(edited.device).bool()]
            for a, b in zip(base.split(tok_chunk), edited.split(tok_chunk)):
                lp = head(a.to(head.weight.device)).float().log_softmax(-1)
                ep = head(b.to(head.weight.device)).float().log_softmax(-1)
                total += (lp.exp() * (lp - ep)).sum().item()
                count += len(a)
    finally:
        tokenizer.padding_side = prev_side
    return max(0.0, total / max(1, count))


def training_items(model, tokenizer, spec, batch, setup):
    key = hashlib.sha256(batch["doc_text"].encode()).hexdigest()[:12]
    cache = WORK / f"items_{setup}_{key}.json"
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if cache.exists():
            return json.loads(cache.read_text())
        mock = {k: batch.get(k) for k in ("mock_module_name", "mock_module_source")}
        items, stats = sft.self_extract_from_document(
            model, tokenizer, spec, batch["doc_text"], "cuda:0", use_cache=False, **mock
        )
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(items))
        temp.replace(cache)
        print("Training items", setup, key, stats, flush=True)
        return items


def training_tokens(tokenizer, items):
    return [sft._tokenize_sft_items(tokenizer, items[i:i+2], "cuda:0", max_seq_len=288)
            for i in range(0, len(items), 2)]


@torch.no_grad()
def token_loss(model, tokens):
    ids, mask, positions, targets = tokens
    device = model.get_input_embeddings().weight.device
    ids, mask = ids.to(device), mask.to(device)
    hidden = get_text_model(model)(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    chosen = torch.cat([hidden[i, pos] for i, pos in enumerate(positions)])
    head = get_lm_head(model)
    total = 0.0
    for part, target in zip(chosen.split(32), targets.split(32)):
        logits = head(part.to(head.weight.device)).float()
        total += F.cross_entropy(logits, target.to(logits.device), reduction="sum").item()
    return total / len(targets)


def assigned_gpus():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")


def peaks():
    return [round(torch.cuda.max_memory_allocated(i) / 2**20, 1) for i in range(torch.cuda.device_count())]


def reset_peaks():
    torch.cuda.init()
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def load_calibration(tokenizer, setup, n_kl):
    scale = "small" if setup == "small" else "large"
    # Keep any newly prepared small-model calibration dataset under breadth_lab.
    old_lab = benchmark.LAB_DIR
    if scale == "small":
        benchmark.LAB_DIR = WORK
    try:
        return benchmark.load_smoltalk_disjoint(tokenizer, scale, n_cal=32, n_kl=n_kl)
    finally:
        benchmark.LAB_DIR = old_lab


def evaluate_cell(model, tokenizer, spec, domain, seed, batch, kl_texts, manager, dpo=True):
    def gate():
        return (manager.hits, manager.seen) if hasattr(manager, "hits") else None

    def gate_delta(before, after):
        if before is None:
            return {}
        return {"hits": after[0] - before[0], "examples": after[1] - before[1]}

    gate_before = gate()
    results = evaluate.evaluate_domain(model, tokenizer, spec, domain, seed, "cuda:0", lora_manager=manager)
    gate_domain = gate()
    if manager is None:
        reference = evaluate.get_shared_base_reference(model, tokenizer, spec, "cuda:0")
        suite = benchmark.get_shared_retention_suite()
        fact, code = reference["base_real_fact_acc"], reference["base_real_code_acc"]
        n_fact, n_code = (len(suite[key]) for key in ("real_fact_anchors", "real_code_anchors"))
        retention = {
            "real_anchors_acc": round((fact * n_fact + code * n_code) / (n_fact + n_code), 4),
            "real_fact_acc": fact, "real_code_acc": code,
            "general_qa_raw_acc": reference["base_general_qa_acc"],
            "retention_acc": 1.0, "kl_div": 0.0,
        }
    else:
        retention = evaluate.evaluate_shared_retention(
            model, tokenizer, spec, kl_texts, "cuda:0", lora_manager=manager
        )
    gate_retention = gate()
    pref = {}
    if dpo and batch["pref_eval"]:
        pref = evaluate.evaluate_dpo_preferences(
            model, tokenizer, spec, batch["pref_eval"], "cuda:0", lora_manager=manager
        )
    scores = {"domain_eval": results, "retention": retention, "preference": pref}
    if gate_before is not None:
        scores["gate"] = {
            "domain": gate_delta(gate_before, gate_domain),
            "retention_including_kl": gate_delta(gate_domain, gate_retention),
            "preference": gate_delta(gate_retention, gate()),
        }
    return scores


def audit():
    hash_value = hashlib.sha256((LAB / "skill_cartography.json").read_bytes()).hexdigest()
    result = benchmark.verify_benchmark_integrity()
    log_record({"iteration": 0, "paradigm": "audit", "status": "ok" if result["ok"] else "failed",
                "benchmark": result, "cartography_sha256": hash_value,
                "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "full_backprop": False})
    if not result["ok"]:
        raise RuntimeError("Benchmark integrity failed")
