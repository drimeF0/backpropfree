"""Six mechanisms explored with the same frozen backbone and evaluator."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time

import torch
from torch.nn import functional as F

from breadth_lab.adapters import (
    RoutedHooks, basis, capture_memory, document_sections, fit_adapter, layer_trace,
    paired_traces, projection, ridge, set_adapter,
)
from breadth_lab.common import chunked_kl, evaluate, token_loss, training_tokens
from guards import LoRAManager
from unified_model_utils import get_layers
from universal_sandbox import run_code_in_sandbox


NAMES = {
    1: "subspace_mezo",
    2: "routed_micro_lora",
    3: "spectral_nes",
    4: "associative_memory",
    5: "doc_to_lora",
    6: "context_ridge",
}


def manager_for(model):
    manager = LoRAManager(model, target_modules=("o_proj",))
    manager.install()
    return manager


def distinct_items(items, n, offset=0):
    ordered = sorted(items, key=lambda it: it.get("mode") == "raw_cont")
    if not ordered:
        raise ValueError("No training items extracted")
    if offset:
        return (ordered[offset:] + ordered[:offset])[:n]
    return ordered[:n]


def parallel_pair(pool, left, right):
    if pool is None:
        return left(), right()
    first = pool.submit(left)
    second = pool.submit(right)
    return first.result(), second.result()


def margin(model, tokenizer, pairs):
    input_device = str(model.get_input_embeddings().weight.device)
    prompts = evaluate.format_prompts(tokenizer, [p["prompt"] for p in pairs], evaluate.SYS_COT)
    win = evaluate.compute_conditional_logps(
        model, tokenizer, prompts, [p["chosen"] for p in pairs], input_device, batch_size=2
    )
    lose = evaluate.compute_conditional_logps(
        model, tokenizer, prompts, [p["rejected"] for p in pairs], input_device, batch_size=2
    )
    return torch.tensor(win) - torch.tensor(lose)


@torch.no_grad()
def mezo(model, tokenizer, spec, batch, items, layers, seed, replica):
    managers = [manager_for(m) for m in (model, replica) if m is not None]
    layers = layers[:4]
    random = torch.Generator().manual_seed(seed)
    rank = 4
    factors = []
    state = []
    for layer in layers:
        proj = projection(model, layer)
        a = F.normalize(torch.randn((rank, proj.in_features), generator=random), dim=1)
        factors.append(a)
        state.append(torch.zeros(proj.out_features, rank))

    def install(mgr, values):
        for layer, a, b in zip(layers, factors, values):
            set_adapter(mgr, layer, a, b)

    def loss(i, mgr, values, objective):
        worker = model if i == 0 else replica
        with torch.no_grad(), torch.cuda.device(worker.get_input_embeddings().weight.device):
            install(mgr, values)
            return float(objective(worker))

    token_batches = training_tokens(tokenizer, distinct_items(items, 16))
    peer_tokenizer = deepcopy(tokenizer) if replica is not None else None
    refs = margin(model, tokenizer, batch["pref_train"][:4]) if batch["pref_train"] else None
    base_score = token_loss(model, token_batches[0])
    deltas = []
    objectives = []
    eps = 0.015
    used_parallel = len(managers) == 2
    pool = ThreadPoolExecutor(max_workers=2) if used_parallel else None
    try:
        for step in range(12):
            z = [torch.randn(b.shape, generator=random) for b in state]
            plus = [b + eps * d for b, d in zip(state, z)]
            minus = [b - eps * d for b, d in zip(state, z)]
            if refs is not None and step >= 8:
                pairs = batch["pref_train"][:4]

                def objective(worker):
                    tok = tokenizer if worker is model else peer_tokenizer
                    score = F.softplus(-0.1 * (margin(worker, tok, pairs) - refs)).mean()
                    return score.item()

                objectives.append("dpo")
            else:
                tokens = token_batches[step % len(token_batches)]

                def objective(worker):
                    return token_loss(worker, tokens)

                objectives.append("sft")
            neg_worker = 1 if used_parallel else 0
            hi, lo = parallel_pair(
                pool,
                lambda: loss(0, managers[0], plus, objective),
                lambda: loss(neg_worker, managers[neg_worker], minus, objective),
            )
            deltas.append(hi - lo)
            direction = max(-1.0, min(1.0, (hi - lo) / (2 * eps)))
            for b, d in zip(state, z):
                b.add_(d, alpha=-0.009 * direction)
        install(managers[0], state)
        return managers[0], {
            "loss_terms": 2 if refs is not None else 1, "steps": len(deltas),
            "finite_differences": deltas, "objectives": objectives, "dual_workers": used_parallel,
            "optimized_parameters": sum(b.numel() for b in state),
            "first_batch_nll_base": base_score,
            "first_batch_nll_edited": token_loss(model, token_batches[0]),
        }
    except BaseException:
        managers[0].uninstall()
        raise
    finally:
        if pool:
            pool.shutdown()
            managers[1].uninstall()


@torch.no_grad()
def micro_bank(model, tokenizer, batch, items, layer, calibration):
    sections = document_sections(tokenizer, batch["doc_text"], length=240)
    ordered = distinct_items(items, 36)
    item_tokens = [set(tokenizer.encode(it["user"], add_special_tokens=False)) for it in ordered]
    section_tokens = [set(tokenizer.encode(section, add_special_tokens=False)) for section in sections]
    assignments = [[] for _ in sections]
    for item, tokens in zip(ordered, item_tokens):
        idx = max(range(len(sections)), key=lambda i: len(tokens & section_tokens[i]) / max(1, len(tokens)))
        assignments[idx].append(item)
    keys, bank = [], []
    for section, records in zip(sections, assignments):
        if not records:
            continue
        traces = list(paired_traces(model, tokenizer, records[:3], section, layer))
        a, b = fit_adapter(traces, 2)
        bank.append((a.half(), (b * 0.75).half()))
        keys.append(section + "\n" + "\n".join(it["user"] for it in records[:3]))
    router = RoutedHooks(model, tokenizer, keys, calibration, quantile=1.0)
    router.install_bank(projection(model, layer), bank)
    return router, {"loss_terms": 0, "experts": len(bank), "rank": 2,
                    "threshold": router.threshold, "layer": layer}


@torch.no_grad()
def associative_memory(model, tokenizer, batch, layer, calibration):
    sections = document_sections(tokenizer, batch["doc_text"], length=240)
    memories = [capture_memory(model, tokenizer, section, layer) for section in sections]
    router = RoutedHooks(model, tokenizer, sections, calibration)
    router.install_memory(get_layers(model)[layer], memories, scale=0.15)
    return router, {"loss_terms": 0, "sections": len(sections), "layer": layer,
                    "memory_tokens": sum(len(k) for k, v in memories), "threshold": router.threshold}


@torch.no_grad()
def verifiable_reward(model, tokenizer, batch):
    tasks = batch["rl_train_tasks"][:3]
    is_code = bool(batch.get("mock_module_source"))
    sys = evaluate.SYS_CODE if is_code else evaluate.SYS_COT
    texts = [task["prompt"] if is_code else task["q"] for task in tasks]
    prompts = evaluate.format_prompts(tokenizer, texts, sys)
    device = str(model.get_input_embeddings().weight.device)
    preds = evaluate.batched_greedy_generate(
        model, tokenizer, prompts, device, batch_size=3, max_new_tokens=144 if is_code else 96
    )
    if is_code:
        passed = [
            run_code_in_sandbox(pred, task["test_code"], task["fn_name"],
                                batch["mock_module_name"], batch["mock_module_source"]).passed
            for pred, task in zip(preds, tasks)
        ]
    else:
        passed = [evaluate.check_patterns(pred, task["patterns"], task.get("require_all"))
                  for pred, task in zip(preds, tasks)]
    return sum(passed) / len(passed)


@torch.no_grad()
def spectral_nes(model, tokenizer, batch, items, layer, calibration, seed, replica):
    traces = list(paired_traces(model, tokenizer, distinct_items(items, 8), batch["doc_text"], layer))
    x, y = (torch.cat(parts) for parts in zip(*traces))
    rank = min(8, len(x))
    a, out = basis(x, rank).cpu(), basis(y, rank).T.cpu()
    values = torch.zeros((rank, rank))
    manager = manager_for(model)
    other = manager_for(replica) if replica is not None else None
    pool = ThreadPoolExecutor(max_workers=2) if other is not None else None
    peer_tokenizer = deepcopy(tokenizer) if replica is not None else None
    random = torch.Generator().manual_seed(seed + 53)
    sigma = 0.12

    @torch.no_grad()
    def fitness(worker, mgr, coefficients):
        device = worker.get_input_embeddings().weight.device
        with torch.cuda.device(device):
            set_adapter(mgr, layer, a, out @ coefficients)
            tok = tokenizer if worker is model else peer_tokenizer
            reward = verifiable_reward(worker, tok, batch)
            kl = chunked_kl(worker, tok, calibration[:1], str(device), mgr, max_length=96)
            return reward - 0.1 * kl, reward, kl

    trace = []
    try:
        best = values.clone()
        base = fitness(model, manager, best)
        best_score = base[0]
        for _ in range(2):
            updates = []
            for _ in range(2):
                z = torch.randn(values.shape, generator=random)
                plus, minus = values + sigma * z, values - sigma * z
                hi, lo = parallel_pair(
                    pool,
                    lambda: fitness(model, manager, plus),
                    lambda: fitness(replica, other, minus) if other else fitness(model, manager, minus),
                )
                trace.extend([hi, lo])
                for candidate, result in ((plus, hi), (minus, lo)):
                    if result[0] > best_score:
                        best, best_score = candidate.clone(), result[0]
                updates.append((hi[0] - lo[0]) * z / (2 * sigma))
            values += 0.15 * torch.stack(updates).mean(0)
        final = fitness(model, manager, best)
        return manager, {"loss_terms": 0, "dimensions": rank**2, "fitness_components": ["reward", "KL"],
                         "evaluations": trace, "train_reward_base": base[1],
                         "train_reward_selected": final[1], "layer": layer, "dual_workers": bool(other)}
    except BaseException:
        manager.uninstall()
        raise
    finally:
        if pool:
            pool.shutdown()
            other.uninstall()


@torch.no_grad()
def context_ridge(model, tokenizer, batch, items, layer):
    traces = list(paired_traces(model, tokenizer, distinct_items(items, 18), batch["doc_text"], layer))
    a, b = fit_adapter(traces, 8)
    manager = manager_for(model)
    set_adapter(manager, layer, a, b * 0.75)
    return manager, {"loss_terms": 0, "rank": len(a), "layer": layer,
                     "fit_tokens": sum(len(x) for x, _ in traces)}


def document_vector(key):
    return F.normalize(key.float().mean(0), dim=0)


@torch.no_grad()
def train_meta_projector(model, tokenizer, calibration, layer):
    prepared = []
    for text in calibration:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 64:
            continue
        doc = tokenizer.decode(ids[:128])
        continuation = tokenizer.decode(ids[min(128, len(ids) - 24):][:48])
        # The generic prefix is a synthetic document, the observed text is its completion.
        plain = evaluate.format_prompts(tokenizer, ["Continue the dialogue."], evaluate.SYS_QA)[0]
        context = evaluate.format_prompts(
            tokenizer, ["Continue the dialogue."], evaluate.SYS_QA, prefix_context=doc
        )[0]
        x, h = layer_trace(model, tokenizer, plain, continuation, layer)
        _, ht = layer_trace(model, tokenizer, context, continuation, layer)
        key, _ = capture_memory(model, tokenizer, doc, layer)
        prepared.append((document_vector(key), x, ht - h))
    if len(prepared) < 2:
        raise RuntimeError("Need at least two generic meta-training documents")
    rank = 8
    a = basis(torch.cat([x for _, x, _ in prepared]), rank)
    out = basis(torch.cat([y for _, _, y in prepared]), rank)
    feature = basis(torch.stack([k for k, _, _ in prepared]), min(24, len(prepared)))
    encodings, coefficients = [], []
    for k, x, y in prepared:
        encodings.append(k @ feature.T)
        coefficients.append(ridge(x @ a.T, y @ out.T).flatten())
    mapping = ridge(torch.stack(encodings), torch.stack(coefficients), penalty=0.25)
    return a, out, feature, mapping, len(prepared)


@torch.no_grad()
def doc_to_lora(model, tokenizer, batch, layer, projector):
    a, out, feature, mapping, n = projector
    start = time.monotonic()
    # A single encoder pass supplies the document representation for the meta-projector.
    ids = tokenizer.encode(batch["doc_text"], add_special_tokens=False)
    doc = tokenizer.decode(ids[:2048])
    key, _ = capture_memory(model, tokenizer, doc, layer, n_slots=32)
    coefficients = ((document_vector(key) @ feature.T) @ mapping).reshape(len(a), len(out))
    manager = manager_for(model)
    set_adapter(manager, layer, a, (coefficients @ out).T)
    torch.cuda.synchronize(a.device)
    return manager, {"loss_terms": 0, "rank": len(a), "layer": layer, "meta_train_docs": n,
                     "compile_sec": time.monotonic() - start, "doc_tokens": min(len(ids), 2048)}
