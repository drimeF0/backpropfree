"""No-gradient low-rank fitting, routing, and associative residual hooks."""

from collections import Counter

import torch
from torch.nn import functional as F

from guards import LoRAManager
from unified_model_utils import get_layers, get_text_model, apply_chat_safe
from universal_eval import safe_svd_lowrank


def set_adapter(manager, layer, a, b):
    manager.set_layer_adapter(layer, "o_proj", a, b)


def projection(model, layer):
    return get_layers(model)[layer].self_attn.o_proj


def ridge(x, y, penalty=0.1):
    scale = x.square().sum().clamp_min(1e-8) / x.shape[1]
    gram = x.T @ x
    gram.diagonal().add_(penalty * scale)
    # CUDA 13 cuSOLVER does not provide the solve kernel on the Kaggle T4.
    return torch.linalg.solve(gram.cpu(), (x.T @ y).cpu()).to(x.device)


def basis(samples, rank):
    return safe_svd_lowrank(samples.float(), q=rank, niter=2)[2].T.contiguous()


def prompt(tokenizer, item, prefix=None):
    question = item["user"]
    if prefix is not None:
        question = f"Reference document:\n{prefix}\n\n{question}"
    return apply_chat_safe(tokenizer, [{"role": "system", "content": item["sys"]},
                                       {"role": "user", "content": question}])


def document_sections(tokenizer, doc, length=176):
    ids = tokenizer.encode(doc, add_special_tokens=False)
    return [tokenizer.decode(ids[i:i+length]) for i in range(0, len(ids), length)]


@torch.no_grad()
def layer_trace(model, tokenizer, rendered, response, layer_index, max_tokens=1100):
    """Capture the attention projection input and its decoder layer output."""
    layer = get_layers(model)[layer_index]
    result = {}

    def save_input(_, args):
        result["input"] = args[0]

    def save_output(_, args, output):
        result["output"] = output[0] if isinstance(output, tuple) else output

    hooks = [projection(model, layer_index).register_forward_pre_hook(save_input),
             layer.register_forward_hook(save_output)]
    p = tokenizer.encode(rendered, add_special_tokens=False)
    r = tokenizer.encode(response, add_special_tokens=False)[:72]
    if not p or not r:
        raise ValueError("Training trace requires a nonempty prompt and answer")
    ids = torch.tensor([p[-(max_tokens - len(r)):] + r], device="cuda:0")
    try:
        get_text_model(model)(input_ids=ids, use_cache=False)
        return tuple(result[key][0, -(len(r)+1):-1].float().clone() for key in ("input", "output"))
    finally:
        for hook in hooks:
            hook.remove()


def paired_traces(model, tokenizer, items, document, layer):
    for item in items:
        x, h = layer_trace(model, tokenizer, prompt(tokenizer, item), item["target"], layer)
        _, teacher = layer_trace(model, tokenizer, prompt(tokenizer, item, document), item["target"], layer)
        yield x, teacher.to(h.device) - h


def fit_adapter(traces, rank):
    x = torch.cat([p[0] for p in traces])
    y = torch.cat([p[1] for p in traces])
    rank = min(rank, x.shape[0], y.shape[0])
    a = basis(x, rank)
    b = ridge(x @ a.T, y).T
    return a, b


class RoutedHooks:
    """Routes on frozen TF-IDF cosine keys and retains the route during decoding."""

    def __init__(self, model, tokenizer, keys, calibration, quantile=0.95):
        self.handles = []
        self.route = None
        self.active = True
        self.wrapped = {"hooks": self}
        self.hits = 0
        self.seen = 0
        self.device = model.get_input_embeddings().weight.device
        all_ids = [tokenizer.encode(s, add_special_tokens=False) for s in keys]
        vocabulary = sorted(set().union(*map(set, all_ids)))
        cal_ids = [tokenizer.encode(s, add_special_tokens=False) for s in calibration]
        df = Counter(tok for row in cal_ids for tok in set(row))
        weight = torch.tensor([((1 + len(cal_ids)) / (1 + df[tok])) for tok in vocabulary],
                              device=self.device).log1p()
        self.lookup = torch.zeros(len(tokenizer), dtype=torch.long, device=self.device)
        self.lookup[vocabulary] = torch.arange(1, len(vocabulary)+1, device=self.device)
        self.weight = F.pad(weight, (1, 0))
        self.weight[0] = 0
        self.key_matrix = self._vectors(all_ids)
        negatives = self._vectors(cal_ids) @ self.key_matrix.T
        cutoff = torch.quantile(negatives.max(1).values, quantile).item()
        self.threshold = max(0.18, cutoff)
        self.handles.append(model.get_input_embeddings().register_forward_pre_hook(self._route))

    def _vectors(self, rows):
        result = torch.zeros((len(rows), self.weight.numel()), device=self.device)
        for i, row in enumerate(rows):
            ids = torch.as_tensor(row, device=self.device, dtype=torch.long)
            result[i, self.lookup[ids].unique()] = 1
        return F.normalize(result * self.weight, dim=1)

    def _route(self, _module, args):
        ids = args[0]
        if not self.active or ids.shape[-1] == 1:
            return
        bins = self.lookup[ids.clamp(max=self.lookup.numel()-1)]
        query = torch.zeros((len(ids), self.weight.numel()), device=self.device)
        query.scatter_(1, bins, 1)
        scores = F.normalize(query * self.weight, dim=1) @ self.key_matrix.T
        best, route = scores.max(1)
        self.route = torch.where(best > self.threshold, route, -1)
        self.hits += int((self.route >= 0).sum())
        self.seen += len(ids)

    def _dispatch(self, args, output, adapters, update):
        if not self.active or self.route is None or len(self.route) != len(output):
            return output
        result = output.clone()
        route = self.route.to(output.device)
        for index, adapter in enumerate(adapters):
            rows = route == index
            if rows.any():
                result[rows] += update(args[0][rows], output[rows], adapter)
        return result

    def install_bank(self, module, adapters):
        def delta(x, output, adapter):
            a, b = adapter
            return F.linear(F.linear(x.to(a.dtype), a), b).to(output.dtype)

        def apply(_module, args, output):
            return self._dispatch(args, output, adapters, delta)

        self.handles.append(module.register_forward_hook(apply))

    def install_memory(self, module, memories, scale):
        def delta(_x, output, memory):
            key, value = memory
            query = F.normalize(output.float(), dim=-1).to(key.dtype)
            attention = (10 * (query @ key.T)).softmax(-1)
            return (scale * (attention @ value)).to(output.dtype)

        def apply(_module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            edited = self._dispatch(args, hidden, memories, delta)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        self.handles.append(module.register_forward_hook(apply))

    def uninstall(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@torch.no_grad()
def capture_memory(model, tokenizer, section, layer_index, n_slots=16):
    layer = get_layers(model)[layer_index]
    holder = []

    def save(_, args, output):
        holder.append(output[0] if isinstance(output, tuple) else output)

    hook = layer.register_forward_hook(save)
    try:
        tokens = tokenizer(section, return_tensors="pt").to("cuda:0")
        get_text_model(model)(**tokens, use_cache=False)
    finally:
        hook.remove()
    h = holder[0][0]
    compressed = torch.stack([chunk.float().mean(0) for chunk in h.chunk(n_slots)])
    values = compressed - compressed.mean(0, keepdim=True)
    return F.normalize(compressed, dim=-1).half(), values.half()
