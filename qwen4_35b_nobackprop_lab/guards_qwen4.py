"""Programmatic No-Backprop Guards, Multi-GPU VRAM Benchmarking, and Rank<=16 GGUF LoRA Utilities."""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen4_gguf_loader import COMPUTE_DTYPE, get_layers

MAX_LORA_RANK = 16


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()


def measure_static_vram_mb(model: Optional[nn.Module] = None) -> float:
    cleanup_cuda()
    if not torch.cuda.is_available():
        return 0.0
    total = sum(torch.cuda.memory_allocated(g) for g in range(torch.cuda.device_count()))
    return float(total / (1024.0 ** 2))


def measure_per_gpu_allocated_mb() -> List[float]:
    if not torch.cuda.is_available():
        return []
    return [float(torch.cuda.memory_allocated(g) / (1024.0 ** 2)) for g in range(torch.cuda.device_count())]


def _get_module_device(mod: nn.Module) -> torch.device:
    if hasattr(mod, "weight_device"):
        return mod.weight_device
    if hasattr(mod, "weight") and mod.weight is not None:
        return mod.weight.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


@dataclass
class SynthesisMetrics:
    peak_vram_mb: float = 0.0
    static_vram_mb: float = 0.0
    activation_vram_overhead_mb: float = 0.0
    per_gpu_peak_mb: List[float] = field(default_factory=list)
    wall_time_sec: float = 0.0
    uses_full_backprop: bool = False
    regime: str = "no_grad_closed_form"
    backbone_grad_disabled_verified: bool = False
    max_single_layer_grad_verified: bool = True
    extra: Dict[str, float] = field(default_factory=dict)


class NoBackpropGuard:
    """Enforces zero full-model backprop across 1 or 2 T4 GPUs and measures exact peak VRAM & wall time."""

    def __init__(
        self,
        model: nn.Module,
        regime: str = "no_grad",
        static_vram_mb: Optional[float] = None,
        max_overhead_bytes: Optional[int] = None,
    ) -> None:
        if regime not in ("no_grad", "single_layer_isolated"):
            raise ValueError(f"Unsupported candidate regime: {regime}")
        self.model = model
        self.regime = regime
        self.static_vram_mb = (
            static_vram_mb if static_vram_mb is not None else measure_static_vram_mb(model)
        )
        self.metrics = SynthesisMetrics(
            static_vram_mb=self.static_vram_mb,
            uses_full_backprop=False,
            regime=regime,
        )
        self._no_grad_ctx = None
        self.max_overhead_bytes = max_overhead_bytes
        self._layer_checks = []
        self._start_time = 0.0
        self._saved_req_grad: List[Tuple[nn.Parameter, bool]] = []

    def __enter__(self) -> "NoBackpropGuard":
        cleanup_cuda()
        self._saved_req_grad = []
        for p in self.model.parameters():
            self._saved_req_grad.append((p, p.requires_grad))
            p.requires_grad_(False)

        if torch.cuda.is_available():
            for g in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(g)

        self._no_grad_ctx = torch.no_grad()
        self._no_grad_ctx.__enter__()
        assert not torch.is_grad_enabled(), "Backbone guard failed: grad is still enabled!"
        self.metrics.backbone_grad_disabled_verified = True

        def check_input(module, args):
            if torch.is_grad_enabled():
                if self.regime == "no_grad" or not args or args[0].requires_grad:
                    raise RuntimeError("Guard detected gradient flow through the backbone")

        for layer in get_layers(self.model):
            self._layer_checks.append(layer.register_forward_pre_hook(check_input))
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if torch.cuda.is_available():
            per_gpu = []
            for g in range(torch.cuda.device_count()):
                torch.cuda.synchronize(g)
                per_gpu.append(float(torch.cuda.max_memory_allocated(g) / (1024.0 ** 2)))
            peak_mb = sum(per_gpu)
        else:
            per_gpu = []
            peak_mb = 0.0
        elapsed = time.perf_counter() - self._start_time

        if self._no_grad_ctx is not None:
            self._no_grad_ctx.__exit__(exc_type, exc_val, exc_tb)

        for handle in self._layer_checks:
            handle.remove()
        self._layer_checks.clear()
        for p, prev in self._saved_req_grad:
            p.requires_grad_(prev)

        self.metrics.peak_vram_mb = peak_mb
        self.metrics.per_gpu_peak_mb = per_gpu
        self.metrics.activation_vram_overhead_mb = max(0.0, peak_mb - self.static_vram_mb)
        self.metrics.wall_time_sec = elapsed
        if exc_type is None and self.max_overhead_bytes is not None:
            if self.metrics.activation_vram_overhead_mb * (2 ** 20) > self.max_overhead_bytes:
                raise RuntimeError(
                    f"Candidate overhead {self.metrics.activation_vram_overhead_mb:.3f} MiB exceeds "
                    f"{self.max_overhead_bytes} bytes"
                )


@contextlib.contextmanager
def single_layer_detached_context(x_in: torch.Tensor):
    """Strictly isolates autograd to at most ONE detached block's local forward/backward."""
    if x_in.requires_grad:
        raise RuntimeError("VIOLATION: Input to single-layer isolated solver must be detached!")
    with torch.enable_grad():
        yield x_in.detach()


class BaselineBackpropProfiler:
    """VRAM and wall-time profiler ONLY for full-backprop baselines."""

    def __init__(self, model: nn.Module, static_vram_mb: Optional[float] = None) -> None:
        self.model = model
        self.static_vram_mb = (
            static_vram_mb if static_vram_mb is not None else measure_static_vram_mb(model)
        )
        self.metrics = SynthesisMetrics(
            static_vram_mb=self.static_vram_mb,
            uses_full_backprop=True,
            regime="full_backprop",
            backbone_grad_disabled_verified=False,
        )
        self._start_time = 0.0

    def __enter__(self) -> "BaselineBackpropProfiler":
        cleanup_cuda()
        if torch.cuda.is_available():
            for g in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(g)
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if torch.cuda.is_available():
            per_gpu = []
            for g in range(torch.cuda.device_count()):
                torch.cuda.synchronize(g)
                per_gpu.append(float(torch.cuda.max_memory_allocated(g) / (1024.0 ** 2)))
            peak_mb = sum(per_gpu)
        else:
            per_gpu = []
            peak_mb = 0.0
        elapsed = time.perf_counter() - self._start_time
        self.metrics.peak_vram_mb = peak_mb
        self.metrics.per_gpu_peak_mb = per_gpu
        self.metrics.activation_vram_overhead_mb = max(0.0, peak_mb - self.static_vram_mb)
        self.metrics.wall_time_sec = elapsed


class LoRALinear(nn.Module):
    """Lightweight rank-r <= 16 fp16 LoRA adapter wrapping GGUFQuantLinear or nn.Linear."""

    def __init__(
        self,
        base_linear: nn.Module,
        max_rank: int = MAX_LORA_RANK,
        compute_dtype: torch.dtype = COMPUTE_DTYPE,
    ) -> None:
        super().__init__()
        if max_rank > MAX_LORA_RANK:
            raise ValueError(f"Rank {max_rank} exceeds MAX_LORA_RANK={MAX_LORA_RANK}")
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.compute_dtype = getattr(base_linear, "compute_dtype", compute_dtype)
        self.max_rank = max_rank
        self.active = False
        self.rank = 0
        self.alpha = 1.0
        self.lora_A: Optional[torch.Tensor] = None
        self.lora_B: Optional[torch.Tensor] = None
        self.precond_V: Optional[torch.Tensor] = None  # [in_features, k] fp16
        self.precond_c: Optional[torch.Tensor] = None  # [k] fp32

    def _default_dev(self) -> torch.device:
        device = _get_module_device(self.base)
        if device.type == "cpu":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return device

    def set_adapter(self, A: torch.Tensor, B: torch.Tensor, alpha: float = 1.0) -> None:
        assert A.ndim == 2 and B.ndim == 2
        r = A.shape[0]
        if r > MAX_LORA_RANK or B.shape[1] != r:
            raise ValueError(f"Invalid LoRA shapes A={tuple(A.shape)}, B={tuple(B.shape)}")
        if A.shape[1] != self.in_features or B.shape[0] != self.out_features:
            raise ValueError(
                f"Dimension mismatch for ({self.out_features}, {self.in_features}): "
                f"got A={tuple(A.shape)}, B={tuple(B.shape)}"
            )
        device = self._default_dev()
        self.lora_A = A.detach().to(device=device, dtype=self.compute_dtype).contiguous()
        self.lora_B = B.detach().to(device=device, dtype=self.compute_dtype).contiguous()
        self.precond_V = None
        self.precond_c = None
        self.rank = r
        self.alpha = float(alpha)
        self.active = True

    def clear_adapter(self) -> None:
        for attr in ("lora_A", "lora_B"):
            val = getattr(self, attr, None)
            if isinstance(val, nn.Parameter):
                delattr(self, attr)
        self.lora_A = None
        self.lora_B = None
        self.precond_V = None
        self.precond_c = None
        self.rank = 0
        self.alpha = 1.0
        self.active = False

    def freeze_adapter(self) -> None:
        """Detach trained LoRA Parameters into plain frozen tensors."""
        for attr in ("lora_A", "lora_B"):
            val = getattr(self, attr, None)
            if val is not None:
                det = val.detach()
                if isinstance(val, nn.Parameter):
                    delattr(self, attr)
                setattr(self, attr, det)

    def effective_a(self) -> torch.Tensor:
        assert self.lora_A is not None
        a_f = self.lora_A.float()
        if self.precond_V is None or self.precond_c is None or self.precond_V.numel() == 0:
            return a_f
        v = self.precond_V.to(device=a_f.device, dtype=torch.float32)
        c = self.precond_c.to(device=a_f.device, dtype=torch.float32).unsqueeze(0)
        return a_f - ((a_f @ v) * c) @ v.T

    def frob_reg(self) -> torch.Tensor:
        """Exact `||alpha * B @ A_eff||_F^2 / d_out` computed in `O(r^2 (d_in + d_out))`."""
        if self.lora_A is None or self.lora_B is None:
            return torch.zeros((), dtype=torch.float32, device=self._default_dev())
        a_eff = self.effective_a()
        b_f = self.lora_B.float()
        gram_b = b_f.T @ b_f
        gram_a = a_eff @ a_eff.T
        return (self.alpha * self.alpha / float(self.out_features)) * (gram_b * gram_a).sum()

    def set_precond_and_init(
        self,
        v_proj: Optional[torch.Tensor],
        c_damp: Optional[torch.Tensor],
        seed_val: int,
        rank: int = MAX_LORA_RANK,
        lora_alpha: float = 20.0,
    ) -> None:
        dev = self._default_dev()
        gen = torch.Generator(device=dev).manual_seed(seed_val)
        g = torch.randn((rank, self.in_features), generator=gen, device=dev, dtype=torch.float32)
        if v_proj is not None and c_damp is not None and v_proj.numel() > 0:
            v_f = v_proj.to(device=dev, dtype=torch.float32)
            self.precond_V = v_proj.to(device=dev, dtype=torch.float16)
            self.precond_c = c_damp.to(device=dev, dtype=torch.float32)
            g = g - (g @ v_f) @ v_f.T
        else:
            self.precond_V = None
            self.precond_c = None
        q_mat, _ = torch.linalg.qr(g.T, mode="reduced")
        self.freeze_adapter()
        self.lora_A = nn.Parameter(q_mat.T.contiguous().float())
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=dev, dtype=torch.float32))
        self.rank = rank
        self.alpha = float(lora_alpha) / float(max(rank, 1))
        self.active = True

    def init_svd_null_lora(
        self,
        v_cal: torch.Tensor,
        c_damp: torch.Tensor,
        x_stu_sp: torch.Tensor,
        seed_val: int,
        rank: int = MAX_LORA_RANK,
        lora_alpha: float = 20.0,
    ) -> None:
        """Initialize `lora_A` using top-r contrastive null-projected student SVD directions."""
        dev = self._default_dev()
        v_f = v_cal.to(device=dev, dtype=torch.float32)
        c_f = c_damp.to(device=dev, dtype=torch.float32)
        self.precond_V = v_cal.to(device=dev, dtype=torch.float16)
        self.precond_c = c_f

        xs = x_stu_sp.to(device=dev, dtype=torch.float32)
        xs_null = xs - ((xs @ v_f) * c_f.unsqueeze(0)) @ v_f.T
        q_k = min(rank, xs_null.shape[0] - 1, xs_null.shape[1] - 1)
        if q_k >= 1:
            _, _, v_stu = torch.svd_lowrank(xs_null, q=q_k, niter=2)
            a_cols = v_stu
        else:
            a_cols = xs.new_zeros((self.in_features, 0))
        if a_cols.shape[1] < rank:
            gen = torch.Generator(device=dev).manual_seed(seed_val)
            pad = torch.randn((self.in_features, rank - a_cols.shape[1]), generator=gen, device=dev, dtype=torch.float32)
            a_cols = torch.cat([a_cols, pad], dim=1)
        a_cols = a_cols - v_f @ (v_f.T @ a_cols)
        q_mat, _ = torch.linalg.qr(a_cols, mode="reduced")
        self.freeze_adapter()
        self.lora_A = nn.Parameter(q_mat.T.contiguous().float())
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=dev, dtype=torch.float32))
        self.rank = rank
        self.alpha = float(lora_alpha) / float(max(rank, 1))
        self.active = True

    def merge_precond_and_freeze(self) -> None:
        if self.lora_A is not None:
            eff = self.effective_a().detach().to(dtype=self.compute_dtype)
            b_det = self.lora_B.detach().to(dtype=self.compute_dtype) if self.lora_B is not None else None
            self.freeze_adapter()
            self.lora_A = eff
            if b_det is not None:
                self.lora_B = b_det
        self.precond_V = None
        self.precond_c = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active and self.lora_A is not None and self.lora_B is not None:
            if self.precond_V is not None and self.precond_c is not None:
                a_w = self.effective_a().to(device=x.device, dtype=self.compute_dtype)
            else:
                a_w = self.lora_A.to(device=x.device, dtype=self.compute_dtype)
            b_w = self.lora_B.to(device=x.device, dtype=self.compute_dtype)
            low = F.linear(x.to(self.compute_dtype), a_w)
            delta = F.linear(low, b_w)
            if self.alpha != 1.0:
                delta = delta * self.alpha
            out = out + delta.to(out.dtype)
        return out


class LoRAManager:
    """Manages LoRALinear wrappers across Qwen4-35B hybrid (linear_attn + self_attn + MoE shared_expert)."""

    TARGET_MAP = {
        # Full attention (every 4th layer: [3,7,11,15,19,23,27,31,35,39])
        "q_proj": (("self_attn",), "q_proj"),
        "k_proj": (("self_attn",), "k_proj"),
        "v_proj": (("self_attn",), "v_proj"),
        "o_proj": (("self_attn",), "o_proj"),
        # Linear attention (GatedDeltaNet layers)
        "in_proj_qkv": (("linear_attn",), "in_proj_qkv"),
        "in_proj_z": (("linear_attn",), "in_proj_z"),
        "out_proj": (("linear_attn",), "out_proj"),
        # Shared Expert MLP (all 40 layers)
        "gate_proj": (("mlp", "shared_expert"), "gate_proj"),
        "up_proj": (("mlp", "shared_expert"), "up_proj"),
        "down_proj": (("mlp", "shared_expert"), "down_proj"),
    }

    SPACE_MAP = {
        "q_proj": "attn_in",
        "k_proj": "attn_in",
        "v_proj": "attn_in",
        "in_proj_qkv": "attn_in",
        "in_proj_z": "attn_in",
        "o_proj": "mixer_out",
        "out_proj": "mixer_out",
        "gate_proj": "mlp_in",
        "up_proj": "mlp_in",
        "down_proj": "down_proj",
    }

    def __init__(
        self,
        model: nn.Module,
        target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ) -> None:
        self.model = model
        self.target_modules = tuple(target_modules)
        self.wrapped: Dict[Tuple[int, str], LoRALinear] = {}
        self.mod_space: Dict[Tuple[int, str], str] = {}
        self._installed = False

    def _resolve_parent(self, layer: nn.Module, path: Tuple[str, ...]) -> Optional[nn.Module]:
        cur = layer
        for attr in path:
            if not hasattr(cur, attr):
                return None
            cur = getattr(cur, attr)
        return cur

    def install(self, target_layers: Optional[Iterable[int]] = None, stack: bool = False) -> None:
        if self._installed:
            return
        allowed = set(target_layers) if target_layers is not None else None
        for l_idx, layer in enumerate(get_layers(self.model)):
            if allowed is not None and l_idx not in allowed:
                continue
            for mod_name in self.target_modules:
                parent_path, leaf_attr = self.TARGET_MAP[mod_name]
                parent = self._resolve_parent(layer, parent_path)
                if parent is None or not hasattr(parent, leaf_attr):
                    continue
                orig = getattr(parent, leaf_attr)
                if isinstance(orig, LoRALinear) and not stack:
                    wrapper = orig
                else:
                    wrapper = LoRALinear(orig, max_rank=MAX_LORA_RANK)
                    setattr(parent, leaf_attr, wrapper)
                self.wrapped[(l_idx, mod_name)] = wrapper
                self.mod_space[(l_idx, mod_name)] = self.SPACE_MAP[mod_name]
        self._installed = True

    @classmethod
    def from_state_dict(cls, model: nn.Module, ckpt_path: Path) -> "LoRAManager":
        """Load saved SFT/post-training LoRA checkpoint onto target layers."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = payload["state"]
        layers = payload.get("layers")
        mgr = cls(model, target_modules=tuple(cls.TARGET_MAP.keys()))
        mgr.install(target_layers=layers)
        mgr.clear_all()
        for (l_idx, mod_name), w in mgr.wrapped.items():
            parent_str = ".".join(cls.TARGET_MAP[mod_name][0])
            prefix = f"model.layers.{l_idx}.{parent_str}.{mod_name}"
            ak, bk = f"{prefix}.lora_A", f"{prefix}.lora_B"
            if ak in state and bk in state:
                w.set_adapter(state[ak], state[bk], alpha=1.0)
        return mgr

    def rep_module_for_space(self, l_idx: int, space: str) -> Optional[LoRALinear]:
        pref = {
            "attn_in": ("q_proj", "in_proj_qkv", "k_proj", "v_proj", "in_proj_z"),
            "mixer_out": ("o_proj", "out_proj"),
            "mlp_in": ("gate_proj", "up_proj"),
            "down_proj": ("down_proj",),
        }[space]
        for mn in pref:
            if (l_idx, mn) in self.wrapped:
                return self.wrapped[(l_idx, mn)]
        return None

    def set_all_active(self, active: bool) -> None:
        for w in self.wrapped.values():
            w.active = bool(active) and (w.lora_A is not None)

    def freeze_all(self) -> None:
        for w in self.wrapped.values():
            w.freeze_adapter()

    def activate_for_layer(self, l_idx: int) -> None:
        for (li, _), w in self.wrapped.items():
            if li == l_idx:
                w.active = True

    def merge_and_freeze_layer(self, l_idx: int) -> None:
        for (li, _), w in self.wrapped.items():
            if li == l_idx:
                w.merge_precond_and_freeze()

    def get_layer_frob_reg(self, l_idx: int) -> torch.Tensor:
        regs = [w.frob_reg() for (li, _), w in self.wrapped.items() if li == l_idx and w.active]
        if not regs:
            return torch.zeros((), dtype=torch.float32)
        dev = regs[0].device
        return sum(r.to(dev) for r in regs)

    def clear_all(self) -> None:
        for w in self.wrapped.values():
            w.clear_adapter()

    def uninstall(self) -> None:
        if not self._installed:
            return
        layers = get_layers(self.model)
        for (l_idx, mod_name), wrapper in self.wrapped.items():
            wrapper.clear_adapter()
            parent_path, leaf_attr = self.TARGET_MAP[mod_name]
            parent = self._resolve_parent(layers[l_idx], parent_path)
            if parent is not None:
                setattr(parent, leaf_attr, wrapper.base)
        self.wrapped.clear()
        self.mod_space.clear()
        self._installed = False

    def set_layer_adapter(self, layer_idx: int, mod_name: str, A: torch.Tensor, B: torch.Tensor, alpha: float = 1.0) -> None:
        self.wrapped[(layer_idx, mod_name)].set_adapter(A, B, alpha=alpha)

    def max_active_rank(self) -> int:
        ranks = [w.rank for w in self.wrapped.values() if w.active]
        return max(ranks) if ranks else 0

    def active_adapter_count(self) -> int:
        return sum(1 for w in self.wrapped.values() if w.active)

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        state: Dict[str, torch.Tensor] = {}
        for (l_idx, mod_name), w in self.wrapped.items():
            if w.active and w.lora_A is not None and w.lora_B is not None:
                parent_str = ".".join(self.TARGET_MAP[mod_name][0])
                prefix = f"model.layers.{l_idx}.{parent_str}.{mod_name}"
                state[f"{prefix}.lora_A"] = w.lora_A.detach().cpu()
                state[f"{prefix}.lora_B"] = (w.lora_B * w.alpha).detach().cpu()
        return state


def slice_hook_activations(
    t: torch.Tensor,
    mask_2d: torch.Tensor,
    ar: torch.Tensor,
    last_idx: torch.Tensor,
    last_tok_only: bool,
) -> torch.Tensor:
    """Extract [N, D] activations from either [B, S, D] (o_proj) or flattened [B*S, D] (shared_expert)."""
    bsz, seqlen = mask_2d.shape
    if t.dim() == 2 and t.shape[0] == bsz * seqlen:
        t = t.view(bsz, seqlen, -1)
    if last_tok_only:
        return t[ar.to(t.device), last_idx.to(t.device)].float().cpu()
    return t[mask_2d.bool().to(t.device)].float().cpu()
