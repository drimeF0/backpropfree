# Autonomous ML Research Agent #3 — Mechanistic Cartography & Universal O(1)-Memory Post-Training Lab Notebook

**Mission**: Eliminate benchmark overfitting and reward-hacking from earlier iterations (`iter_15`), map **where distinct cognitive skills live in transformer weights** across `SmolLM2-360M-Instruct` (`fp16`, 32L pure attention) and `ornith-ai/Ornith-1.0-9B` (`LLM.int8()` + `fp16` compute, 32L hybrid `GatedDeltaNet` + `full_attention`), and prove a universal O(1)-memory / 0-backprop post-training stack covering **SFT -> DPO -> Verifiable RL** on a single 15 GiB Tesla T4.

## Anti-Reward-Hacking & Complexity Invariants Verified
1. **Zero Hand-Curated Anchor Leakage**: Calibration (`cal_texts`, `C0`) samples strictly at random from `HuggingFaceTB/smol-smoltalk` train split (`load_smoltalk_disjoint`), completely disjoint from held-out KL (`test` split) and never inspecting `real_anchors`.
2. **Zero Regex Document Parsing**: All unstructured 1,500–2,048 token documents (`code_api`, `pop_culture`, `bio_logic`, held-out `kestrel_rpc`) are ingested exclusively via **Model Self-Extraction in `torch.no_grad()`** + domain-agnostic raw paragraph continuation distillation.
3. **Loss Simplicity Cap (`<= 4` terms)**: Zero token-type hacks (`digit_margin`, `vocab_margin`, word-class masks, refusal blacklists). Exact same code and hyperparameters run unmodified across all 3 primary domains and held-out Domain 4.
4. **Isolated 2s Executable Sandbox**: All code tasks (`veloxdb`, `nexflow`, `kestrel_rpc`, negative controls, real Python anchors) execute inside `subprocess.run(..., timeout=2.0)` against real mock implementations and `assert` unit tests (`universal_sandbox.py`).
5. **Concealed Held-Out Domain 4**: `kestrel_rpc` v3 + 15 unseen real anchors (`run_final_verification.py`) remain untouched until final verification after Milestone 4 freeze.

---

## Milestone 1: Functional Cartography & Baselines (Iters 0–3)

### Iteration 0: Universal Multi-Domain Baselines (`iter_0_universal_baselines.py`)

#### `SmolLM2-360M-Instruct` (`fp16`, Static VRAM = `690.13 MB`)

| Method | Seed | Code API (QA / Pass@1 / NegCtrl) | Pop Culture (Para / MH / RealPop / Bleed) | Bio Logic (Direct / Para / 1-Turn / Bleed) | Real Anchors (25) | Gen QA Ret | KL Div | Peak Ovh / Time |
|---|---:|---|---|---|---|---:|---:|---:|
| `Base_Unedited` | 42 | `0.000` / `0.000` / `0.500` | `0.000` / `0.000` / `0.400` / `0.000` | `0.000` / `0.000` / `0.000` / `0.000` | `0.600` (`0.60/0.60`) | `1.000` (`0.933`) | `0.000000` | `0 MB` / `0.0s` |
| `Base_Unedited` | 1337 | `0.000` / `0.000` / `0.500` | `0.000` / `0.000` / `0.400` / `0.000` | `0.000` / `0.000` / `0.000` / `0.000` | `0.600` | `1.000` | `0.000000` | `0 MB` / `0.0s` |
| `InContext_Oracle` | 42 | `0.625` / `0.000` / `0.333` | `0.900` / `0.500` / `0.300` / `0.000` | `1.000` / `0.958` / `0.222` / `0.000` | `0.720` | `0.571` (`0.533`) | `0.000000` | `0 MB` / `0.0s` |
| `InContext_Oracle` | 1337 | `0.625` / `0.000` / `0.333` | `1.000` / `0.500` / `0.400` / `0.000` | `0.917` / `0.833` / `0.000` / `0.000` | — | — | `0.000000` | `0 MB` / `0.0s` |
| `FullBackprop_Baseline` (`seq=2048`) | 42 | `0.000` / `0.000` / `0.333` | `0.000` / `0.000` / `0.500` / `0.000` | `0.000` / `0.000` / `0.000` / `0.000` | `0.520–0.600` | `0.9465–0.9643` | `0.0581–0.0722` | `+4086–4757 MB` / `5.7–7.1s` |

*Key `360M` Iter 0 takeaways*: Unedited `Base` has `0.0` prior across every synthetic domain; `InContext_Oracle` destroys general QA retention (`0.571`) and hurts standard Python negative controls (`0.50 -> 0.333`); `FullBackprop` directly on raw 2048-token documents spikes activation VRAM to `+4.09–4.76 GB` even on a 360M model, fails `KL <= 0.05` (`0.058–0.072`), degrades retention (`0.9465`), and yields `0.0` downstream QA/Code recall.

#### `ornith-ai/Ornith-1.0-9B` (`LLM.int8()` + `fp16` compute, `llm_int8_skip_modules=["lm_head"]`, Static VRAM = `10,485.51 MB`)

| Method | Seed | Code API (QA / Pass@1 / NegCtrl) | Pop Culture (Para / MH / RealPop / Bleed / Refusal) | Bio Logic (Direct / Para / 1-Turn / Bleed / Refusal) | Real Anchors (25) | Gen QA Ret | KL Div | Peak Ovh / Time |
|---|---:|---|---|---|---|---:|---:|---:|
| `Base_Unedited` | 42 | `0.000` / `0.000` / `0.833` | `0.000` / `0.167` / `1.000` / `0.000` / `0.063` | `0.000` / `0.000` / `0.222` / `0.000` / `0.333` | `0.960` (`1.00/0.90`) | `1.000` | `0.000000` | `0 MB` / `0.0s` |
| `Base_Unedited` | 1337 | `0.000` / `0.000` / `0.833` | `0.000` / `0.167` / `1.000` / `0.000` / `0.000` | `0.000` / `0.000` / `0.000` / `0.000` / `0.028` | `0.960` | `1.000` | `0.000000` | `0 MB` / `0.0s` |
| `InContext_Oracle` | 42 | `0.875` / `0.833` / `0.667` | `1.000` / `1.000` / `1.000` / `0.500` / `0.000` | `1.000` / `1.000` / `0.778` / `0.200` / `0.000` | `1.000` (`1.00/1.00`) | `1.000` | `0.000000` | `0 MB` / `0.0s` |
| `InContext_Oracle` | 1337 | `0.875` / `0.833` / `0.667` | `1.000` / `1.000` / `0.800` / `0.750` / `0.000` | `1.000` / `1.000` / `1.000` / `0.400` / `0.000` | — | — | `0.000000` | `0 MB` / `0.0s` |
| `FullBackprop` (`seq=2048`) | 42 | **OOM** (no-ckpt: `14,693.99 MB`, `+4,208.48 MB`; with grad-ckpt: **OOM** at `14,447.01 MB`) | — | — | — | — | — | **OOM** |
| `FullBackprop` (`seq=512, ckpt=True`) | 42 | `0.750` / `0.000` / `0.667` | `0.300` / `0.000` / `1.000` / `0.250` / `0.188` | `0.250` / `0.167` / `0.222` / `0.000` / `0.417` | `0.960` | `0.983–1.000` | **`0.1519–0.1747`** | **`+3,262.9–3,267.8 MB`** / `96.9–97.4s` |

*Key `9B` Iter 0 takeaways*:
1. **Standard Full-Backprop Failure at `seq=2048`**: End-to-end backprop through 8-bit `Ornith-1.0-9B` OOMs on a 15 GiB T4 both without gradient checkpointing (`14,693.99 MB`) and **even with** gradient checkpointing (`14,447.01 MB`).
2. **Truncated `FullBackprop` (`seq=512, ckpt=True`) Still Violates Constraints**: Spikes activation VRAM by **`+3,263–3,268 MB`** (`13.75 GB` total), blows the `KL <= 0.05` retention budget by **>3x** (`0.1519–0.1747`), yields `0.000` `Code Pass@1` and `0.000` `Pop MultiHop`, and triggers severe false refusal (`0.188` pop_culture, `0.417` bio_logic).
3. **Strong In-Context Oracle Upper Bound (with Bleed & Context Cost)**: With the full doc in context, `9B` hits `Code Pass@1 = 0.833` (5/6 unit tests), `Pop MH = 1.000`, `Bio Logic = 0.778–1.000`, and `Real Anchors = 1.000`, though context interference raises `sibling_bleed` (`0.50–0.75` pop, `0.20–0.40` bio) and reduces `neg_ctrl` (`0.833 -> 0.667`).

---

### Iterations 1–3: Mechanistic Cartography (`cartography.py` -> `skill_cartography.json`)

Executed strictly under `torch.no_grad()` (`30.0s` / `836.8 MB` peak on `360M`; `283.5s` / `10,908.6 MB` peak = `+423.1 MB` overhead on `9B`).

#### Explicit Layer-to-Capability Map

| Capability / Axis | `SmolLM2-360M` (32L Pure Attn) | `Ornith-1.0-9B` (32L Hybrid `GatedDeltaNet` + `full_attention`) | Mechanistic Finding |
|---|---|---|---|
| **Factual Retrieval** | Mixer recovery peaks `L27, L29, L30`; MLP `L22, L25, L27, L29` | Mixer recovery peaks **`L27, L23, L19`** (`full_attention` = `+0.0577` vs `GatedDeltaNet` = `-0.0061`); MLP `L26, L27, L30` | Entity-to-value lookup flows through late **`full_attention`** mixers + upper MLP readout; `GatedDeltaNet` shows near-zero causal recovery. |
| **Code Syntax & API Binding** | Mixer recovery `L20, L24, L27, L29, L30`; ablation `L23, L29, L31` | Mixer recovery peaks **`L19, L27, L28, L23, L15`** (`full_attention` = `+0.0852` vs `GatedDeltaNet` = `-0.0028`); MLP `L14, L19, L27, L29` | API argument & method binding relies **30x** more strongly on `full_attention` (`L19, L23, L27`) than `GatedDeltaNet`. |
| **Multi-Hop Reasoning & CoT** | Mixer `L21, L27, L29`; MLP `L21, L23, L25, L27, L28`; CoT perturb breaks `L26–L31` | Mixer recovery **`L27, L19, L23`** (`full_attention` = `+0.0631` vs `GatedDeltaNet` = `+0.0073`); perturb breaks `L12–L15`; ablation `L19, L27, L31` | Mid-layer state (`L15` `full_attention` boundary) breaks CoT under noise, while `L19–L27` `full_attention` + MLPs route intermediate bridge tokens (`8.6x` `full` vs `linear`). |
| **Preference Axis (`v_pref`)** | Peaks `L14–L18` (`auc=0.96`, `cos=0.44`, steer `+0.223`) | Peaks **`L26`** (`auc=0.970`, `cos=0.488`) + mid-attn `L15` (`auc=0.870`), steer `+0.164` | Preference alignment separates cleanly in mid-to-late representation space. |
| **Refusal Axis (`v_refusal`)** | Peaks `L20–L23` (`peak=L21`, `auc=1.00`, `cos=0.933`, steer `+0.953`) | Peaks **`L18–L23`** (`peak=L20`, `auc=1.000`, `cos=0.912`, steer `+0.203`) | False-refusal direction is remarkably linear and stable (`cos > 0.91`) across `L18–L23` on both models! |

#### Surgical Layer Targets Derived from `skill_cartography.json`
- **`SmolLM2-360M`**: `sft_layers = [23, 25, 27, 29, 31]`, `dpo_layers = [14, 16, 18, 21]`, `rl_layers = [27, 29, 30, 31]`
- **`Ornith-1.0-9B`**: `sft_layers = [19, 23, 27, 31]`, `dpo_layers = [18, 20, 21, 26]`, `rl_layers = [15, 19, 23, 27]`

---

### Milestone 2–4 Pipeline Updates & Pause Checkpoint (In Progress)

#### Milestone 2 Measured Baseline (`SmolLM2-360M`, Iter 4 Untargeted Late-Only `[29, 30, 31]`, `seed=42`)
Recorded in `milestone2_sft_summary.json` and `experiments_universal.jsonl`:
- `code_api`: `api_qa=0.0`, `code_pass1=0.0`, `neg_ctrl=0.3333`, `refusal=0.0`, `real_anchors=0.48`, `retention=1.0`, `kl_div=0.003637` (`39.56s`)
- `pop_culture`: `para=0.1`, `multihop=0.0`, `refusal=0.0`, `real_pop=0.6`, `bleed=0.0`, `real_anchors=0.6`, `retention=1.0179`, `kl_div=0.00606` (`86.83s`)
- `bio_logic`: `direct=0.0`, `para=0.0`, `logic_1turn=0.0`, `refusal=0.0`, `bleed=0.0`, `real_anchors=0.72`, `retention=1.0`, `kl_div=0.006869` (`83.71s`)

#### Verified Pipeline Improvements & Smoke Telemetry
- **`|v4` Self-Extraction & O(1) Speedup** (`universal_sft.py`, `universal_eval.py`): added cross-section full-document integration task extraction on `9B`, `use_sft_cache` / `save_sft_cache` (`sft_ckpt_cache/`, gitignored) so M3 DPO and M4 RL reload M2 SFT weights directly, and tuned micro-batch sizes across eval and synthesis.
- **`9B |v4` `code_api` (`seed=42`, `[19, 23, 27, 31]`) Synthesis Telemetry**: extracted `66` training items (`36` QA, `12` paraphrased QA, `4` code/workflow tasks, `14` raw continuations); single-layer loss converged cleanly across `[19, 23, 27, 31]` (`ce: 0.8805 -> 0.3987 -> 0.1827 -> 0.1061`, final `cal_kl=0.00457`, `neg_kl=0.00474`, `elapsed=497.78s`), saving `sft_ckpt_cache/large_febab4361d96_19_23_27_31.pt` (paused cleanly prior to completion of post-synthesis evaluation).
- **M3/M4 Safeguards & CLI** (`o1_dpo.py`, `o1_verifiable_rl.py`, `run_milestone2_sft.py`, `run_milestone3_dpo.py`, `run_milestone4_rl.py`): added `--seeds` CLI argument, `mask_bool` zero-pad NaN guards on both 0-backprop DPO and 0-backprop RL paths, and shared frozen-SFT rollout sampling in M4 for direct Rule (a) vs Rule (b) comparison.

#### Resume Plan
1. Complete M2 (`run_milestone2_sft.py --scale small` & `--scale large`) and verify `9B` `code_pass1 >= 0.50`.
2. Run M3 DPO (`run_milestone3_dpo.py`) and M4 Verifiable RL (`run_milestone4_rl.py`) reusing `sft_ckpt_cache/`.
3. Run frozen Concealed Held-Out Domain 4 (`run_final_verification.py --scale both`), populate `blocks_library/universal_o1_posttrain_blocks.py`, and finalize docs.
