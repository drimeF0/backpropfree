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

---

### Intermediate Checkpoint 2 — 2026-12-01 12:10 UTC (M2–M4, quota-scoped)

#### M2 universal O(1) SFT (≤4 loss terms, model self-extraction, zero anchors/regex)
- **360M, Iter 5 cartography-targeted** `[23,25,27,29,31]`, seeds `[42,1337]`: `code_pass1=0.00` (`api_qa=0.125–0.25`), `pop para=0.00` (`sibling_bleed=0.125–0.375`), `bio direct=0.00–0.083`, `KL=0.015–0.029`, `retention=0.839–0.947`.
- **360M, Iter 6 0-backprop ridge**: `KL=0.005–0.007`, `retention=0.982–1.0`, but **zero task gains** — perfectly safe, no measurable injection.
- **360M, Iter 7 long raw chunks** (64→128-token continuation windows): train CE stalled at `1.54` (vs `0.27` for QA-only), `code_pass1=0.00` → **DISCARD** (kept as a negative control).
- **9B, Iter 5** `[19,23,27,31]`, seed 42: `code api_qa=0.25 / pass@1=0.00`; `pop para=0.50 / multihop=0.00 / real_pop=0.10 / sibling_bleed=0.75`; `bio direct=0.50 / para=0.458 / logic_1turn=0.222 / sibling_bleed=0.80`; `real_anchors=0.80–0.96`, `KL=0.016–0.029`, `retention=0.967–1.0`.
- **Diagnosis**: 9B SFT does inject lore into weights (`para=0.5`, `bio direct=0.5`) with excellent retention, but code execution/multi-hop do not transfer and sibling bleed remains high. 360M self-extraction is templated/noisy (train CE→0.27, held-out 0%), so the adapter overfits question forms and damages real-pop anchors. The mission's `9B code_pass1 >= 0.50` gate is **not met**; M3/M4 on 9B are therefore reported as downstream negative-result evidence, not as a success claim.

#### M3 O(1) DPO (360M, seed 42; full-backprop vs O(1) vs 0-backprop)
- `Standard_FullBackprop_DPO`: implicit win `1.000`, overhead **4047 MB**, wall `11.95s`.
- `CachedRef_O1_ResSkip_DPO`: implicit win `0.944`, overhead **266 MB** (15.2× less), wall `5.81s`, `KL=0.0016`, `retention=0.964`.
- `ZeroBackprop_Contrastive_Pref_Ridge`: implicit win `0.833`, overhead **278 MB**, wall `3.62s`, `KL=0.000085`, `retention=0.982`.
- `SFT→O1_DPO` stack (2 seeds, 3 domains): preference margins improve, but held-out domain metrics do not (`code_pass1=0`, `pop para=0`, `bio logic=0.11–0.22`); `retention=0.80–0.96`. DPO cannot repair a weak SFT base.
- **9B, seed 42** (`code_api` + `bio_logic`): `Standard_FullBackprop_DPO` **OOM at 14.6 GB even with gradient checkpointing** (`ovh=4.1 GB`); `CachedRef_O1_ResSkip_DPO` fits in **1010 MB overhead**, implicit win `0.833`, mean implicit margin `+22.07`, `real_anchors=0.96`, `KL=0.0089`, `retention=1.0`. `ZeroBackprop_DPO` fits at `2638 MB`, implicit win `0.917`, `KL=0.0036`. This is the strongest positive M3 result: O(1) DPO succeeds where the full-backprop baseline cannot fit.
- **9B SFT→O1 DPO stack**: `bio_logic` preference win `0.833` / implicit `1.000` (margins `+25.1` / `+49.1`), but capability **erodes** (`direct 0.50→0.417`, `para 0.458→0.375`, `logic 0.222→0.111`, `bleed=0.50`); `code_api` win `0.50`, `api_qa 0.25→0.0`, `pass@1=0.0`. `KL=0.0218–0.0354`, `retention=0.967–1.0`. DPO aligns style/preference but does not repair—and can slightly damage—a weak SFT capability base.

#### M4 O(1) verifiable RL (360M)
- `code_api`: **0–2/36** verified rollouts → mostly zero-variance; GRPO/0-backprop advantage-ridge update only when non-trivial groups exist, but `code_pass1` stays `0.0`.
- `bio_logic`: `1/36` successes (seed 42) and `5/36` (seed 1337); both update rules run (`kept_trajectories=6/18`), but held-out metrics stay flat (`direct=0–0.083`, `logic_1turn=0`).
- `pop_culture` seed 1337: **0/36** → both rules skip (`kept_trajectories=0`), output identical to SFT.
- **9B, seed 42 `code_api`**: **0/36** verified rollouts (`mean_rollout_reward=0.0`, `non_trivial_groups=0`); both GRPO and AdvRidge skip, so the post-RL model is bit-identical to the 9B SFT base (`api_qa=0.25`, `pass@1=0.0`, `KL=0.0161`, `retention=1.0`). This is the cleanest demonstration that verifiable RL is reward-sparse when the SFT base is below the code-competence threshold.
- **Finding**: verifiable RL is reward-sparse below a competence threshold; O(1)/0-backprop RL is memory-safe but cannot create code competence ex nihilo. This is an honest negative result, not a benchmark-tuning failure.

#### Final frozen concealed Domain 4 (360M, run after all small M2–M4 methods were frozen)
- `Base`: `d4_qa=0.0`, `d4_code_pass1=0.0`, `unseen_real_facts=0.80`, `unseen_real_code=0.60`.
- `InContext_Oracle`: `d4_qa=0.50`, `d4_code_pass1=0.0`, `unseen_real_facts=0.60`, `unseen_real_code=0.80`.
- `O1_SFT`: `d4_qa=0.0`, `d4_code_pass1=0.0`, `unseen_real_facts=0.70`, `unseen_real_code=0.40`; `retention=0.893`, `KL=0.0145`.
- **Finding**: the frozen O1 SFT pipeline does **not** transfer to the concealed domain at 360M; the oracle shows headroom, so this is an extraction/generalization failure rather than a benchmark artifact.

#### Final frozen concealed Domain 4 (9B, run after the 9B M2-M4 chain finished)
- `Base`: `d4_qa=0.1667`, `d4_code_pass1=0.0`, `unseen_real_facts=1.00`, `unseen_real_code=1.00`.
- `InContext_Oracle`: `d4_qa=0.8333`, `d4_code_pass1=1.00`, `unseen_real_facts=0.90`, `unseen_real_code=0.80`.
- `O1_SFT`: `d4_qa=0.3333` (2x base), `d4_code_pass1=0.0`, `unseen_real_facts=1.00`, `unseen_real_code=0.80`; `retention=1.0`, `KL=0.0164`, `real_anchors=0.96`.
- **Finding**: at 9B the frozen pipeline doubles held-out QA over base with zero retention cost and leaves real-world code untouched (`unseen_real_code=0.80`), but generated code for the new library still fails (0.0 vs oracle 1.0). The gap is code-execution transfer, not memory safety or catastrophic forgetting.

#### Anti-cheat audit (checkpoint)
- Loss terms: SFT **4** (task CE, calibration KL, negative KL, Frobenius); DPO **4** (DPO, NLL, calibration KL, reg); RL **4** (advantage PG, cached-ref KL, calibration KL, reg), 0-backprop rule **1**.
- No hand-curated anchors: calibration only from the disjoint `smol-smoltalk` split; `real_anchors` never inspected during synthesis.
- Zero regex document parsing: documents are ingested via model self-extraction + raw chunk distillation. Regex is used only to parse the model's own `Q:/A:` output and to match answers.
- Executable code sandbox: isolated 2s subprocess with real `assert` unit tests.
- Concealed domain 4: untouched during all tuning; the 360M final run was executed only after small-scale M2–M4 were frozen. 9B final was run once the 9B M3/M4 chain completed; no tuning followed it.

#### Code fixes in this checkpoint
- `LowRankNullLoRA.weight/bias` properties: stacked SFT+RL LoRA managers no longer crash when a domain has non-zero rollouts (this bug aborted the first 360M bio-RL pass).
- `--domains` CLI on M3/M4 runners (enables quota-scoped 9B runs without changing the method).
- Iter 7 `long_raw_windows` option with a versioned SFT cache (`*_lrN.pt`) — tested and discarded.

#### Session closed (all four milestones measured on both scales)
1. Done: 9B M3 stack (`code_api` + `bio_logic`) and 9B M4 `code_api`; both scales have M1-M4 numbers with 2 seeds on 360M and seed 42 on 9B.
2. Done: frozen concealed Domain 4 executed on 360M and 9B, artifacts merged into this checkout.
3. Done: `blocks_library/universal_o1_posttrain_blocks.py` promoted with an honest status table.

#### Remaining work (next session)
- Code `pass@1` is 0.00 on every scale/milestone; the failure is in self-extraction producing runnable code examples, not in memory/retention. Next lever: verify extracted code tasks by executing them against the document's own mock module before training, and drop failures (still zero regex, zero manual anchors).
- 9B seed 1337 (M2-M4) was skipped for GPU quota; rerun with 2 seeds to complete the multi-seed requirement at large scale.


## Agent 3B execution-grounded post-training, 2026-12-02

Iteration 16 uses the published 9B cartography layers and a fresh v6 extraction and checkpoint namespace. The benchmark supplies the document and optional mock module. The teacher generates a task, implementation and executable assertions for each excerpt and for cross-section exercises. Repairs use the model's previous attempt, the document and the subprocess error. Once a syntactically valid exercise reaches execution, its task and assertions are fixed across repair attempts. The generated-exercise subprocess preloads the mock, restricts system calls and checks that the candidate actually calls into the mock. Verified code targets contain the function and its imports. Non-code tasks receive full-document refinement on both scales.

The calibration covariance and calibration KL use smol-smoltalk train examples. Negative KL uses both smol-smoltalk queries and the unedited teacher's continuations on rewritten questions. A separate evaluation samples eight completions per held-out code task. The SFT, DPO and GRPO objectives each retain four terms. The closed-form advantage ridge uses uniformly spaced sampled positions within each trajectory. Both RL rules share the sampled batch. A layer-entry guard checks detached inputs during local gradient steps and rejects candidate peaks exceeding 2,500,000,000 bytes above the static model.

Audit deviation: a broad py_compile command expanded to the excluded data modules and caused Python to read them for compilation. Their source text was never displayed or provided to the model, and no evaluation prompt or test was used for synthesis. Subsequent syntax checks use an explicit file list. The synthetic sandbox checks used a separate toy module. They exercised a passing assertion, a wrong expected value, a missing direct call, a self-comparison, an unreachable assertion and a helper that imports the toy module without calling it. Separate synthetic checks covered preservation of sampled rollout token IDs, rejection of truncated exercise fences, derivation formatting and equivalence of the sample-Gram whitening calculation. Domain 4 has historical aggregate results in the earlier notebook. Its current-run evaluation is reserved for the frozen method.

Iteration 16 pilot telemetry, 9B code seed 42. The teacher attempted 10 exercises across 6 chunks and full-document prompts. It verified 0 on the first pass and 2 after repair. The extraction yielded 36 QA items, 12 paraphrases and 14 raw continuations. The negative pool contained 16 smol-smoltalk queries and 2 accepted rewrites.

Iteration 17 keeps the full reference visible for chunk-focused exercises, permits fixture assignments in self-authored tests, and asks for only a corrected implementation when repairing against fixed assertions. Per-round counts distinguish formatting, structural and execution failures. The negative generator requests literal subject substitutions and falls back to minimal question rewrites. The unedited teacher's answer must exclude both the old subject and old answer. Negative KL gives each available source equal total weight and each query equal weight within its source, with coefficient 5.0 across all domains. The extraction namespace ends in `|repl2|v6`; the checkpoint key also includes calibration, mock identity, training parameters and seed.

The completed iteration 16 pilot measured API QA 0.25, greedy code Pass@1 0.0, held-out Pass@8 0.0 (six groups with zero passes each), negative controls 0.6667 and refusal rate 0.0. All six greedy code failures were runtime errors. Shared scores were 0.96 on real anchors, 1.0 on real facts, 0.9 on real code, 1.0 on general QA, retention 1.0 and KL 0.015407. The guard measured 1388.54931640625 MiB above the static model. This pilot ended after its first completed cell. The two-seed matrix uses iteration 17.

Iteration 17 extraction pilot. On seed 42 code, 12 exercises produced 1 first-pass success and 0 repaired successes. Accumulated diagnostics across the three generation rounds were 26 format failures and 7 structural failures. Only aggregate training-side telemetry was used to make the next change. The smol-smoltalk cache has 200 distinct calibration texts, 64 distinct held-out KL texts, and zero exact-string overlap.

Iteration 18 gives each model-authored task, implementation and independent assertion suite its own generation budget. The assertion prompt sees the task, documentation and function signature. A valid assertion suite stays fixed during code repair, while structurally invalid tests can be regenerated from the task and signature. The verifier checks the helper's call stack when the mock runs. Reasoning questions receive a separate full-document solve on large and small models. Every stored SFT adapter has a factor digest for paired downstream comparisons. The extraction namespace ends in `|fields|v6`.

The iteration 17 negative generator retained 24 rewritten questions and 16 smol-smoltalk queries on the pilot document. The pilot stopped after recording extraction telemetry. No held-out evaluation or optimizer result is reported for iteration 17.

### Iteration 18, seed 42

| Domain | Main held-out scores | Real anchors | Retention | KL | Guard overhead (MiB) |
| --- | --- | --- | --- | --- | --- |
| code_api | api_qa_acc 0.125, code_pass1 0.0, code_pass8 0.0, neg_ctrl_pass1 0.6667, refusal_rate 0.0 | 1.0 | 1.0 | 0.01293 | 1953.21923828125 |
| pop_culture | para_acc 0.2, multihop_acc 0.0, refusal_rate 0.0625, real_pop_acc 0.7, sibling_bleed 0.25 | 0.96 | 1.0 | 0.018896 | 1648.18359375 |
| bio_logic | direct_acc 0.0833, para_acc 0.2083, logic_1turn_acc 0.2222, refusal_rate 0.0833, sibling_bleed 0.1 | 0.92 | 1.0 | 0.020329 | 1638.33984375 |

Code had zero successes in each of the six held-out eight-sample groups. Pop and bio sibling bleed decreased relative to the historical seed 42 run. Some target knowledge scores also decreased, including bio direct accuracy and pop paraphrase accuracy.
