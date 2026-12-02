# Worklog & Next-Session Handoff (`backpropfree` / Agent #4)

**Last Updated**: 2026-12-02 (after commit `3df27c4`)  
**Workspace**: `/content/backpropfree/ornith_nobackprop_lab/`  
**Hardware**: Single Tesla T4 (`15,360 MiB` VRAM), Python + `bitsandbytes` `LLM.int8()`, native PyTorch `GatedDeltaNet` fallback (do **not** install `flash-linear-attention` or `causal_conv1d` on Turing SM 7.5).

---

## 1. Current State & Verified Progress

### What Was Fixed From Earlier Sessions (Iter 16–18 Audit)
1. **Truncated sibling negatives (`universal_sft.py`)**: `_auto_negative_prompts` previously filled `accepted[:24]` completely with `round_no == 0` (real subjects), silently discarding all `round_no == 1` (unrelated fictional siblings). Fixed to a strict 50/50 split (up to 12 real/stdlib + up to 12 unrelated fictional).
2. **Excessive `neg_kl` (`5.0` -> `1.25–2.0`)**: `lambda_neg_kl = 5.0` with 24 template-matched negatives inflated `neg_kl` ~15× (`0.057–0.075`) and overwhelmed `L_task` (`bio_logic direct`: `0.50 -> 0.0833`; `pop_culture para`: `0.50 -> 0.20`).
3. **Rigid self-authored `assert` puzzle bottleneck (`universal_sandbox.py`)**: Requiring the model to blindly guess literal `assert` outputs rejected ~90% of candidates (`2/22` kept, `failed_structure=60`). Replaced in `o1_oracle_distill.py` with **On-Policy In-Context Oracle Trajectory Extraction** verified via AST + seccomp mock-module smoke execution (`check_smoke_exercise`), lifting verified code trajectories to **`20/24`** (`15` first-pass + `5` repaired).
4. **Unanchored raw continuations (`universal_sft.py`)**: Middle-paragraph continuation pairs lacked document headers, teaching pronoun/template bleed; now anchored to the document header line.

### Measured Results So Far on 8-bit `Ornith-1.0-9B` (`seed=42`)

| Iteration | Method | Code (`api_qa` / `Pass@1` / `Pass@8` / `NegCtrl`) | Pop (`Para` / `MH` / `RealPop` / `Bleed`) | Bio (`Direct` / `Para` / `Logic1T` / `Bleed`) | Real Anchors | Ret | KL | Peak Ovh |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Iter 18 (`fields\|v6`) | `ResSkip SFT` | `0.125 / 0.000 / 0.000 / 0.667` | `0.200 / 0.000 / 0.700 / 0.250` | `0.083 / 0.208 / 0.222 / 0.100` | `0.92–1.00` | `1.000` | `0.013–0.020` | `1638–1953 MB` |
| Iter 19 (`diag`) | `InContext_Oracle` | `— / 0.833 / — / —` (`5/6`) | — | — | — | — | — | — |
| Iter 19 (`diag`) | `ResSkip SFT (2-task)` | `0.250 / 0.000 / — / 0.667` | — | `neg=5.0: 0.333 / 0.458 / 0.333 / 0.40`<br>`neg=1.25: 0.500 / 0.500 / 0.111 / 0.60` | `0.92–1.00` | `0.983–1.000` | `0.018–0.025` | — |
| Iter 20 (`oracle_v1`) | `OracleDistill` | `0.250 / 0.000 / 0.167 / 0.667` (`12/20` kept) | `0.300 / 0.167 / 0.700 / 0.250` | `0.500 / 0.542 / 0.222 / 0.600` | `0.92–0.96` | `0.933–1.000` | `0.019–0.030` | `1636–1964 MB` |
| **Iter 21 (`oracle_v2`)** | **`OracleDistill + SibSVD`** | **`0.125 / 0.167 / 0.167 / 0.833`** (`20/24` kept) | `0.400 / 0.167 / 0.400 / 0.375` | `0.417 / 0.542 / 0.222 / 0.700` | `0.88–0.96` | `0.917–1.000` | `0.016–0.039` | `1642–2000 MB` |

**Key Breakthrough in Iter 21**: Broke the `0.00 Pass@1` wall on `9B code_api` (`code_pass1 = 0.1667`, `neg_ctrl = 0.8333`, `KL = 0.0165`, `ret = 1.0`) with zero syntax/degeneracy collapses.

### Already Implemented & Unit-Tested (Not Yet Run on GPU)
- [o1_dense_rl.py](ornith_nobackprop_lab/o1_dense_rl.py):
  - `sample_dense_curriculum_rollouts`: deterministic dense programmatic rewards (`[0.0, 1.0]`) + AST-signature / self-extracted-QA curriculum hints ONLY when a training group has near-zero variance (`eval` uses zero hints).
  - `synthesize_subspace_mezo_rl`: **Mechanism 2** pure `torch.no_grad()` Antithetic Two-Point Subspace-MeZO/ES optimizing `[r, r]` mixing matrices (`2,048` params) **jointly across all `rl_layers`** against end-to-end clipped GRPO + ref-KL + cal-KL.
- [universal_sandbox.py](ornith_nobackprop_lab/universal_sandbox.py): `score_code_dense_in_sandbox` (`0.00 -> 0.15 -> 0.25 -> 0.45 -> 0.70 -> 1.00` tiers) verified by 5/5 passing tests in [test_execution_grounding.py](ornith_nobackprop_lab/test_execution_grounding.py).
- [run_iter22_dense_rl.py](ornith_nobackprop_lab/run_iter22_dense_rl.py): A/B runner comparing **Rule (a) Single-Layer Detached Dense-GRPO** vs **Rule (b) Pure `no_grad()` Joint Subspace-MeZO GRPO** starting from cached Iter 21 SFT checkpoints (`sft_ckpt_cache/oracle_large_*.pt`).

### Disk State Note
- **Committed & pushed to `main`**: all source files, `diag_iter19_results.json`, `iter20_oracle_distill_large.json`, `iter21_oracle_distill_large.json`, `experiments_sft_rl.jsonl`, `lab_notebook_sft_rl.md`.
- **Local gitignored caches on this machine** (automatically regenerated if on a new VM):
  - `ornith_nobackprop_lab/ornith_8bit_bnb/` (8-bit quantized 9B snapshot)
  - `ornith_nobackprop_lab/universal_base_ref_large.json`
  - `ornith_nobackprop_lab/oracle_extraction_cache_large.json`
  - `ornith_nobackprop_lab/sft_ckpt_cache/oracle_large_*.pt` (Iter 21 SFT adapters for `code_api`, `bio_logic`, `pop_culture` `seed=42`)

---

## 2. What Is Left To Do (Target Gates & Remaining Milestones)

### Remaining Target Gates
- **SFT (`9B`, seeds `[42, 1337]`)**:
  - `code_pass1 >= 0.45` (currently `0.1667` on s42)
  - `pop_para >= 0.65` (currently `0.4000` on s42)
  - `bio_direct >= 0.65` (currently `0.4167` on s42)
  - `sibling_bleed <= 0.15` (currently `0.375` pop / `0.700` bio on s42)
  - `kl_div <= 0.05` (PASSING: `0.016–0.039`) and `retention >= 0.95` (currently `1.00` code, `0.967` bio, `0.917` pop)
- **Verifiable RL over SFT (`9B`, seeds `[42, 1337]`)**:
  - Positive delta `>= +0.15` on `code_pass1` and/or `bio_logic_1turn` over the SFT starting checkpoint, with `kl_div <= 0.05` and `retention >= 0.95`.
- **Cross-Scale & Final Verification**:
  - Run the **exact same** winning SFT → RL (+ optional M3 DPO) pipeline on:
    1. `9B` `seed=1337` (completing 2-seed 9B)
    2. `SmolLM2-360M` (`seeds=[42, 1337]`)
    3. Optional M3 DPO stack check (`run_milestone3_dpo.py`)
  - Freeze all code/hyperparameters completely, then run `run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors).
  - Update [blocks_library/universal_o1_posttrain_blocks.py](ornith_nobackprop_lab/blocks_library/universal_o1_posttrain_blocks.py), [blocks_library/README.md](ornith_nobackprop_lab/blocks_library/README.md), and [lab_notebook_sft_rl.md](ornith_nobackprop_lab/lab_notebook_sft_rl.md) with final 2-seed Small vs Large tables.

---

## 3. Exact Step-by-Step Instructions for Next Session

### Step 1 (Immediate — Iteration 22): Test Dense RL + Subspace-MeZO on Cached Iter 21 Checkpoints
Run [run_iter22_dense_rl.py](ornith_nobackprop_lab/run_iter22_dense_rl.py) right away (reuses `sft_ckpt_cache/oracle_large_*.pt` in ~15–20 min total):
```bash
cd /content/backpropfree/ornith_nobackprop_lab
python3 -u run_iter22_dense_rl.py --scale large --iter 22 --seeds 42 --domains code_api bio_logic pop_culture
```
Evaluate:
- Does **Rule (a) Detached Dense-GRPO** (`rl_layers=[15, 19, 23, 27]`) or **Rule (b) Pure `no_grad()` Joint Subspace-MeZO GRPO** lift `code_pass1` (`> 0.1667`), `bio_logic_1turn` (`> 0.2222`), and `pop_multihop` (`> 0.1667`)?
- Log results to `lab_notebook_sft_rl.md` and inspect `rollout_stats` (`non_trivial_groups`, `hinted_tasks`, `mean_rollout_reward`).

### Step 2 (Iteration 23): Fix the Two Remaining SFT Bottlenecks Observed in Iter 21
Look at `task-306.log` from Iter 21 to see **exactly why** SFT stopped at `code_pass1=0.1667`, `bio_direct=0.4167`, `bio_bleed=0.700`, `pop_ret=0.9167`:

1. **Bottleneck A — Intermediate layers `L19, L23, L27` barely moved (`task_loss = 0.51 -> 0.36 -> 0.33`)**:
   - **Cause**: In `o1_oracle_distill.py`, `rel_l2 = (pred - tgt)^2 / ||tgt||^2` divides by `||tgt||^2 ≈ 16,384` (since `d_model = 4096`), making hidden-alignment gradients ~100× smaller than `L31` CE! As a result, `L19..L27` barely shifted from base and left `L31` carrying almost the entire load (`L31 task_loss = 0.06`, overfitting `L31` and hurting `pop_culture` retention `0.9167` / `KL=0.0388`).
   - **Fix**:
     - Scale `rel_l2` by `d_model / 64.0` (or replace `rel_l2` with RMS-normalized MSE: `((pred - tgt) / tgt_rms).pow(2).mean()` where `tgt_rms = tgt.norm(dim=-1, keepdim=True) / sqrt(d_model)`), AND/OR increase `lr_b_hid` so `L19, L23, L27` `task_loss` actually converges to `<= 0.12`!
     - **And/or test Mechanism 2 Joint Subspace-MeZO refinement after SFT** across `[19, 23, 27, 31]` (in `no_grad()`) on sequence CE + `cal_kl` + `neg_kl` so all 4 layers coordinate jointly on multi-token code generation!
     - Also check `code_api` failures from Iter 21's 5 missed tasks (`['runtime', 'runtime', 'runtime', 'ok', 'runtime', 'runtime']`) using a 20-second traceback check on `sft_ckpt_cache/oracle_large_febab4361d96_*.pt` before editing, so we verify whether the remaining misses are `L19..L27` underfitting or missing API methods in the 20 extracted code items.

2. **Bottleneck B — `bio_logic` `bleed=0.70` and `pop_culture` `bleed=0.375`**:
   - **Cause**: In `o1_oracle_distill.py` `L31`, `negative_weights` spreads `neg_kl` uniformly over all ~12–16 tokens of the unedited model's refusal/answer (`"I do not have enough information..."`), giving **token-0** only ~`1/12` of the query weight while `L_task` pushes injected answers at token-0 with weight `1.0`. (Contrast with `iter_9_unified_transfer.py` line 466, which got `bleed=0.05` on 9B using `3.0x` token-0 weighting on negatives!)
   - **Fix**:
     - Weight **token-0 (`neg_pos[i][0]`) by `3.0x`** (normalized within each query, zero new loss terms!) in `negative_weights` inside `o1_oracle_distill.py`.
     - Ensure `H_cal_base` / `H_neg_base` preservation on `L19..L27` uses the same scale-normalized RMS metric so `V_null` + hidden preservation holds `bleed <= 0.15` AND `retention >= 0.95` without fighting `L31` CE.
     - Also verify why `n_auto_negatives = 24` in `o1_oracle_distill.py` had `round 0` vs `round 1` balance on `bio_logic` (log the actual generated `auto` negatives to confirm `round 1` unrelated fictional entities are clean).

### Step 3 (Iterations 24–25): Full Multi-Seed & Cross-Scale Sweep
Once `9B` (`seed=42`) clears the SFT (`>= 0.45` code, `>= 0.65` pop/bio, `bleed <= 0.15`, `KL <= 0.05`, `ret >= 0.95`) and RL (`>= +0.15` over SFT) gates:
1. Run the **exact same code & hyperparameters** on `9B` `seed=1337` (SFT + Dense RL/MeZO).
2. Run the **exact same code & hyperparameters** on `SmolLM2-360M` (`seeds=[42, 1337]`, SFT + Dense RL/MeZO).
3. Run M3 DPO check (`run_milestone3_dpo.py` updated to load the winning M2 SFT checkpoint key if desired, or verify `SFT -> DenseRL` vs `SFT -> DPO`).

### Step 4 (Final Freeze & Concealed Domain 4):
1. Wire the winning M2 SFT (`o1_oracle_distill`) and M4 RL (`o1_dense_rl`) cleanly into:
   - `run_milestone2_sft.py`, `run_milestone4_rl.py`, `run_final_verification.py`, and `blocks_library/universal_o1_posttrain_blocks.py`.
   - Ensure `milestone2_sft_summary.json`, `milestone3_dpo_summary.json`, and `milestone4_rl_summary.json` have complete 2-seed (`42`, `1337`) records matching `run_final_verification.py`'s integrity check.
2. **Freeze all code and hyperparameters** (commit before running Domain 4 so `git rev-parse HEAD` in `final_heldout_verification.json` is clean!).
3. Run `python3 -u run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors).
4. Update `blocks_library/universal_o1_posttrain_blocks.py`, `blocks_library/README.md`, `lab_notebook_sft_rl.md`, and `WORKLOG.md`, then commit & push final artifacts.

---

## 4. Strict Anti-Cheat & Hardware Rules (Do Not Violate)
1. **No multi-layer `.backward()`** across the transformer: only pure `torch.no_grad()` or 1-layer isolated `x_in.detach()` under `NoBackpropGuard(..., max_overhead_bytes=2_500_000_000)`.
2. **`<= 4` loss/regularization terms** total (`L_task`, `L_cal`, `L_neg`, `L_reg`); zero token-type masks (`digit_margin`, refusal blacklists, etc.).
3. **Identical code & hyperparameters** across `code_api`, `pop_culture`, `bio_logic`, and Domain 4 `kestrel_rpc` (only `mock_module_name`/`mock_module_source` triggers code-smoke verification universally for any Python module doc).
4. **Zero manual anchors & zero regex doc parsing**: `cal` comes strictly from disjoint `smol-smoltalk`; do not inspect `universal_domain1_data.py`, `universal_domain23_data.py`, or `kestrel_rpc` eval prompts/solutions.

---

## 5. Ready-to-Paste Prompt for Next Session

```text
/goal Continue inside /content/backpropfree (read WORKLOG.md, lab_notebook_sft_rl.md, o1_oracle_distill.py, and o1_dense_rl.py first — do NOT read universal_domain1_data.py or universal_domain23_data.py).
SSH key is at /content/id_ed25519 (passphrase: pythonic3); commit and push verified milestones cleanly to main.

Execute the WORKLOG.md plan in order:
1. Iter 22: Run `python3 -u run_iter22_dense_rl.py --scale large --iter 22 --seeds 42 --domains code_api bio_logic pop_culture` on the cached Iter 21 9B SFT checkpoints to evaluate Detached Dense-GRPO vs Joint Subspace-MeZO GRPO.
2. Iter 23: Fix the two remaining SFT bottlenecks in o1_oracle_distill.py: (a) scale-normalize intermediate hidden alignment (L19/L23/L27) so task_loss actually converges (instead of dividing by ||tgt||^2 ~ 16384), plus optional joint no_grad Subspace-MeZO polish across SFT layers, and (b) 3.0x token-0 weighting on negative_weights (no extra loss terms) to drive sibling_bleed <= 0.15 and retention >= 0.95 while hitting code_pass1 >= 0.45, pop_para >= 0.65, bio_direct >= 0.65. Re-run SFT -> Dense RL on 9B seed=42.
3. Complete 9B seed=1337, SmolLM2-360M seeds=[42, 1337], and M3 DPO check with the exact same frozen code/hyperparams.
4. Freeze code, commit, run `run_final_verification.py --scale both` ONCE on concealed Domain 4 (kestrel_rpc), update blocks_library/universal_o1_posttrain_blocks.py & docs, and commit + push final verified results.
```
