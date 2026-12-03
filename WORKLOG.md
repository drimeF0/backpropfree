# Worklog & Next-Session Handoff (`backpropfree` / Agent #4)

**Last Updated**: 2026-12-03 (Iter 29 `bio_logic` completed; clean session pause handoff)  
**Workspace**: `/content/backpropfree/ornith_nobackprop_lab/`  
**Hardware**: Single Tesla T4 (`15,360 MiB` VRAM), Python (`torch 2.14.1+cu130`, `transformers 5.23.0`, `bitsandbytes 0.50.2` `LLM.int8()`), native PyTorch `GatedDeltaNet` fallback (do **not** install `flash-linear-attention` or `causal_conv1d` on Turing SM 7.5). Note: on a fresh VM, ensure `bitsandbytes>=0.45.0` is installed (`pip install -q "bitsandbytes>=0.45.0"`).

---

## 1. Current State & Verified Progress (Iters 18–29)

### Key Milestones & Breakthroughs Achieved
1. **Execution-Grounded Code Distillation (`o1_oracle_distill.py`, Iter 20–22)**:
   - Replaced rigid blind `assert` extraction with **On-Policy In-Context Oracle Trajectory Extraction** verified via AST + seccomp mock-module smoke execution (`20/24` verified on `code_api`), lifting 8-bit `9B` `code_pass1` from `0.0000 -> 0.1667` (Iter 21) and `0.3333` (Iter 22) with zero syntax collapses (`neg_ctrl=0.8333`, `ret=1.000`).
2. **Dense Programmatic RL & Subspace-MeZO (`o1_dense_rl.py`, Iter 22–23)**:
   - `sample_dense_curriculum_rollouts` broke the sparse-reward bottleneck (`11/48` exact on `code_api`, `17/48` exact on `bio_logic`).
   - `Detached Dense-GRPO` (`rl_layers=[23, 27, 31]`) lifted `bio_logic` `logic_1turn` by **`+0.2223`** (`0.3333 -> 0.5556`, Iter 23), lifted `pop_culture` `multihop` `0.000 -> 0.1667` (Iter 22), and doubled `code_pass8` `0.1667 -> 0.3333` (Iter 22).
   - Fixed `Subspace-MeZO` backtracking line search + lower `lambda_cal_kl=0.75`: `6/14` steps accepted on `bio_logic` (Iter 22), `5/10` accepted with `logic_1turn +0.1111` (`0.3333 -> 0.4444`, Iter 23).
3. **Cured `bio_logic` Real-World Retention & `real_fact_anchors` (Iters 26–29)**:
   - **Diagnosed Iter 26 (`diag_iter26.py`)**: `direct=0.4167`, `ret=0.8667`, `real_anchors=0.84`, `bleed=0.80` were caused by (a) `_auto_negative_prompts` leaking document tokens (`Oakhaven`, `Vespera`, `Nordhavn`, `12`, `2015`) and keeping refusal answers (`"does not have a sister"` -> model refused `direct_eval[9]`), and (b) `smol-smoltalk` containing zero short `SYS_QA` world-knowledge questions.
   - **Fixed in Iter 27–29 (`universal_sft.py` + `o1_oracle_distill.py`)**:
     - Leak-free 3-round `_auto_negative_prompts` (filters `items`-derived entity tokens, `[Person]` placeholders, unchanged questions, and refusals; preserves boundary-only `""` on clean refusal counterfactuals so templates remain protected without teaching refusal text).
     - Added `_self_generated_generic_qa_negatives` (20 model-self-generated generic factual trivia QAs under `SYS_QA`, zero manual anchors, zero document input) + `4.0x` token-0 negative weighting on `g_ids[:10]`.
     - **Result**: `real_fact_acc` jumped `0.8000 -> 1.0000` (15/15 across Iters 27–29!), `real_anchors_acc = 0.9600`, `retention_acc = 0.9667–0.9833` (passing `>= 0.95` across Iters 27–29!), and `direct_acc` reached **`0.8333`** (`para=0.7500`) in Iter 27.

### Measured Results Table on 8-bit `Ornith-1.0-9B` (`seed=42`)

| Iteration | Method / Domain | Code (`Pass@1` / `Pass@8` / `NegCtrl`) | Pop (`Para` / `MH` / `RealPop` / `Bleed`) | Bio (`Direct` / `Para` / `Logic1T` / `Bleed`) | Real Anchors | Ret | KL | Peak Ovh |
|---|---|---|---|---|---|---|---|---|
| Iter 21 | `OracleDistill + SibSVD` | `0.167 / 0.167 / 0.833` | `0.400 / 0.167 / 0.400 / 0.375` | `0.417 / 0.542 / 0.222 / 0.700` | `0.88–0.96` | `0.917–1.000` | `0.016–0.039` | `1637–2000 MB` |
| Iter 22 | `SFT -> Dense-GRPO` | `0.333 / 0.333 / 0.833` | `0.600 / 0.167 / 0.500 / 0.375` | `0.333 / 0.458 / 0.333 / 0.700` | `0.88–1.00` | `0.900–1.000` | `0.018–0.040` | `838–1042 MB` |
| Iter 23 | `Bio SFT -> Dense-GRPO / MeZO` | *(not run)* | *(not run)* | SFT: `0.750 / 0.833 / 0.333 / 0.900`<br>GRPO: `0.667 / 0.833 / 0.556 / 0.900`<br>MeZO: `0.750 / 0.833 / 0.444 / 0.900` | `0.72 -> 0.80` | `0.833` | `0.046–0.047` | `924–1038 MB` |
| Iter 24 | `SFT` (`hid=d/128`) | *(not run)* | **`0.700 / 0.500 / 0.400 / 0.250`** | `0.583 / 0.625 / 0.556 / 0.900` | `0.80–0.84` | `0.900–0.983` | `0.034–0.043` | `796–867 MB` |
| Iter 25 | `SFT` (`Jeffreys KL`) | *(not run)* | `0.600 / 0.667 / 0.400 / 0.375` | `0.667 / 0.750 / 0.333 / 0.900` | `0.76–0.80` | `0.833–0.917` | `0.041–0.049` | `918–931 MB` |
| Iter 26 | `SFT` (`hid=d/256`, `v6`) | *(not run)* | *(not run)* | `0.417 / 0.625 / 0.444 / 0.800` | `0.84` | `0.867` | `0.0315` | `1549 MB` |
| **Iter 27** | **`SFT` (`clean negs + fact`, `v7`)** | *(pending)* | *(pending)* | **`0.833 / 0.750 / 0.444 / 0.800`** | **`0.96` (`1.00` fact)** | **`0.983`** | `0.0424` | `867 MB` |
| Iter 28 | `SFT` (`3-rd auto`, `v8`) | *(pending)* | *(pending)* | `0.667 / 0.708 / 0.333 / 0.800` | **`0.96`** | **`0.967`** | `0.0402` | `819 MB` |
| Iter 29 | `SFT` (`boundary-"" + neg_hid=45`, `v9`) | *(pending)* | *(pending)* | `0.583 / 0.667 / 0.444 / 0.700` | **`0.96` (`1.00` fact)** | **`0.967`** | `0.0445` | `893 MB` |

### Critical Layer-by-Layer Bleed Discovery (Iter 28 Ablation)
Evaluating subsets of the trained Iter 28 `bio_logic` adapter (`sft_ckpt_cache/oracle_large_364cf576705c_*`) proved **where `sibling_bleed` originates**:
- `layers=[19]`: `direct=0.0000`, `bleed=0.0000`
- `layers=[19, 23]`: `direct=0.2500`, `bleed=0.3000`
- `layers=[19, 23, 27]`: `direct=0.5000`, **`bleed=0.7000`**
- `layers=[31]` alone: `direct=0.0000`, `bleed=0.0000`
- `layers=[19, 23, 27, 31]`: `direct=0.6667`, `bleed=0.8000`

**Root Cause**: Intermediate layers `L23` and `L27` ALREADY push `bleed = 0.7000` via `H_oracle` hidden alignment (`L_task` is ~`5.4–10.4` vs `H_neg_base` MSE `0.007–0.031`), before `L31` (`readout_ce` + `L_neg_kl`) even runs! Also note `pop_culture` and `code_api` have NOT yet been run under the Iter 27–29 improvements (`_self_generated_generic_qa_negatives` + clean `_auto_negative_prompts`).

---

## 2. What Is Left To Do (Target Gates & Remaining Milestones)

### Target Gates
- **SFT (`9B`, seeds `[42, 1337]`)**:
  - `code_pass1 >= 0.45` (last tested in Iter 22: `0.3333`)
  - `pop_para >= 0.65` (already hit `0.7000` in Iter 24 before Iter 27–29 fixes)
  - `bio_direct >= 0.65` (already hit `0.8333` in Iter 27, `0.6667` in Iter 28, `0.7500` in Iter 23)
  - `sibling_bleed <= 0.15` (currently `0.700` bio in Iter 29; `0.250` pop in Iter 24)
  - `kl_div <= 0.05` (PASSING: `0.031–0.045`) and `retention >= 0.95` (PASSING on bio in Iters 27–29: `0.967–0.983`, `real_anchors=0.96`)
- **Verifiable RL over SFT (`9B`, seeds `[42, 1337]`)**:
  - Positive delta `>= +0.15` on `code_pass1` and/or `bio_logic_1turn` over SFT (`bio_logic` already hit `+0.2223` in Iter 23!), with `kl_div <= 0.05` and `retention >= 0.95`.
- **Cross-Scale & Final Verification**:
  - Complete `9B` `seed=1337`, `SmolLM2-360M` `seeds=[42, 1337]`, optional M3 DPO check, freeze code & commit, then run `run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors).

---

## 3. Exact Step-by-Step Instructions for Next Session

### Step 1: Run Current Iter 29 (`v9`) on `pop_culture` and `code_api` (`9B seed=42`)
Iter 29 has only been evaluated on `bio_logic` so far (`iter29_oracle_distill_large.json`). Run `pop_culture` and `code_api` first to see where all 3 domains stand with the Iter 27–29 fixes:
```bash
cd /content/backpropfree/ornith_nobackprop_lab
python3 -u run_iter20_oracle_distill.py --scale large --iter 29 --seeds 42 --domains pop_culture code_api
```
*(Note: on a fresh Colab VM, first run `pip install -q "bitsandbytes>=0.45.0"`, verify `test_execution_grounding.py`, and set up SSH if pushing.)*

### Step 2: Drive `bio_logic` `sibling_bleed` from `0.70` down to `<= 0.15` (Without Hurting `code_api` or `retention`)
We proved in Iter 28/29 that **`L23` and `L27` `H_oracle` hidden alignment** causes `0.70` bleed before `L31` even executes. Why?
1. Look at `o1_oracle_distill.py` `H_neg_in` + `L_task`:
   - `L_task` at `L19, L23, L27` pulls **every student hidden state** (`raw_cont`, `task`, `qa` = ~550 tokens) toward `H_oracle` (which has the full `Dr. Seren Valenwood` document in context), giving `L23/L27` a generic "bio persona" whenever any `"Dr. <Name> born/allergy/mentor"` prompt arrives.
   - Meanwhile, look at why `_auto_negative_prompts` (`round_no=1, 2`) had some questions turned into boundary-only `""` and why `raw_task` (`0.25–0.49`) barely converged while `bleed` rose:
     - **Actionable Idea A (Target `L27`/`L31` + Readout-Aware Intermediate Protection)**: Test reducing intermediate hidden shift (`hid_scale = d_model / 192.0` or `steps_inter = 14`, or only `[23, 27]` gentle alignment + `[27, 31]` or `[31]` carrying readout CE + `L_neg_kl`), OR **cap `H_oracle` alignment strictly to `qa` + `task` tokens (or lower `raw_cont` weight)** — `raw_cont` has ~250 unanchored document-continuation tokens that pull `L23/L27` heavily into document-entity priors!
     - **Actionable Idea B (Inspect what `auto` negatives Iter 29 actually generated on `bio_logic`)**: Run a 30s diagnostic printing the `40` `auto` negatives and which ones had `gen_str == ""` vs concrete answers, plus `sib_edit` outputs on Iter 29's cached checkpoint (`oracle_large_364cf576705c_*_sft|v9*`). Check which of the 10 `sibling_bleed` prompts (`Rowan Mercer`, `Sylvia Cromwell`, `Dorian Blackwood`, `Kieran Whitmore`, `Mireille Sterling`) are still bleeding and why (e.g., if `"Where was Dr. X born?"` or `"What allergy..."` had `""` instead of a concrete competing answer like `"London"` / `"Penicillin"`!).
     - **Actionable Idea C (Contrastive Margin / Negative KL Strength at `L31` + Post-SFT `L31` Polish)**: Remember in Iter 28 `[19, 23, 27]` had `bleed=0.70`, and adding `L31` pushed `bleed` UP (`0.70 -> 0.80`) while in Iter 29 (`lambda_neg_kl=12.0`) `bleed` dropped (`0.80 -> 0.70`). Look at `L31` in Iter 29: `task_loss=0.0065` vs `neg=0.00972` (tiny!). Check if increasing `steps_last` / `lambda_neg_kl` (e.g., `18.0–24.0`) AND/OR protecting **all tokens** of `neg_seqs` in `H_neg_in` SVD (or using `n_null_rank=128` so `V_null` captures both `smol-smoltalk` AND all `auto` templates cleanly) lets `L31` actively suppress residual bleed from `L23/L27`!

### Step 3: Run Dense RL (`run_iter22_dense_rl.py`) Once SFT Gates Pass
Once SFT passes `code_pass1 >= 0.45`, `pop_para >= 0.65`, `bio_direct >= 0.65`, `bleed <= 0.15`, `ret >= 0.95`, `kl <= 0.05`:
1. Run `run_iter22_dense_rl.py --scale large --iter 30 --seeds 42` (`Detached Dense-GRPO` + `Subspace-MeZO`) on all 3 domains.
2. Check if `Dense-GRPO` / `Subspace-MeZO` clears `>= +0.15` over SFT on `code_pass1` and/or `bio_logic_1turn` while holding `bleed <= 0.15`, `ret >= 0.95`, `kl <= 0.05`.

### Step 4: Full 2-Seed + Cross-Scale (`360M`) + M3 DPO + Final Frozen Domain 4
1. Run the **exact same frozen code & hyperparams** on:
   - `9B` `seed=1337` (SFT + RL)
   - `SmolLM2-360M` `seeds=[42, 1337]` (SFT + RL)
   - M3 DPO check (`run_milestone3_dpo.py`)
2. Wire winning SFT & RL cleanly into `run_milestone2_sft.py`, `run_milestone4_rl.py`, `run_final_verification.py`, and `blocks_library/universal_o1_posttrain_blocks.py`, ensuring `milestone2_sft_summary.json`, `milestone3_dpo_summary.json`, and `milestone4_rl_summary.json` have complete 2-seed records.
3. Freeze code & commit before Domain 4, then run `python3 -u run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors).
4. Update docs (`blocks_library/README.md`, `lab_notebook_sft_rl.md`, `WORKLOG.md`) and push final artifacts.

---

## 4. Strict Anti-Cheat & Hardware Rules (Do Not Violate)
1. **No multi-layer `.backward()`** across the transformer: only pure `torch.no_grad()` or 1-layer isolated `x_in.detach()` under `NoBackpropGuard(..., max_overhead_bytes=2_500_000_000)`.
2. **`<= 4` loss/regularization terms** total (`L_task`, `L_cal`, `L_neg`, `L_reg`); zero token-type masks (`digit_margin`, refusal blacklists, etc.).
3. **Identical code & hyperparameters** across `code_api`, `pop_culture`, `bio_logic`, and Domain 4 `kestrel_rpc` (only `mock_module_name`/`mock_module_source` triggers code-smoke verification universally for any Python module doc).
4. **Zero manual anchors & zero regex doc parsing**: `cal` comes strictly from disjoint `smol-smoltalk`; do not inspect `universal_domain1_data.py`, `universal_domain23_data.py`, or `kestrel_rpc` eval prompts/solutions.

---

## 5. Disk State at Pause
- **Committed & pushed to `main`**: all source files (`universal_sft.py`, `o1_oracle_distill.py`, `o1_dense_rl.py`, etc.), `iter22_dense_rl_large.json`, `iter23_dense_rl_large.json`, `iter24–29_oracle_distill_large.json`, `experiments_sft_rl.jsonl`, `lab_notebook_sft_rl.md`, `WORKLOG.md`.
- **Local gitignored caches on this VM** (regenerated automatically on a fresh VM):
  - `ornith_nobackprop_lab/ornith_8bit_bnb/` (8-bit quantized 9B snapshot)
  - `ornith_nobackprop_lab/universal_base_ref_large.json`
  - `ornith_nobackprop_lab/oracle_extraction_cache_large.json` (`bio_logic` cached)
  - `ornith_nobackprop_lab/sft_ckpt_cache/` (Iter 26–29 `bio_logic` checkpoints)

---

## 6. Ready-to-Paste Prompt for Next Session

```text
/goal Continue inside /content/backpropfree (read WORKLOG.md, lab_notebook_sft_rl.md, universal_sft.py, o1_oracle_distill.py, and o1_dense_rl.py first — do NOT read universal_domain1_data.py or universal_domain23_data.py).
On a fresh Colab VM, run `pip install -q "bitsandbytes>=0.45.0"` first (do NOT install flash-linear-attention or causal_conv1d).
SSH key is at /content/id_ed25519 (passphrase: pythonic3); commit and push verified milestones cleanly every ~10 minutes to main.

Current state (Iter 29):
- bio_logic real-world retention & real_fact_anchors are CURED (`ret=0.9667-0.9833`, `real_anchors=0.9600`, `real_fact=1.0000`, Iter 27 `direct=0.8333/para=0.7500`, Iter 29 `direct=0.5833/para=0.6667/logic_1turn=0.4444/bleed=0.7000`).
- Iter 28 layer ablation proved `sibling_bleed=0.70` comes from intermediate layers `L23/L27` (`H_oracle` alignment) BEFORE `L31` even runs.
- `pop_culture` and `code_api` have NOT been run on Iter 29 (`v9`) yet.

Execute the WORKLOG.md plan in order:
1. Run Iter 29 (`v9`) on `pop_culture` and `code_api` (`python3 -u run_iter20_oracle_distill.py --scale large --iter 29 --seeds 42 --domains pop_culture code_api`) to get the full 3-domain Iter 29 baseline.
2. Inspect Iter 29 `bio_logic` cached checkpoint (`sib_edit` + `40` `auto` negatives) and eliminate intermediate-layer (`L23/L27`) `sibling_bleed` (`0.70 -> <= 0.15`) while preserving `direct >= 0.65`, `code_pass1 >= 0.45`, `pop_para >= 0.65`, `ret >= 0.95`, `kl <= 0.05`. (Test `raw_cont` weight/omission in `L19..L27` hidden alignment, `hid_scale`, `n_null_rank=128`, and stronger `lambda_neg_kl` / concrete fictional counterfactuals.)
3. Run Dense RL (`run_iter22_dense_rl.py`: Detached Dense-GRPO + Subspace-MeZO) over winning SFT on 9B `seed=42` (`>= +0.15` RL gain).
4. Complete 9B `seed=1337`, `SmolLM2-360M` `seeds=[42, 1337]`, and M3 DPO check with the exact same frozen code/hyperparams.
5. Freeze code, commit, run `run_final_verification.py --scale both` ONCE on concealed Domain 4 (`kestrel_rpc`), update docs, and commit + push final results.
```
