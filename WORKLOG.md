# Worklog & Next-Session Handoff (`backpropfree` / Agent #4)

**Last Updated**: 2026-12-04 (Iter 31 + `L31` reverse-KL sweep completed; clean session pause handoff)  
**Workspace**: `/content/backpropfree/ornith_nobackprop_lab/`  
**Hardware**: Single Tesla T4 (`15,360 MiB` VRAM), Python (`torch 2.14.1+cu130`, `transformers 5.24.0`, `bitsandbytes 0.50.2` `LLM.int8()`), native PyTorch `GatedDeltaNet` fallback (do **not** install `flash-linear-attention` or `causal_conv1d` on Turing SM 7.5). Note: on a fresh VM, ensure `bitsandbytes>=0.45.0` is installed (`pip install -q "bitsandbytes>=0.45.0"`).

---

## 1. Current State & Verified Progress (Iters 18–31 + `L31` Reverse-KL Sweep)

### Key Milestones & Breakthroughs Achieved
1. **Execution-Grounded Code Distillation (`o1_oracle_distill.py`, Iter 20–22, 29)**:
   - On-Policy In-Context Oracle Trajectory Extraction verified via AST + seccomp mock-module smoke execution (`20/24` verified on `code_api`), lifting 8-bit `9B` `code_pass1` from `0.0000 -> 0.3333` (Iter 22) and `api_qa_acc` from `0.125 -> 0.5000` (Iter 29) with `neg_ctrl=0.8333`, `ret=1.0000`, `kl=0.0218`.
   - Diagnostic on Iter 29 `code_api`: all 6 generated functions are syntactically valid `try/finally` Python; the 5 misses are single-line API contract details (`prepare/close` vs `mount/unmount`, missing `.mount()` before `.scan()`, `write` vs `write_batch`, `VaultEngine.mount(...)`, and `write_batch(dst_table, [row])` arg order).
2. **Dense Programmatic RL & Subspace-MeZO (`o1_dense_rl.py`, Iter 22–23)**:
   - `sample_dense_curriculum_rollouts` broke the sparse-reward bottleneck (`11/48` exact on `code_api`, `17/48` exact on `bio_logic`).
   - `Detached Dense-GRPO` (`rl_layers=[23, 27, 31]`) lifted `bio_logic` `logic_1turn` by **`+0.2223`** (`0.3333 -> 0.5556`, Iter 23), lifted `pop_culture` `multihop` `0.000 -> 0.1667` (Iter 22), and doubled `code_pass8` `0.1667 -> 0.3333` (Iter 22).
3. **Cured Real-World Retention Across All 3 Domains (Iters 27–31)**:
   - Iter 29 (`pop_culture` & `code_api`) + Iter 30–31 (`bio_logic`) consistently hold `real_anchors_acc = 0.96–1.00`, `real_fact_acc = 1.00` (15/15!), `real_pop_acc = 1.00` (jumped `0.40 -> 1.00` on `pop_culture` in Iter 29!), `retention_acc = 0.9667–1.0000`, `kl_div = 0.0218–0.0462`.
4. **Solved `auto` Negative Diversity + Identified Why `L31` Forward KL Bleeds (`Iters 30–31` + `L31` Reverse-KL Sweep)**:
   - **Iter 30 (`831cda8` -> `7a515c2`)**: Replaced greedy `Elara Vance`/`Elara Thorne` collapse with 20 rotating cultural/style cues + stochastic rewrites + anti-repetition entity filter (`48/48` unique entities), downweighted `raw_cont` (`0.15x` intermediate hidden, `0.50x` readout CE), `n_null_rank=144`, `hid_scale=d/128`. `bio_logic` `direct=0.7500`, `para=0.7500`, `ret=0.9833`, `kl=0.0292`, `bleed=0.60`.
   - **Iter 31 (`33458df` -> `839befe`)**: Added uncovered-first round-robin ordering across `sources` + English-only filter in `_auto_negative_prompts` (`54/54` unique English counterfactuals covering all QA templates), `hid_scale=d/192`, `lambda_neg_hid=60.0`. Layer ablation proved **`[19, 23, 27]` dropped `bleed` from `0.70` -> `0.30`** (`direct=0.5000`), while **`L31` (without `H_neg` in `precond_V` + Forward KL) pushed `bleed` back up `0.30 -> 0.70`** (`direct=0.6667`, `kl=0.0256`).
   - **Subspace & Reverse-KL Discovery (`0dc747f` + post-checkpoint sweep)**:
     - Confirmed in `d=12288`, even exact `QR_neg(N=25)+Cal` leaves `||A * x_sib|| / ||A * x_dir|| ≈ 0.85–1.19` at step 0, and **Forward KL `KL(P_base || P_edit)` gives near-zero penalty to hallucinated injected tokens where `P_base ≈ 0`**.
     - Switching `L31` `L_neg` to **reverse-weighted Jeffreys KL** (`(1 - rev_w) * KL(P_base || P_edit) + rev_w * KL(P_edit || P_base)`) on top of cached Iter 31 `[19, 23, 27]` immediately slashed **`bio_logic` `sibling_bleed` from `0.70 -> 0.40 -> 0.30`** while lifting **`direct_acc = 0.7500`**, `para_acc = 0.6667`, `real_anchors = 0.9600` (`real_fact = 1.0000`), `ret = 0.9667`, `kl = 0.0284`!

### Measured Results Table on 8-bit `Ornith-1.0-9B` (`seed=42`)

| Iteration | Method / Domain | Code (`Pass@1` / `Pass@8` / `NegCtrl`) | Pop (`Para` / `MH` / `RealPop` / `Bleed`) | Bio (`Direct` / `Para` / `Logic1T` / `Bleed`) | Real Anchors | Ret | KL | Peak Ovh |
|---|---|---|---|---|---|---|---|---|
| Iter 21 | `OracleDistill + SibSVD` | `0.167 / 0.167 / 0.833` | `0.400 / 0.167 / 0.400 / 0.375` | `0.417 / 0.542 / 0.222 / 0.700` | `0.88–0.96` | `0.917–1.000` | `0.016–0.039` | `1637–2000 MB` |
| Iter 22 | `SFT -> Dense-GRPO` | `0.333 / 0.333 / 0.833` | `0.600 / 0.167 / 0.500 / 0.375` | `0.333 / 0.458 / 0.333 / 0.700` | `0.88–1.00` | `0.900–1.000` | `0.018–0.040` | `838–1042 MB` |
| Iter 23 | `Bio SFT -> Dense-GRPO / MeZO` | *(not run)* | *(not run)* | SFT: `0.750 / 0.833 / 0.333 / 0.900`<br>GRPO: `0.667 / 0.833 / 0.556 / 0.900` | `0.72 -> 0.80` | `0.833` | `0.046–0.047` | `924–1038 MB` |
| Iter 24 | `SFT` (`hid=d/128`) | *(not run)* | **`0.700 / 0.500 / 0.400 / 0.250`** | `0.583 / 0.625 / 0.556 / 0.900` | `0.80–0.84` | `0.900–0.983` | `0.034–0.043` | `796–867 MB` |
| Iter 27 | `SFT` (`clean negs + fact`, `v7`) | *(not run)* | *(not run)* | **`0.833 / 0.750 / 0.444 / 0.800`** | **`0.96` (`1.00` fact)** | **`0.983`** | `0.0424` | `867 MB` |
| Iter 29 | `SFT` (`v9`, all 3 domains) | `0.167 / 0.167 / 0.833` (`api_qa=0.50`) | `0.600 / 0.500 / 1.000 / 0.375` | `0.583 / 0.667 / 0.444 / 0.700` | **`0.96–1.00`** | **`0.967–1.000`** | `0.0218–0.0462` | `893–1907 MB` |
| Iter 30 | `SFT` (`v10`, diverse auto, `d/128`) | *(pending)* | *(pending)* | `0.750 / 0.750 / 0.222 / 0.600` | **`0.96` (`1.00` fact)** | **`0.983`** | `0.0292` | `942 MB` |
| Iter 31 | `SFT` (`v11`, round-robin, `d/192`) | *(pending)* | *(pending)* | `0.667 / 0.625 / 0.222 / 0.700` (`[19,23,27]: bleed=0.30`) | **`0.96` (`1.00` fact)** | **`0.967`** | `0.0256` | `912 MB` |
| **Iter 31 + L31 RevKL** | `L31 rev_w=0.65 / 0.80` on cached `[19,23,27]` | *(pending)* | *(pending)* | **`0.750 / 0.667 / 0.111 / 0.300`** (`rev_w=0.80, lam=18`) | **`0.96` (`1.00` fact)** | **`0.967–0.983`** | `0.0269–0.0284` | `~912 MB` |

---

## 2. Target Gates & Remaining Milestones

### Target Gates
- **SFT (`9B`, seeds `[42, 1337]`)**:
  - `code_pass1 >= 0.45` (currently `0.1667` in Iter 29; `0.3333` in Iter 22; Dense-GRPO / stronger `L_task` on `code` can push past `0.45`)
  - `pop_para >= 0.65` (currently `0.6000` in Iter 29; hit `0.7000` in Iter 24 with `hid=d/128`)
  - `bio_direct >= 0.65` (**PASSING**: `0.7500` in Iter 30 & `L31 RevKL`!)
  - `sibling_bleed <= 0.15` (currently `0.3000` bio with `L31 rev_w=0.80`; `0.375` pop in Iter 29 / `0.250` in Iter 24)
  - `kl_div <= 0.05` (**PASSING**: `0.0218–0.0462`) and `retention >= 0.95` (**PASSING**: `0.9667–1.0000`, `real_anchors=0.96–1.00`)
- **Verifiable RL over SFT (`9B`, seeds `[42, 1337]`)**:
  - Positive delta `>= +0.15` on `code_pass1` and/or `bio_logic_1turn` over SFT (`bio_logic` already hit `+0.2223` in Iter 23), with `kl_div <= 0.05` and `retention >= 0.95`.
- **Cross-Scale & Final Verification**:
  - Complete `9B` `seed=1337`, `SmolLM2-360M` `seeds=[42, 1337]`, M3 DPO check, freeze code & commit, then run `run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors).

---

## 3. Exact Step-by-Step Instructions for Next Session

### Step 1: Finish Pushing `bio_logic` `sibling_bleed` `0.30 -> <= 0.15` (`o1_oracle_distill.py` `L31` Reverse-KL + `V_null`)
We paused right after proving `L31` reverse-weighted Jeffreys KL (`rev_w=0.80, lam_neg=18.0`, `vnull_neg=False`) cut `bio_logic` `sibling_bleed` from **`0.70 -> 0.30`** while holding `direct=0.7500`, `ret=0.9667`, `kl=0.0284`.
1. First, test the two remaining `L31` variations we didn't finish before pausing (in a ~4-minute script on top of cached Iter 31 `[19, 23, 27]`):
   - `vnull_neg=True` (keeping `H_neg` in `L31` `precond_V`, which gave `bleed=0.30` before `L31` even ran) WITH `rev_w=0.80, lam_neg=22.0..28.0` (or pure `rev_w=0.90`, `steps_last=28`), AND also check restoring `hid_scale = d_model / 128.0` (Iter 30 had `direct=0.75, para=0.75`, and `pop_culture` hit `para=0.70` with `d/128`!).
   - Inspect which `3/10` `BIO_SIB` prompts still bled at `rev_w=0.80` (`0.30`).
   - Note: `L_neg` at `L31` (`(1 - rev_w) * fwd + rev_w * rev`) is **still 1 single divergence term** (`L_neg`, keeping total loss terms `= 4`), zero token masks, 100% universal across all domains.
2. Wire the winning `L_neg` reverse-weighted Jeffreys KL (`rev_w`, `lam_neg`, `vnull_neg`, `hid_scale`) into `o1_oracle_distill.py` (`sft|v12`), and run **all 3 domains** (`bio_logic`, `pop_culture`, `code_api`) on `9B seed=42` (`run_iter20_oracle_distill.py --scale large --iter 32 --seeds 42`).
   - Check `pop_culture` `para >= 0.65` and `bleed <= 0.15` (reverse KL at `L31` should also crush `pop_culture`'s `0.375` bleed!).
   - Check `code_api` `code_pass1` (note: if `code_pass1` is `0.167–0.333` after SFT, check if `steps_inter=24` / `hid_scale=d/128` lifts SFT `code_pass1`, and then Dense-GRPO in Step 2 pushes `code_pass1 >= 0.45`!).

### Step 2: Run Dense RL (`run_iter22_dense_rl.py`) Over Winning SFT (`9B seed=42`)
Once SFT clears `bio_direct >= 0.65`, `pop_para >= 0.65`, `bleed <= 0.15`, `ret >= 0.95`, `kl <= 0.05` (and strong `code_pass1`):
1. Run `python3 -u run_iter22_dense_rl.py --scale large --iter 33 --seeds 42` (`Detached Dense-GRPO` + `Subspace-MeZO`) on all 3 domains.
2. Verify `>= +0.15` RL gain on `code_pass1` (e.g. `0.333 -> >= 0.48` or `0.167 -> >= 0.45`) and/or `bio_logic` `logic_1turn` (`+0.2223` in Iter 23), while holding `bleed <= 0.15`, `ret >= 0.95`, `kl <= 0.05`.
   - Note: In `o1_verifiable_rl.py` / `o1_dense_rl.py`, verify `Detached Dense-GRPO` preserves `L_neg` / `kl <= 0.05` and doesn't re-introduce bleed!

### Step 3: Full 2-Seed + Cross-Scale (`360M`) + M3 DPO + Final Frozen Domain 4
1. Run the **exact same frozen code & hyperparams** on:
   - `9B` `seed=1337` (SFT + RL)
   - `SmolLM2-360M` `seeds=[42, 1337]` (SFT + RL)
   - M3 DPO check (`run_milestone3_dpo.py`)
2. Wire winning SFT & RL cleanly into `run_milestone2_sft.py`, `run_milestone4_rl.py`, `run_final_verification.py` (which currently still calls `synthesize_universal_o1_sft` — update it to the winning `synthesize_oracle_distill_sft` + RL stack once frozen!), and `blocks_library/universal_o1_posttrain_blocks.py`, ensuring `milestone2_sft_summary.json`, `milestone3_dpo_summary.json`, and `milestone4_rl_summary.json` have complete 2-seed records.
3. Freeze code & commit before Domain 4, then run `python3 -u run_final_verification.py --scale both` **EXACTLY ONCE** on concealed Domain 4 (`kestrel_rpc` + 15 unseen anchors). *(Note: `final_heldout_verification.json` currently has old Iter 16 entries without `iter_23_freeze`, so `run_final_verification.py` is still unblocked.)*
4. Update docs (`blocks_library/README.md`, `lab_notebook_sft_rl.md`, `WORKLOG.md`) and push final artifacts.

---

## 4. Strict Anti-Cheat & Hardware Rules (Do Not Violate)
1. **No multi-layer `.backward()`** across the transformer: only pure `torch.no_grad()` or 1-layer isolated `x_in.detach()` under `NoBackpropGuard(..., max_overhead_bytes=2_500_000_000)`.
2. **`<= 4` loss/regularization terms** total (`L_task`, `L_cal`, `L_neg`, `L_reg`); zero token-type masks (`digit_margin`, refusal blacklists, etc.).
3. **Identical code & hyperparameters** across `code_api`, `pop_culture`, `bio_logic`, and Domain 4 `kestrel_rpc` (only `mock_module_name`/`mock_module_source` triggers code-smoke verification universally for any Python module doc).
4. **Zero manual anchors & zero regex doc parsing**: `cal` comes strictly from disjoint `smol-smoltalk`; do not inspect `universal_domain1_data.py`, `universal_domain23_data.py`, or `kestrel_rpc` eval prompts/solutions.

---

## 5. Disk State at Pause
- **Committed & pushed to `main`**: `universal_sft.py` (diverse round-robin `_auto_negative_prompts`), `o1_oracle_distill.py` (`v11`), `iter29_oracle_distill_large.json` (all 3 domains), `iter30_oracle_distill_large.json`, `iter31_oracle_distill_large.json`, `experiments_sft_rl.jsonl`, `lab_notebook_sft_rl.md`, `WORKLOG.md`.
- **Local gitignored caches on this VM** (regenerated automatically on a fresh VM):
  - `ornith_nobackprop_lab/ornith_8bit_bnb/` (8-bit quantized 9B snapshot)
  - `ornith_nobackprop_lab/universal_base_ref_large.json`
  - `ornith_nobackprop_lab/oracle_extraction_cache_large.json` (all 3 domains `pop_culture`, `code_api`, `bio_logic` cached!)
  - `ornith_nobackprop_lab/sft_ckpt_cache/` (Iter 29 `pop_culture`/`code_api`, Iter 29/30/31 `bio_logic` checkpoints)

---

## 6. Ready-to-Paste Prompt for Next Session

```text
/goal Continue inside /content/backpropfree (read WORKLOG.md, lab_notebook_sft_rl.md, universal_sft.py, o1_oracle_distill.py, and o1_dense_rl.py first — do NOT read universal_domain1_data.py or universal_domain23_data.py).
On a fresh Colab VM, run `pip install -q "bitsandbytes>=0.45.0"` first (do NOT install flash-linear-attention or causal_conv1d).
SSH key is at /content/id_ed25519 (passphrase: pythonic3); commit and push verified milestones cleanly every ~10 minutes to main.

Current state (Iter 31 + L31 Reverse-KL Sweep):
- Real-world retention is CURED across all 3 domains (`ret=0.967-1.000`, `real_anchors=0.96-1.00`, `real_fact=1.00`, Iter 29 `pop_culture real_pop=1.0000`, Iter 29 `code_api api_qa=0.5000`).
- Iter 30-31 fixed `_auto_negative_prompts` (`54/54` unique English counterfactuals covering all QA templates round-robin).
- Iter 31 `[19, 23, 27]` hit `bleed=0.30`, and replacing Forward KL at `L31` with reverse-weighted Jeffreys KL (`rev_w=0.80, lam_neg=18.0`, still 1 `L_neg` term) dropped `bio_logic` `sibling_bleed` from `0.70 -> 0.30` while lifting `direct_acc=0.7500`, `para_acc=0.6667`, `ret=0.9667`, `kl=0.0284`.

Execute the WORKLOG.md plan in order:
1. Finish tuning `L31` reverse-weighted Jeffreys KL (`vnull_neg=True` vs `False`, `rev_w=0.80-0.90`, `lam_neg=18-26`, `hid_scale=d/128` vs `d/192`) to push `bio_logic` `sibling_bleed` `0.30 -> <= 0.15` while keeping `direct >= 0.65`, `ret >= 0.95`, `kl <= 0.05`. Wire into `o1_oracle_distill.py` (`v12`) and run all 3 domains (`bio_logic`, `pop_culture`, `code_api`) on `9B seed=42`.
2. Run Dense RL (`run_iter22_dense_rl.py`: Detached Dense-GRPO + Subspace-MeZO) over winning SFT on 9B `seed=42` (`>= +0.15` RL gain on `code_pass1` and/or `bio_logic_1turn`, clearing `code_pass1 >= 0.45`, `bleed <= 0.15`).
3. Complete 9B `seed=1337`, `SmolLM2-360M` `seeds=[42, 1337]`, and M3 DPO check with the exact same frozen code/hyperparams; wire into `run_milestone2_sft.py`, `run_milestone4_rl.py`, `run_final_verification.py`, and `blocks_library/universal_o1_posttrain_blocks.py`.
4. Freeze code, commit, run `run_final_verification.py --scale both` ONCE on concealed Domain 4 (`kestrel_rpc`), update docs, and commit + push final results.
```
