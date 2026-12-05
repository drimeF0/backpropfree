# Autonomous ML Research Agent #4 — Backprop-Free SFT & Verifiable RL Lab Notebook

**Mission**: Break the `0.00 Pass@1` wall on `code_api`, achieve `>= 0.65` on `pop_culture` & `bio_logic` with `sibling_bleed <= 0.15`, `kl_div <= 0.05`, `retention >= 0.95`, and prove positive RL gain (`>= +0.15`) over SFT on both `Ornith-1.0-9B` (8-bit, seeds `[42, 1337]`) and `SmolLM2-360M-Instruct` without full-model backprop and under strict anti-cheat invariants.

---

## Iteration 19 — Blindness Removal Diagnostic (`diag_iter18_code_and_bleed.py`, 9B `seed=42`)

### 1. Exact `code_api` Tracebacks (`InContext_Oracle` vs `O(1) ResSkip SFT`)
- **`InContext_Oracle` (`5/6 = 0.8333` Pass@1)**:
  - Passed 5/6: `query_and_fold`, `batch_upsert_and_compact`, `safe_filtered_scan`, `chunked_bulk_load`, `migrate_table`.
  - 1 failure: `ingest_rows` (`AttributeError: module 'veloxdb' has no attribute 'write_batch'` — called module-level instead of `engine.write_batch`).
- **`O(1) ResSkip SFT` (`0/6 = 0.0000` Pass@1, `api_qa_acc=0.25`, `neg_ctrl=0.6667`)**:
  - Extraction only kept `2/22` code exercises (`failed_structure=60` from rigid blind `assert` suite parsing).
  - Exact generated failure modes on the 6 held-out tasks:
    1. `ingest_rows`: `AttributeError: 'VaultEngine' object has no attribute 'write'` + repetitive token degeneracy loop (`engine.Vault(); engine.write(); engine.Vault(); engine.write()...`).
    2. `query_and_fold`: `NameError: name 'db' is not defined` (truncated after 2 broken lines, used `velox.VaultEngine` and `cursor = table = veloxdb.VaultEngine()`).
    3. `batch_upsert_and_compact`: `SyntaxError` (`Extracted code failed ast.parse`, garbled `page_kb=3mount()`).
    4. `safe_filtered_scan`: `NameError: name 'safe_filtered_scan' is not defined` (emitted `import veloxdb` and `<eos>` immediately).
    5. `chunked_bulk_load`: `ModuleNotFoundError: No module named 'veloxdb.VaultEngine'` (emitted 3 import lines and `<eos>`).
    6. `migrate_table`: `NameError: name 'migrate_table' is not defined` (emitted `import veloxdb` and `<eos>`).

### 2. Root Cause of `bio_logic` Regression & Bleed Tradeoff (`neg_kl=5.0` vs `1.25`)
With identical `48` QA + `19` para + `6` reasoning + `8` raw_cont + `24` (50/50) auto-negatives:
- `lambda_neg_kl = 5.0`: `direct=0.3333`, `para=0.4583`, `logic_1turn=0.3333`, `sibling_bleed=0.40`, `real_anchors=1.0`, `ret=1.0`, `kl=0.0184`, `final_ce=0.2222`, `neg_kl=[0.0149, 0.0652, 0.0696, 0.0465]`.
- `lambda_neg_kl = 1.25`: `direct=0.5000`, `para=0.5000`, `logic_1turn=0.1111`, `sibling_bleed=0.60`, `real_anchors=0.92`, `ret=0.9833`, `kl=0.0247`, `final_ce=0.1000`, `neg_kl=[0.0761, 0.1765, 0.2001, 0.1142]`.

### Mechanistic Synthesis (Why Tweaking ResSkip Fails)
1. **ResSkip Layer-Readout Conflict**: Optimizing early layers (`L19, L23, L27`) directly against final `L31 lm_head` CE forces early layers to push output token logits rather than intermediate context features, causing multi-token Python generation to collapse (immediate `<eos>` or repetitive loops) when `L19..L31` don't match Oracle intermediate representations.
2. **Blind `assert` Puzzle Bottleneck**: Requiring the model to guess literal `assert` suites blindly discards ~90% of valid API exercises (`2/22` kept). Using `InContext_Oracle` trajectories filtered by `ast.parse` + mock-module invocation & error-free execution removes this bottleneck.
3. **Greedy Single-Layer Zero-Sum Bleed Tradeoff**: In single-layer ResSkip, `neg_kl=5.0` crushes factual recall (`0.50 -> 0.33`, or `0.08` in Iter 18) while `neg_kl=1.25` lets `sibling_bleed` jump to `0.60`, and greedy layer-by-layer updates cannot coordinate jointly across `[19, 23, 27, 31]`.

**Next Step (Iteration 20)**: Implement and test **Mechanism 1 (On-Policy In-Context Oracle Distillation: Oracle-trajectory extraction + Layer-Matched Hidden Alignment)** + **Mechanism 4 (Null-Space / Decoupled Factual-vs-Negative Calibration)**!

---

## Iteration 20 — On-Policy In-Context Oracle Distillation + Layer-Matched Hidden Alignment (`o1_oracle_distill.py`, 9B `seed=42`)

### Results
- **`code_api`**: `api_qa=0.25`, `code_pass1=0.0`, **`code_pass8=0.1667` (`[0,0,0,0,0,4]`)**, `neg_ctrl=0.6667`, `real_anchors=0.96`, `ret=1.0`, `kl=0.0191`, `ovh=1963.9 MB`, `t=1835.9s`.
  - Oracle smoke REPL extraction kept **`12/20`** executable trajectories (`8` first pass + `4` repaired).
  - First non-zero `code_pass8` on 9B (`4/8` on task 6), **zero syntax errors** (vs 3 immediate `<eos>` stops and 2 syntax corruptions in Iter 19).
  - Remaining misses: API contract details (`Engine.mount()` before `scan()`, `.materialize()` on `CursorFrame`, `write_batch(records, table)` arg order).
- **`bio_logic`**: `direct=0.50`, `para=0.5417`, `logic_1turn=0.2222`, `bleed=0.60`, `real_anchors=0.96`, `ret=0.9833`, `kl=0.0304`, `ovh=1636.4 MB`, `t=902.8s`.
- **`pop_culture`**: `para=0.30`, `multihop=0.1667`, `real_pop=0.70`, `bleed=0.25`, `real_anchors=0.92`, `ret=0.9333`, `kl=0.0291`, `ovh=1644.8 MB`, `t=921.4s`.

### Root-Cause Inspection of Iter 20
1. **Truncated Code-Fence Prompts**: All 12 extracted `code_api` `user` strings started with ```` ```python ```` (partial code completion instead of natural-language task specs matching `SYS_CODE` eval).
2. **Reasoning Premise Leakage**: `bio_logic` reasoning questions included `"Given that Dr. Valenwood was born in 1984..."` inside the question itself.
3. **Random Gaussian `lora_A` & Unprotected Sibling Null Space**: `acts_by_sp` only captured `smol-smoltalk` (`cal`), not `H_neg` (`2.0x`), and used random Gaussian `lora_A` instead of Contrastive Student SVD Null-Space Initialization (`_init_svd_null_lora`).

**Next Step (Iteration 21)**: Fix code task prompt format (plain-text specs + 24 diverse focuses), forbid premise leakage in reasoning questions, and add **Contrastive Student SVD Null-Space Init with `H_neg (2.0x)` in `V_null`**.

---

## Iteration 21 — Clean NL Specs + Contrastive Sibling SVD Init (`o1_oracle_distill.py`, 9B `seed=42`)

### Results
- **`code_api`**: `api_qa=0.125`, **`code_pass1=0.1667`** (first non-zero greedy Pass@1 on 9B!), `code_pass8=0.1667` (`[0,0,0,6,0,0]`), **`neg_ctrl=0.8333`**, `real_anchors=0.96`, `ret=1.0`, `kl=0.0165`, `ovh=1999.9 MB`, `t=2015.6s`.
  - Oracle smoke REPL verified **`20/24`** executable code trajectories (`15` first-pass + `5` repaired).
- **`bio_logic`**: `direct=0.4167`, `para=0.5417`, `logic_1turn=0.2222`, `bleed=0.70`, `real_anchors=0.92`, `ret=0.9667`, `kl=0.0321`, `ovh=1636.8 MB`, `t=918.7s`.
- **`pop_culture`**: `para=0.40`, `multihop=0.1667`, `refusal=0.0`, `real_pop=0.40`, `bleed=0.375`, `real_anchors=0.88`, `ret=0.9167`, `kl=0.0388`, `ovh=1641.8 MB`, `t=901.5s`.

---

## Iteration 22 (Partial: `code_api`) — Dense Programmatic Shaping + Curriculum GRPO vs Joint Subspace-MeZO (`run_iter22_dense_rl.py`, 9B `seed=42`)

### Results (`code_api`, `seed=42`)
- **Pre-RL SFT Baseline** (`layers=[19, 23, 27, 31]`): `api_qa=0.125`, `code_pass1=0.3333` (`['runtime','runtime','runtime','ok','runtime','ok']`), `code_pass8=0.1667` (`[0,0,0,7,0,0]`), `neg_ctrl=0.8333`, `real_anchors=1.0`, `ret=1.0`, `kl=0.0161`.
- **Dense-Curriculum Rollout Sampling** (`no_grad`, `ovh=852.63 MB`):
  - **`11/48` exact successes** (`exact_per_task=[1, 0, 8, 1, 1, 0]`), `mean_rollout_reward=0.7146`, `non_trivial_groups=4/6`, `hinted_tasks=3`, `kept_trajectories=32`. Completely broke the sparse-reward `0/48` rollout bottleneck!
- **Rule (a) Detached Dense-GRPO** (`rl_layers=[15, 19, 23, 27]`, `ovh=837.79 MB`, `t=89.72s`):
  - `code_pass1=0.3333` (flat vs SFT), **`code_pass8=0.3333`** (`[0, 1, 0, 8, 0, 0]`, gained task 2 `[0->1]` and task 4 `[7->8]`), `neg_ctrl=0.8333`, `real_anchors=1.0`, `ret=1.0`, `kl=0.0184`.
- **Rule (b) Pure `no_grad()` Subspace-MeZO GRPO** (`rl_layers=[15, 19, 23, 27]`, `2,048` params, `ovh=858.30 MB`, `t=561.84s`):
  - `code_pass1=0.3333`, `code_pass8=0.1667` (`[0,0,0,7,0,0]`), `ret=1.0`, `kl=0.0161` (**0/14 ES steps accepted** — identical to SFT baseline).

### Root-Cause Inspection of Iter 22 (`code_api`)
1. **Why Subspace-MeZO accepted `0/14` steps (`es_logs`)**:
   - At step 0, `J = -0.00031` (`pg=0.0`, `cal_kl=0.00008`). On all 14 steps, `es_lr = 0.22` in a 2-direction random projection jumped into `cal_kl = 0.0020–0.0034`, producing `-lambda_cal_kl * cal_kl ≈ -0.012` (`lambda_cal_kl = 4.0`) vs `pg ≈ -0.0007 .. +0.00049`, so `cand_J` (`-0.0079 .. -0.0138`) was **always** `< j0` (`-0.00031`).
   - Fix: add backtracking line search (`es_lr` `[0.04, 0.015, 0.005]`), lower `lambda_cal_kl` (`0.5–1.0`), and include `L31` (or target `[23, 27, 31]`) to avoid `17`-layer forward passes (`561.8s`).
2. **Why Detached Dense-GRPO only moved `Pass@8` (`0.1667 -> 0.3333`) and not `Pass@1`**:
   - `rl_layers = [15, 19, 23, 27]` stops before `L31`, `steps_per_layer = 6` at `lr_b = 1.6e-3` gave tiny `grpo_loss ≈ -0.005`, and 4/6 SFT tasks still failed with `runtime` errors because `L19/L23/L27` SFT hidden alignment was under-scaled.
3. **Iter 22 completion (`bio_logic` & `pop_culture`, `rl_layers=[23, 27, 31]`)**:
   - **`bio_logic` (`seed=42`)**: Pre-RL SFT `direct=0.3333`, `para=0.4583`, `logic_1turn=0.2222`, `bleed=0.70`, `ret=0.9667`, `kl=0.031495`; Rollouts `10/48` exact (`mean_reward=0.5802`, `non_trivial=6/6`, `hinted=1`). **Detached Dense-GRPO** (`ovh=1042.02 MB`, `106.61s`) raised `logic_1turn` `0.2222 -> 0.3333` (`+0.1111`), `refusal` `0.0833 -> 0.0556`, `kl=0.033008`; **Subspace-MeZO** (`ovh=936.87 MB`, `566.23s`) accepted `6/14` steps (`logic_1turn=0.2222`, `kl=0.031367`).
   - **`pop_culture` (`seed=42`)**: Pre-RL SFT `para=0.60`, `multihop=0.0`, `real_pop=0.50`, `bleed=0.375`, `ret=0.90`, `kl=0.038777`; Rollouts `8/48` exact (`mean_reward=0.5135`, `non_trivial=6/6`, `hinted=0`). **Detached Dense-GRPO** (`ovh=1025.69 MB`, `105.61s`) lifted `multihop` `0.0 -> 0.1667` (`+0.1667`, `kl=0.039865`); **Subspace-MeZO** (`ovh=920.74 MB`, `603.82s`) accepted `3/14` steps (`para=0.50`, `multihop=0.0`, `kl=0.038877`).

---

## Iteration 23 (`bio_logic` s42) — RMS Hidden Scaling, SVD Truncation Fix, & Token-0 Neg Weighting

- **Changes (`c6c724e`)**: Fixed `H_neg` SVD row truncation (`x_cal_cat` capped at `768 - x_neg_cat`), added `3.0x` token-0 negative weighting, RMS-scaled hidden alignment (`hid_scale = d_model / 64.0`), and tuned Subspace-MeZO (`es_lr=0.08`, `lambda_cal_kl=0.75`, `n_es_steps=10`, `rl_layers=[23, 27, 31]`).
- **Results (`bio_logic`, `seed=42`)**:
  - **SFT**: `direct=0.7500`, `para=0.8333`, `logic_1turn=0.3333`, `refusal=0.0`, `bleed=0.9000`, `real_anchors=0.72`, `ret=0.8333`, `kl=0.045952`.
  - **Rollouts**: `17/48` exact (`mean_reward=0.6479`, `non_trivial=6/6`, `hinted=1`, `ovh=740.7 MB`).
  - **Detached Dense-GRPO** (`ovh=1038.39 MB`, `104.11s`): **`logic_1turn=0.5556` (`+0.2223` over SFT!)**, `direct=0.6667`, `para=0.8333`, `real_anchors=0.80` (`real_code=1.0`), `ret=0.8333`, `kl=0.047392`.
  - **Subspace-MeZO** (`ovh=924.35 MB`, `387.58s`): **`logic_1turn=0.4444` (`+0.1111` over SFT!)**, `direct=0.7500`, `para=0.8333`, `5/10` ES steps accepted, `kl=0.045998`.

---

## Iterations 24–25 (`bio_logic` & `pop_culture` SFT s42) — Cal/Neg Balance Exploration

- **Iter 24 (`hid_scale=d/128`, `lambda_cal_hid=8`, `lambda_neg_hid=14`, `lambda_cal_kl=6`, `lambda_neg_kl=5`)**:
  - `bio_logic` (`461.77s`, `ovh=866.68 MB`): `direct=0.5833`, `para=0.6250`, `logic_1turn=0.5556`, `bleed=0.9000`, `real_anchors=0.80`, `ret=0.9000`, `kl=0.033634`.
  - `pop_culture` (`473.07s`, `ovh=795.80 MB`): **`para=0.7000`, `multihop=0.5000`**, `real_pop=0.40`, `bleed=0.2500`, `real_anchors=0.84`, **`ret=0.9833`**, `kl=0.043173`.
- **Iter 25 (Symmetric Jeffreys KL on `L_neg`, `hid_scale=d/96`)**:
  - `bio_logic` (`503.70s`, `ovh=931.01 MB`): `direct=0.6667`, `para=0.7500`, `logic_1turn=0.3333`, `bleed=0.9000`, `real_anchors=0.80`, `ret=0.8333`, `kl=0.041412`.
  - `pop_culture` (`506.57s`, `ovh=917.93 MB`): `para=0.6000`, `multihop=0.6667`, `real_pop=0.40`, `bleed=0.3750`, `real_anchors=0.76`, `ret=0.9167`, `kl=0.048719`.
- **Iter 26 (`f565bac` -> `841ba9e`, `bio_logic` s42)**:
  - Category-matched `round_no=0` auto-negatives, `70/30` auto-vs-generic negative pool weighting, forward KL on `L_neg`, `hid_scale=d/256` with `lambda_cal_hid=14`, `lambda_neg_hid=22`, `lambda_cal_kl=7`, `lambda_neg_kl=9`, `3.5x` SVD `H_neg`.
  - `bio_logic` (`959.26s` incl. cold extraction, `ovh=1549.08 MB`): `direct=0.4167`, `para=0.6250`, `logic_1turn=0.4444`, `bleed=0.8000`, `real_anchors=0.84` (`real_fact=0.80`), `ret=0.8667`, `kl=0.031467`.
  - **Diagnostic (`diag_iter26.py`)**: Identified two exact causes of bleed & retention drops: (1) `_auto_negative_prompts` kept original document entities (`Oakhaven`, `Vespera`, `Nordhavn`, `2015`, `12`) inside rewritten questions and retained refusal answers (`"does not have a sister"` -> model refused `direct_eval[9]`); (2) `smol-smoltalk` contains zero short `SYS_QA` world-knowledge questions, leaving capitals/counts/authors unprotected under `SYS_QA`.
- **Iter 27 (`4d92600` -> `330c447`, `bio_logic` s42)**:
  - Fixed `_auto_negative_prompts` (`universal_sft.py`: full-question rewrite, zero leaked item tokens, refusal filtering), added model-self-generated generic factual QA negatives (`_self_generated_generic_qa_negatives` in `o1_oracle_distill.py`, zero manual anchors), `4.0x` token-0 weighting on `g_ids[:10]`, `hid_scale=d/96`.
  - `bio_logic` (`570.6s`, `ovh=866.6 MB`): **`direct=0.8333` (`+0.4166`!)**, **`para=0.7500`**, `logic_1turn=0.4444`, `refusal=0.0`, **`real_anchors=0.9600` (`real_fact=1.0000`!)**, **`ret=0.9833`**, `kl=0.042405`, `bleed=0.8000`.
  - **Cached-checkpoint bleed diagnostic**: Real-world retention is now completely cured (`15/15 real_fact`, `59/60 general_qa`), while unseen fictional doctors still bled due to sparse fictional-entity coverage in `_auto_negative_prompts` and `smol-smoltalk` dominating `V_null`.
- **Iter 28 (`de38753` -> `430be85`, `bio_logic` s42)**:
  - 3-round concrete-entity `_auto_negative_prompts` (`n_auto_negatives=21` after strict placeholder/refusal filtering), `4.0x` `H_neg` SVD with `max_cal_rows = max(256, 512 - n_neg)`, `lambda_neg_hid=24 / lambda_neg_kl=11`.
  - `bio_logic` (`661.9s`, `ovh=819.2 MB`): `direct=0.6667`, `para=0.7083`, `logic_1turn=0.3333`, `real_anchors=0.9600` (`real_fact=1.0000`), `ret=0.9667`, `kl=0.040217`, `bleed=0.8000`.
  - **Layer-by-layer bleed ablation**: `[19]` `direct=0.0, bleed=0.0` -> `[19, 23]` `direct=0.25, bleed=0.30` -> `[19, 23, 27]` `direct=0.50, bleed=0.70` -> `[31]` alone `0.0/0.0` -> `[19, 23, 27, 31]` `0.6667/0.80`. Proved bleed originates inside intermediate layers `L23/L27` where `L_neg_hid` (`0.22-0.34`) was `15-23x` smaller than `L_task` (`5.2-6.2`) and dropped refusal counterfactuals left templates unprotected.
- **Iter 29 (`f080243`, `bio_logic` s42)**:
  - Preserves boundary-only (`""`) on clean refusal counterfactuals (`n_auto_negatives=40`, `72` total negatives), adds `cos_d` to `L_cal_hid` / `L_neg_hid`, `lambda_cal_hid=12.0, lambda_neg_hid=45.0, lambda_neg_kl=12.0`.
  - `bio_logic` (`695.6s`, `ovh=893.25 MB`): `direct=0.5833`, `para=0.6667`, `logic_1turn=0.4444`, `refusal=0.0278`, **`sibling_bleed=0.7000`** (`0.90 -> 0.80 -> 0.70`), **`real_anchors=0.9600` (`real_fact=1.0000`)**, **`ret=0.9667`**, `kl=0.044517`.
  - **`pop_culture` (`e494bc3`, `1210.3s`, `ovh=1553.2 MB`)**: `para=0.6000`, `multihop=0.5000`, `refusal=0.0`, **`real_pop=1.0000` (`0.40 -> 1.00`!)**, `sibling_bleed=0.3750`, **`real_anchors=0.9600` (`real_fact=1.0000`)**, **`ret=0.9833`**, `kl=0.046192`. Diagnostic on cached v9 shows all 8 `sibling_bleed` prompts drifted from base answers (`'No such game exists.' -> 'Nadia Lindqvist'`, `'2012' -> '2019'`, etc.).
  - **`code_api` (`911840f`, `2427.3s`, `ovh=1907.3 MB`)**: **`api_qa=0.5000`** (`0.125 -> 0.500`), `code_pass1=0.1667`, `code_pass8=0.1667` (`[0,0,0,7,0,0]`), `neg_ctrl=0.8333`, **`real_anchors=1.0000`**, **`ret=1.0000`**, `kl=0.021799`. Diagnostic on cached v9 shows clean Python syntax on all 6 tasks; the 5 failures are 1-line API contract details (`prepare/close` vs `mount/unmount`, missing `.mount()` before `.scan()`, `write` vs `write_batch`, `VaultEngine.mount(...)`, and `write_batch(dst_table, [row])` arg order).
  - **Next (Iter 30)**: Inspect `bio_logic` `auto` negatives & bleed outputs, eliminate intermediate-layer (`L23/L27`) sibling bleed (`0.70` bio / `0.375` pop -> `<= 0.15`) while maintaining `direct >= 0.65`, `pop_para >= 0.65`, `code_pass1 >= 0.45`, `ret >= 0.95`, `kl <= 0.05`, then run Dense-GRPO / Subspace-MeZO RL.
- **Iter 30 (`831cda8` -> `7a515c2`, `bio_logic` s42)**:
  - Diverse non-repeating `_auto_negative_prompts` (`max_n=48`, 20 rotating cultural/style cues, stochastic rewrites, entity anti-repetition filter -> `48/48` unique entities, `44` concrete answers, `4` boundary-`""`), `raw_cont` downweighted (`0.15x` intermediate hidden, `0.50x` readout CE), `n_null_rank=144`, `hid_scale=d/128`, `L31` `precond_V` built from `cal` only (`lambda_neg_kl=24.0`, `steps_last=26`).
  - `bio_logic` (`797.3s`, `ovh=942.1 MB`): **`direct=0.7500`** (`+0.1667`), **`para=0.7500`** (`+0.0833`), `logic_1turn=0.2222`, `refusal=0.0`, **`sibling_bleed=0.6000`** (`0.70 -> 0.60`), **`real_anchors=0.9600` (`real_fact=1.0000`)**, **`ret=0.9833`**, **`kl=0.029225`**.
  - **Layer ablation (`diag_iter30.py`)**: `[19]` `0.083/0.042/bleed=0.0` -> `[19, 23]` `0.250/0.250/bleed=0.10` -> `[19, 23, 27]` `0.333/0.625/bleed=0.50` -> `[31]` alone `0.0/0.0/0.0` -> `[19, 23, 27, 31]` `0.750/0.750/bleed=0.60`. Proves `L27` (`H_oracle` hidden alignment) is the exact layer driving `bleed` from `0.10 -> 0.50`, and `AUTO[10..47]` skewed toward long/detail `qa_items` rather than `mentor/allergy/sister/invent/birth_year` templates.
- **Iter 31 (`33458df` -> `839befe`, `bio_logic` s42)**:
  - Round-robin uncovered-first ordering in `_auto_negative_prompts` (`max_n=54`, English-only filter -> `54/54` unique English counterfactuals), `hid_scale=d/192`, `lambda_neg_hid=60.0`, `lambda_neg_kl=28.0`.
  - `bio_logic` (`791.1s`, `ovh=912.0 MB`): `direct=0.6667`, `para=0.6250`, `logic_1turn=0.2222`, `bleed=0.7000`, `real_anchors=0.9600` (`real_fact=1.0000`), `ret=0.9667`, `kl=0.025622`.
  - **Root-Cause Breakthrough (`diag_iter31.py`)**:
    - Layer subsets: `[19, 23]` `0.167/bleed=0.10` -> `[19, 23, 27]` `0.500/bleed=0.30` (down from `0.70`!) -> `[19, 23, 27, 31]` `0.667/bleed=0.70` (removing `H_neg` from `L31` `precond_V` caused `L31` to jump bleed `+0.40`).
    - Hidden-state L2 shift diagnostic (`||H_edit - H_base|| / ||H_base||`) proved `BIO_SIB` shifts **`78–82%` as much as `DIRECT`** at every layer (`L19: 0.406 vs 0.521`, `L23: 0.566 vs 0.728`, `L27: 0.566 vs 0.724`, `L31: 0.608 vs 0.742`) even while `L_neg` on `AUTO` is `0.004–0.007`. Why: `_auto_negative_prompts` paraphrased questions instead of keeping minimal-pair templates, so `V_null` and `L_neg` did not isolate the subject-identity direction from the shared question-template subspace.
  - **Subspace & Reverse-KL Diagnostics (`test_minimal_pair_subspace.py`, `test_subspace_gate.py`, `test_l31_bleed_cure.py`)**:
    - Confirmed in `d=12288` (`down_proj`), even exact `QR_neg(N=25)+Cal` leaves `||A * x_sib|| / ||A * x_dir|| ≈ 0.85–1.19` at step 0, proving linear subspace projection alone on ~25–50 prompts cannot isolate unseen sibling entities; nonlinear layer gating + logit-space penalty against injected mass (`KL(P_edit || P_base)`) is required.
    - First `L31` sweep on top of cached Iter 31 `[19, 23, 27]` (`vnull_neg=False`, `rev_w=0.65`, `lam_neg=14.0`): **`sibling_bleed` dropped `0.70 -> 0.40`** (`direct=0.7500`, `para=0.6667`, `real_anchors=0.9600`, `real_fact=1.0000`, `ret=0.9833`, `kl=0.026856`).
    - Second `L31` sweep (`vnull_neg=False`, `rev_w=0.80`, `lam_neg=18.0`): **`sibling_bleed` dropped further `0.40 -> 0.30`** (`direct=0.7500`, `para=0.6667`, `real_anchors=0.9600`, `real_fact=1.0000`, `ret=0.9667`, `kl=0.028413`). Paused cleanly before `vnull_neg=True` sweeps.
- **Iter 32 (`059bfd8` -> `810c7b3`, `bio_logic` s42)**:
  - Fixed `_auto_negative_prompts` (`universal_sft.py`) to generate **minimal-pair template-preserving counterfactuals** (length & word-overlap guards, hyphenated forbidden-token fix, `round 0` real-world cap `8` + `46` unseen ordinary counterfactuals).
  - Updated `o1_oracle_distill.py` (`v12`): `lambda_neg_hid=140.0`, `neg_svd_weight=10.0`, `vnull_neg_last=True`, `8.0x` token-0 negative weight, `0.70` auto pool weight, `neg_rev_w=0.85`, `lambda_neg_kl=45.0`, `lambda_cal_kl=10.0`, `lambda_reg=0.01`, `steps_last=22`, `lr_b_ce_base=2.2e-3`.
  - `bio_logic` (`808.4s`, `ovh=918.33 MB`): `direct=0.6667`, **`para=0.7500`**, **`logic_1turn=0.4444`**, `refusal=0.0`, **`sibling_bleed=0.5000`** (`0.70 -> 0.50`), **`real_anchors=1.0000`** (`real_fact=1.00`, `real_code=1.00`), **`ret=0.9667`**, `kl=0.035322`.
  - **Layer-by-layer ablation on Iter 32 checkpoint**:
    - `[19]`: `direct=0.0833, para=0.0833, logic=0.2222, bleed=0.0000`
    - `[19, 23]`: `direct=0.1667, para=0.1667, logic=0.2222, bleed=0.1000`
    - **`[19, 23, 27]`**: `direct=0.2500, para=0.3333, logic=0.1111, bleed=0.1000` (**intermediate-layer bleed completely cured: `0.40 -> 0.10`!**)
    - `[19, 23, 27, 31]`: `direct=0.6667, para=0.7500, logic=0.4444, bleed=0.5000` (proves all remaining `0.40` bleed enters at `L31` readout CE).
  - Sweeping stronger `L31` reverse-KL + `V_null` (`lam_neg=90..160`, `rev_w=0.90..0.94`, `neg_svd_w=12..14`, `lr_b_ce=1.5e-3..1.8e-3`) on top of cached Iter 32 `[19, 23, 27]` (`bleed=0.10`):
    - `lam_neg=90, rev_w=0.90, steps=18, lr=1.8e-3`: `direct=0.6667, para=0.7083, bleed=0.40, ret=0.9667`.
    - `lam_neg=130, rev_w=0.92, steps=20, lr=1.6e-3`: `direct=0.6667, para=0.7917, bleed=0.50, ret=0.9667`.
    - `lam_neg=160, rev_w=0.94, steps=22, lr=1.5e-3`: `direct=0.6667, para=0.7917, logic=0.3333, bleed=0.50, real_anchors=1.00, ret=1.00`.
    - `freezeA_all` (`L31 lora_A` locked in `V_null`): `direct=0.5833, para=0.625, bleed=0.50`; `attn_only` (`MLP` off at `L31`): `direct=0.5000, para=0.7083, bleed=0.40`. Proves pure logit-space `L_neg` on 54 `AUTO` prompts allows `L31` readout CE to overfit `L_neg` (`~0.008`) while bleeding in hidden/logit space unless `L31` is also anchored to `H_oracle[31]` + `H_neg_base[31]` hidden preservation and denser minimal-pair coverage.
  - **`L31` Hidden+CE+RevKL (`test_l31_hid_plus_ce.py` on cached Iter 32 `[19, 23, 27]`)**:
    - `ce1_hid0.15_neg140`: `direct=0.5000, para=0.6250, logic=0.3333, bleed=0.3000` (`0.50 -> 0.30`!), `real_anchors=1.00, ret=0.9833`.
    - `ce0.35_hid0.25_neg180`: `direct=0.5833, para=0.6250, logic=0.2222, bleed=0.3000`, `real_anchors=0.96, ret=1.0000`.
    - `ce0.15_hid0.30_neg180`: `direct=0.3333, para=0.5833, logic=0.2222, bleed=0.3000`, `real_anchors=1.00, ret=0.9833`.
- **Iter 33 (`2fdcb75`, `bio_logic` s42)**:
  - Title-preserving 76-neg minimal-pair `_auto_negative_prompts`, `hid_scale=d/128`, `n_null_rank=160`, `lambda_neg_hid=180`, `L31` `0.65*CE + 0.15*H_ora` + `100*RevKL(0.90) + 220*H_neg`.
  - `bio_logic` (`850.3s`, `ovh=962.66 MB`): `direct=0.5000`, `para=0.5000`, `logic_1turn=0.2222`, `refusal=0.0278`, **`sibling_bleed=0.3000`**, **`real_anchors=0.9600` (`real_fact=1.00`)**, **`ret=0.9833`**, **`kl=0.020474`**. `L31` `raw_ce=0.2392` under-converged under `last_neg_hid_w=220`.




### Iter 33b — L31 `ce_w=1.0` & Domain-Neutral Cleanup (`universal_sft.py`, cached Iter 33 `[19,23,27]`)
- Removed literal `'Dr.'`/`'Prof.'` hint from `_auto_negative_prompts` in `universal_sft.py`, replacing it with domain-neutral `"honorifics/titles"`.
- Tested on cached Iter 33 `[19, 23, 27]` (`l31_entry_cache_iter33.pt`, `bio_logic s42`):
  - `all_ce1_nkl150_nhid100` (`ce_w=1.0, ora_w=0.10, lam_nkl=150, lam_nhid=100, rev_w=0.92, steps=28`): `direct=0.5000, para=0.4167, logic_1turn=0.2222, refusal=0.0278, bleed=0.1000, real_anchors=1.00, ret=1.0000, kl=0.024877`, `ce=0.220` (`t=360.8s`).
  - `nodown_ce1_nkl150_nhid100`: `direct=0.3333, para=0.4583, bleed=0.0000, real_anchors=0.96, ret=1.0000, kl=0.024188`, `ce=0.208` (`t=345.3s`).
- Observation: `bleed <= 0.10` and `kl ~ 0.024-0.025`, `ret = 1.00`, but `ce` still stalled at `~0.21-0.22` due to strong `100*lnhid + 150*RevKL` opposing minimal-pair tokens at `steps=28`. Testing `ce_w=1.8, lam_nkl=120, lam_nhid=50, rev_w=0.90, steps=36` before expanding across all 3 domains.
- Follow-up (`test_iter33_l31_b.log`):
  - `all_ce18_nkl120_nhid50_s36` (`ce_w=1.8, ora_w=0.10, lam_nkl=120, lam_nhid=50, rev_w=0.90, steps=36`): `direct=0.5000, para=0.5833, logic_1turn=0.2222, refusal=0.0556, bleed=0.1000, real_anchors=1.00, ret=1.0000, kl=0.030368, ce=0.034` (`t=415.0s`).
  - Diagnosis: even at `ce=0.034` on `L31`, `direct` remained `0.50` on the cached Iter 33 `[19, 23, 27]` checkpoint (`n_null_rank=160, hid_scale=d/128, lambda_neg_hid=180`), where intermediate `raw_task` was `0.3439` (vs `0.3013` in Iter 32 which scored `direct=0.6667, para=0.75, logic_1turn=0.4444`).

### Iter 34 — End-to-End `v14` Across All 3 Domains (`bio_logic`, `pop_culture`, `code_api`, `9B s42`)
- Wired balanced `v14` defaults into `o1_oracle_distill.py`: `n_null_rank=128`, `hid_scale_div=192.0`, `lambda_neg_hid=150.0` (`[19,23,27]` capacity matching Iter 32 + 76 clean minimal pairs), and `L31` `last_ce_w=1.5`, `last_hid_w=0.10`, `lambda_neg_kl=135.0`, `last_neg_hid_w=60.0`, `neg_rev_w=0.90`, `lr_b_ce_base=2.4e-3`, `steps_last=32`.
- Launching `run_iter20_oracle_distill.py --scale large --iter 34 --seeds 42` across all 3 domains (no further single-domain tuning).
