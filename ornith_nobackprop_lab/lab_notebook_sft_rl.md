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
3. **Remaining in Iter 22**: `bio_logic` and `pop_culture` on `9B seed=42` have not been run yet in `run_iter22_dense_rl.py`.



