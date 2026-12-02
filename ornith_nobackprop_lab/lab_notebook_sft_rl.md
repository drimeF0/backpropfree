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
