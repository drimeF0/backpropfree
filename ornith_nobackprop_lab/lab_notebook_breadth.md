# Breadth research notebook

Updated 2026-12-02 11:52 UTC. MeZO and associative memory diagnostics are complete. The precision comparison is running.

Repo baseline at `5c20c2b`. Kaggle has two Tesla T4 GPUs with 15,360 MiB each.
The benchmark integrity check verified oracle execution and the recorded split checks.
Training uses source documents, generated examples, generic calibration, or the designated DPO/RL training split.
The diagnostic uses seed 42 and the code API and fictional-biography logic tracks. The tournament uses both seeds and all three tracks.
Code scores come from the original 2-second sandbox. Greedy evaluation uses a common batch cap of four. KL uses matched token chunks of 64.
The measured precision is FP16 for activations. The small ridge systems are solved on CPU because the installed CUDA build lacks the T4 solve kernel.
Ranking uses the mean matched primary gain. It adds one quarter of the changes in raw DPO wins and real-anchor accuracy, then deducts one quarter of the retention shortfall and bleed and one tenth of KL.

## Paradigm tradeoff matrix

| # | Paradigm | Mechanism | Code Pass@1 | Bio Logic | DPO wins (code / bio) | Real anchors (code / bio) | Maximum KL | Min. retention | Peak MiB |
|---|---|---|---:|---:|---|---|---:|---:|---|
| 1 | Subspace MeZO | Paired forward finite differences over fixed rank-4 attention factors | 0.0 | 0.2222 | 0.3333 / 0.1667 | 0.96 / 0.96 | 0.001309 | 1.0 | 12706.2 / 10613.2 |
| 2 | Micro-LoRA bank | Section-specific rank-2 edits with a calibrated top-1 cosine gate | — | — | — / — | — / — | — | — | — |
| 3 | Spectral NES | Evolution strategies on spectral coefficients with executable reward and KL | — | — | — / — | — / — | — | — | — |
| 4 | Associative memory | Compressed document states injected through gated cross-attention | 0.0 | 0.2222 | 0.3333 / 0.1667 | 0.96 / 0.96 | 0.0 | 1.0 | 10920.1 |
| 5 | Doc-to-LoRA | Generic meta-training and one document-encoder pass per compilation | — | — | — / — | — / — | — | — | — |
| 6 | Context ridge | Low-rank context distillation with a matched FP16 and int8 comparison | — | — | — / — | — / — | — | — | — |

## Diagnostic observations

- Subspace MeZO, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 1027.44 s.
- Subspace MeZO, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 388.37 s.
- Associative memory, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 4.19 s.
  The gate activated on 25/125 routed examples.
- Associative memory, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 2.48 s.
  The gate activated on 51/160 routed examples.

## Measured cells

| Phase | Method | Setup | Seed | Domain | Primary | Sibling bleed | DPO win | Real anchors | KL | Retention | Wall sec |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| control | base | small | 42 | code_api | 0.0 | — | 0.3333 | 0.6 | 0.0 | 1.0 | 121.2 |
| control | base | small | 42 | bio_logic | 0.0 | 0.0 | 0.0 | 0.6 | 0.0 | 1.0 | 57.9 |
| control | base | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.0 | 1.0 | 391.11 |
| diagnostic | associative_memory | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.0 | 1.0 | 274.75 |
| control | base | 8bit | 42 | bio_logic | 0.2222 | 0.0 | 0.1667 | 0.96 | 0.0 | 1.0 | 275.11 |
| diagnostic | associative_memory | 8bit | 42 | bio_logic | 0.2222 | 0.0 | 0.1667 | 0.96 | 0.0 | 1.0 | 299.0 |
| control | base | 8bit | 42 | pop_culture | 0.0 | 0.0 | 0.8333 | 0.96 | 0.0 | 1.0 | 198.2 |
| diagnostic | subspace_mezo | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.001255 | 1.0 | 1300.21 |
| diagnostic | subspace_mezo | 8bit | 42 | bio_logic | 0.2222 | 0.0 | 0.1667 | 0.96 | 0.001309 | 1.0 | 669.21 |

## Run notes

- `{"full_backprop": false, "gpus": "0,1", "iteration": 0, "paradigm": "precision_sanity", "run_wall_sec": 10.15, "status": "failed"}`

## Diagnostic ranking

1. Associative memory, utility +0.0000, primary delta +0.0000.
2. Subspace MeZO, utility -0.0001, primary delta +0.0000.
