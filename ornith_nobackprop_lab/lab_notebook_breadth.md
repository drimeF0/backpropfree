# Breadth research notebook

Updated 2026-12-02 12:45 UTC. Diagnostic ranking recorded. Tournament opens at hour 9.5.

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
| 2 | Micro-LoRA bank | Section-specific rank-2 edits with a calibrated top-1 cosine gate | 0.0 | 0.1111 | 0.3333 / 0.1667 | 0.96 / 0.96 | 0.0 | 1.0 | 10916.1 |
| 3 | Spectral NES | Evolution strategies on spectral coefficients with executable reward and KL | 0.0 | 0.2222 | 0.3333 / 0.1667 | 0.96 / 0.96 | 0.0 | 1.0 | 10931.3 / 10810.5 |
| 4 | Associative memory | Compressed document states injected through gated cross-attention | 0.0 | 0.2222 | 0.3333 / 0.1667 | 0.96 / 0.96 | 0.0 | 1.0 | 10920.1 |
| 5 | Doc-to-LoRA | Generic meta-training and one document-encoder pass per compilation | 0.0 | 0.2222 | 0.1667 / 0.1667 | 0.96 / 0.96 | 0.100381 | 0.9833 | 11052.8 |
| 6 | Context ridge | Low-rank context distillation with a matched FP16 and int8 comparison | 0.0 | 0.1111 | 0.3333 / 0.0 | 1.0 / 0.96 | 0.074059 | 1.0 | 9711.9 / 8575.7 |

## Diagnostic observations

- Subspace MeZO, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 1027.44 s.
- Subspace MeZO, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 388.37 s.
- Micro-LoRA bank, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 14.49 s.
  The gate activated on 26/125 routed examples.
- Micro-LoRA bank, 8bit bio_logic. Primary 0.1111, change -0.1111. Synthesis 12.54 s.
  The gate activated on 44/160 routed examples.
- Spectral NES, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 298.30 s.
  Training reward moved from 0.333 to 0.333.
- Spectral NES, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 255.02 s.
  Training reward moved from 0.333 to 0.333.
- Associative memory, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 4.19 s.
  The gate activated on 25/125 routed examples.
- Associative memory, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 2.48 s.
  The gate activated on 51/160 routed examples.
- Doc-to-LoRA, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 1.75 s.
  One document compilation took 1.743 s.
- Doc-to-LoRA, 8bit bio_logic. Primary 0.2222, change +0.0000. Synthesis 1.72 s.
  One document compilation took 1.719 s.
- Context ridge, 8bit code_api. Primary 0.0000, change +0.0000. Synthesis 27.02 s.
- Context ridge, 8bit bio_logic. Primary 0.1111, change -0.1111. Synthesis 26.35 s.
- Context ridge, fp16 code_api. Primary 0.0000, change +0.0000. Synthesis 22.13 s.
- Context ridge, fp16 bio_logic. Primary 0.1111, change +0.0000. Synthesis 21.86 s.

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
| transfer | associative_memory | small | 42 | code_api | 0.0 | — | 0.3333 | 0.6 | 0.0 | 1.0 | 101.33 |
| transfer | associative_memory | small | 42 | bio_logic | 0.0 | 0.0 | 0.0 | 0.6 | 0.0 | 1.0 | 74.37 |
| diagnostic | routed_micro_lora | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.0 | 1.0 | 323.69 |
| diagnostic | doc_to_lora | 8bit | 42 | code_api | 0.0 | — | 0.1667 | 0.96 | 0.077293 | 0.9833 | 353.44 |
| diagnostic | routed_micro_lora | 8bit | 42 | bio_logic | 0.1111 | 0.0 | 0.1667 | 0.96 | 0.0 | 1.0 | 306.0 |
| diagnostic | doc_to_lora | 8bit | 42 | bio_logic | 0.2222 | 0.0 | 0.1667 | 0.96 | 0.100381 | 0.9833 | 299.44 |
| diagnostic | spectral_nes | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.0 | 1.0 | 549.4 |
| diagnostic | spectral_nes | 8bit | 42 | bio_logic | 0.2222 | 0.0 | 0.1667 | 0.96 | 0.0 | 1.0 | 530.1 |
| control | base | fp16 | 42 | code_api | 0.0 | — | 0.3333 | 0.96 | 0.0 | 1.0 | 98.15 |
| control | base | fp16 | 42 | bio_logic | 0.1111 | 0.0 | 0.0 | 0.96 | 0.0 | 1.0 | 69.16 |
| diagnostic | context_ridge | 8bit | 42 | code_api | 0.0 | — | 0.3333 | 1.0 | 0.061875 | 0.9667 | 332.69 |
| diagnostic | context_ridge | 8bit | 42 | bio_logic | 0.1111 | 0.0 | 0.1667 | 1.0 | 0.076693 | 1.0 | 348.25 |
| diagnostic | context_ridge | fp16 | 42 | code_api | 0.0 | — | 0.3333 | 1.0 | 0.064934 | 1.0 | 147.51 |
| diagnostic | context_ridge | fp16 | 42 | bio_logic | 0.1111 | 0.1 | 0.0 | 0.96 | 0.074059 | 1.0 | 152.71 |

## Run notes

- `{"full_backprop": false, "gpus": "0,1", "iteration": 0, "paradigm": "precision_sanity", "run_wall_sec": 10.15, "status": "failed"}`
- `{"8bit_nll": 4.171592712402344, "8bit_peak_mib": [10996.2, 0.0], "fp16_nll": 4.216797351837158, "fp16_peak_mib": [9433.3, 8640.1], "full_backprop": false, "greedy_agreement": 0.84375, "iteration": 0, "kl_fp16_to_int8": 0.02112928405404091, "paradigm": "precision_sanity", "positions": 32, "status": "measured", "wall_sec": 58.711756214999696}`

## Diagnostic ranking

1. Spectral NES, utility +0.0000, primary delta +0.0000.
2. Associative memory, utility +0.0000, primary delta +0.0000.
3. Subspace MeZO, utility -0.0001, primary delta +0.0000.
4. Context ridge, utility -0.0144, primary delta +0.0000.
5. Doc-to-LoRA, utility -0.0339, primary delta +0.0000.
6. Micro-LoRA bank, utility -0.0556, primary delta -0.0556.
