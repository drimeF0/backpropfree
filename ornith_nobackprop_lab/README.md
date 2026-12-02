# `ornith_nobackprop_lab/` — Основная исследовательская лаборатория (`360M` ↔ 8-bit `9B`)

В этой директории собраны три последовательных трека экспериментов, использующих общую инфраструктуру (`guards.py`, `model_loader.py`, `unified_model_utils.py`) и экспортирующих проверенные модули в [`blocks_library/`](blocks_library/README.md).

> **Примечание по путям:** все скрипты запускаются из `ornith_nobackprop_lab/` и используют относительные пути (`Path(__file__).resolve().parent`), поэтому работают из любой директории после `git clone`.

---

## Навигация по файлам

### 1. Ядро и общая инфраструктура
| Файл | Назначение |
| :--- | :--- |
| [`guards.py`](guards.py) | `NoBackpropGuard`, `LoRAManager`, `BaselineBackpropProfiler`, замеры VRAM и `rank <= 16` |
| [`model_loader.py`](model_loader.py) | Загрузка 8-битной `ornith-ai/Ornith-1.0-9B`, удаление `visual`, `dequantize_rows` через `SCB`, послойный степпинг `Qwen3.5` |
| [`unified_model_utils.py`](unified_model_utils.py) | Унифицированный слой-степпинг и `ModelSpec` для `SmolLM2-360M` (`fp16`) и `Ornith-1.0-9B` (`LLM.int8()`) |
| [`nullspace_cache.py`](nullspace_cache.py) | Потоковая ковариация $C_0$ из `smol-smoltalk` и `svd_lowrank(q=512)` для `12288x12288` `down_proj` |
| [`probes.py`](probes.py) | Вспомогательные пробы и генерация отрицательных сущностей |

### 2. Трек A — Адаптация на 8-bit `Ornith-1.0-9B` и биография (см. [`lab_notebook.md`](lab_notebook.md))
| Файл | Назначение |
| :--- | :--- |
| [`dissect_ornith.py`](dissect_ornith.py) | Phase 1: анатомия модели (`anatomy_report.json`), конус Вороного, скачок сигнала на `L27..L31` |
| [`benchmark.py`](benchmark.py) / [`eval_harness.py`](eval_harness.py) | Бенчмарк 25 фактов (Stage 1 & 2 @ 2048) и детерминированный eval с matched batch size |
| [`iter_0_baselines.py`](iter_0_baselines.py) | Iteration 0 ориентиры (`Baseline 0/C/A@512/A@2048-OOM/B`) → `baselines_summary.json` |
| [`iter_16_mechB_bounded_c2l.py`](iter_16_mechB_bounded_c2l.py) | Mech B (0-backprop C2L residual fit) |
| [`iter_28_mechA12_sweetspot.py`](iter_28_mechA12_sweetspot.py) / [`iter_29_mechA13.py`](iter_29_mechA13.py) | Pure 0-backprop Voronoi-Guarded SwiGLU (`Mech A12` / `A13`) + [`diag_iter28.py`](diag_iter28.py) |
| [`iter_12_shared4null.py`](iter_12_shared4null.py) / [`iter_30_shared4null_stable.py`](iter_30_shared4null_stable.py) | 1-слойный изолированный `Shared4Null ResSkip` (исходный и стабилизированный на 9B) |
| [`verify_stage2_mechA.py`](verify_stage2_mechA.py) / [`verify_stage2_and_seeds.py`](verify_stage2_and_seeds.py) | Мульти-сидовая (`42, 1337, 2026`) + Stage 2 (`seq_len=2048`) верификация |
| [`biography_logic_experiment.py`](biography_logic_experiment.py) | Эксперимент на биографии *Dr. Seren Valenwood* (`direct`, `no-think`, `thinking`, `self-recalled`) |

### 3. Трек B — Кросс-масштабный перенос `360M ↔ 9B` (см. [`lab_notebook_transfer.md`](lab_notebook_transfer.md))
| Файл | Назначение |
| :--- | :--- |
| [`bio_logic_benchmark.py`](bio_logic_benchmark.py) / [`transfer_eval.py`](transfer_eval.py) | 3-сидовый кросс-масштабный бенчмарк биографии и логики |
| [`iter_0_transfer_baselines.py`](iter_0_transfer_baselines.py) | Базовые потолки `Base_Unedited`, `InContext_Oracle` и архивные методы |
| [`iter_1_transfer_cot_block.py`](iter_1_transfer_cot_block.py), `iter_3_...` .. [`iter_15_unified_transfer.py`](iter_15_unified_transfer.py) | Итеративная разработка унифицированного переноса (история Итераций 1–15; план Ит. 16 — в [`NEXT_SESSION_HANDOFF.md`](NEXT_SESSION_HANDOFF.md)) |

### 4. Трек C — Картография навыков и универсальный $O(1)$-стек M1–M4 (см. [`lab_notebook_universal.md`](lab_notebook_universal.md))
| Файл | Назначение |
| :--- | :--- |
| [`universal_benchmark.py`](universal_benchmark.py), [`universal_domain1_data.py`](universal_domain1_data.py), [`universal_domain23_data.py`](universal_domain23_data.py) | Мультидоменный анти-чит бенчмарк (`code_api`, `pop_culture`, `bio_logic`) + скрытый Domain 4 (`kestrel_rpc`) |
| [`universal_sandbox.py`](universal_sandbox.py) / [`universal_eval.py`](universal_eval.py) | Изолированная 2-секундная `subprocess`-песочница с `assert`-тестами и общий оценщик |
| [`iter_0_universal_baselines.py`](iter_0_universal_baselines.py) | Milestone 1 Iter 0: `Base`, `InContext_Oracle`, `FullBackprop` (OOM @ 2048 на 9B) |
| [`cartography.py`](cartography.py) | Milestone 1 Iters 1–3: механистическая картография слоёв → `skill_cartography.json` |
| [`universal_sft.py`](universal_sft.py) / [`run_milestone2_sft.py`](run_milestone2_sft.py) / [`run_milestone2_longraw.py`](run_milestone2_longraw.py) | Milestone 2: $O(1)$ SFT (model self-extraction, $\le 4$ loss terms) + 0-backprop Ridge + long-raw контроль |
| [`o1_dpo.py`](o1_dpo.py) / [`run_milestone3_dpo.py`](run_milestone3_dpo.py) | Milestone 3: `FullBackprop DPO` vs `CachedRef O(1) ResSkip DPO` vs `0-Backprop Pref Ridge` |
| [`o1_verifiable_rl.py`](o1_verifiable_rl.py) / [`run_milestone4_rl.py`](run_milestone4_rl.py) | Milestone 4: `O(1) Detached GRPO` vs `0-Backprop Adv-Weighted Ridge RL` |
| [`run_final_verification.py`](run_final_verification.py) | Финальная прогонка замороженного пайплайна на скрытом Domain 4 (`kestrel_rpc` v3) |

### 5. Продвинутые блоки и сохранённые артефакты
- [`blocks_library/`](blocks_library/README.md) — готовые обёртки: [`voronoi_swiglu_block.py`](blocks_library/voronoi_swiglu_block.py), [`shared4null_resskip_block.py`](blocks_library/shared4null_resskip_block.py), [`unified_transfer_block.py`](blocks_library/unified_transfer_block.py), [`universal_o1_posttrain_blocks.py`](blocks_library/universal_o1_posttrain_blocks.py).
- Сводные JSON-результаты: [`anatomy_report.json`](anatomy_report.json), [`baselines_summary.json`](baselines_summary.json), [`stage2_mechA12_results.json`](stage2_mechA12_results.json), [`stage2_shared4null_partial.json`](stage2_shared4null_partial.json), [`biography_logic_results.json`](biography_logic_results.json), [`skill_cartography.json`](skill_cartography.json), [`milestone2_sft_summary.json`](milestone2_sft_summary.json), [`milestone3_dpo_summary.json`](milestone3_dpo_summary.json), [`milestone4_rl_summary.json`](milestone4_rl_summary.json), [`final_heldout_verification.json`](final_heldout_verification.json).
- Построчные логи экспериментов: [`experiments.jsonl`](experiments.jsonl), [`experiments_transfer.jsonl`](experiments_transfer.jsonl), [`experiments_universal.jsonl`](experiments_universal.jsonl).
