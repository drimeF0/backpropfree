# `research_orig/` — Исходное исследование на `SmolLM2-360M-Instruct` (архив)

Архив завершённой первой фазы проекта на `HuggingFaceTB/SmolLM2-360M-Instruct` (`float16`, Tesla T4 15 GiB), на базе которой затем строилось масштабирование на 8-bit `Ornith-1.0-9B` и универсальный $O(1)$-стек.

## Структура

- [`smollm_nobackprop_lab/`](smollm_nobackprop_lab/) — полная серия из 28 итераций (`iter_0_baselines.py` .. `iter_28_mechA12_sweetspot.py`), диагностика локальности, эксперимент с биографией (`biography_logic_experiment.py`), 3-сидовая и Stage-2 (`seq_len=2048`) верификация:
  - [`smollm_nobackprop_lab/lab_notebook.md`](smollm_nobackprop_lab/lab_notebook.md) — подробный журнал экспериментов;
  - [`smollm_nobackprop_lab/blocks_library/README.md`](smollm_nobackprop_lab/blocks_library/README.md) — сводка по блокам `Mech A12` (`voronoi_swiglu_block.py`) и `Shared4Null` (`shared4null_resskip_block.py`).
- [`session_artifacts_and_logs/`](session_artifacts_and_logs/) — план исследования ([`implementation_plan.md`](session_artifacts_and_logs/implementation_plan.md)), итоговый обзор ([`walkthrough.md`](session_artifacts_and_logs/walkthrough.md)) и диагностические scratch-скрипты ([`scratch/`](session_artifacts_and_logs/scratch/)).
