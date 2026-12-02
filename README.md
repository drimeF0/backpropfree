# Backprop-Free & $O(1)$-Depth LoRA Knowledge Injection & Post-Training

Исследование и библиотека блоков для **инъекции фактов и пост-тренинга (SFT → DPO → Verifiable RL) без сквозного backpropagation** в rank-$r \le 16$ LoRA-адаптеры на одной видеокарте **Tesla T4 (15 GiB VRAM)** — для **`SmolLM2-360M-Instruct`** (`fp16`) и 8-битной гибридной модели **`ornith-ai/Ornith-1.0-9B`** (`Qwen3_5ForConditionalGeneration`, `GatedDeltaNet` + `full_attention`, `LLM.int8()`).

> **Ключевая мотивация:** на 8-bit `Ornith-1.0-9B` (статический вес `10,485.51 MB` на 15 GiB T4) стандартный полный backprop падает с **OOM** и на длинном контексте (`seq_len = 2048`: `14,447–14,694 MB` даже с `gradient_checkpointing=True, bs=1`), и в полном DPO (`14,305–14,605 MB` OOM). В этом репозитории реализованы и честно измерены два семейства обходных методов под программным контролем `NoBackpropGuard`:
> 1. **Pure 0-Backprop (`torch.no_grad()`):** аналитическая линейная алгебра / Ridge / SVD / Voronoi-Guarded SwiGLU (ни одного `.backward()`).
> 2. **$O(1)$-Depth Single-Layer Isolated:** локальный `.backward()` строго внутри **одного** отцепленного блока за раз (`x_in.detach()`) с пробросом остаточного потока (`ResSkip`).

---

## Навигация по репозиторию

```text
backpropfree/
├── README.md                                  # Этот обзор
├── requirements.txt                           # Зависимости (и важное предупреждение по T4 SM 7.5)
├── algos_explained_ru/                        # Пошаговые разборы всех алгоритмов на русском (01–08)
├── ornith_nobackprop_lab/                     # Основная лаборатория (Ornith-1.0-9B, 360M↔9B, Universal O(1) M1–M4)
│   ├── README.md                              # Индекс всех скриптов, логов и JSON-отчётов лаборатории
│   ├── blocks_library/                        # Переиспользуемые LoRA-блоки и сводная таблица статусов
│   │   ├── voronoi_swiglu_block.py            # Pure 0-backprop Voronoi-Guarded SwiGLU (Mech A13)
│   │   ├── shared4null_resskip_block.py       # 1-слойный изолированный Shared4Null ResSkip (9B stable)
│   │   ├── unified_transfer_block.py          # Кросс-масштабный блок (v9 / v15, partial)
│   │   └── universal_o1_posttrain_blocks.py   # Универсальный стек SFT → DPO → Verifiable RL (≤4 loss terms)
│   ├── lab_notebook.md                        # Журнал 8-bit Ornith-1.0-9B (Phase 1, Iters 0–3, Biography)
│   ├── lab_notebook_transfer.md               # Журнал кросс-масштабного переноса 360M ↔ 9B (Iters 0–15)
│   └── lab_notebook_universal.md              # Журнал картографии и M1–M4 + Domain 4 (Agent #3)
└── research_orig/                             # Архив исходного исследования на SmolLM2-360M-Instruct
    ├── README.md                              # Индекс архива (28 итераций, walkthrough, scratch)
    ├── smollm_nobackprop_lab/                 # Код, логи и blocks_library оригинальной серии на 360M
    └── session_artifacts_and_logs/            # implementation_plan.md, walkthrough.md и диагностические скрипты
```

---

## Быстрый старт (Tesla T4 / CUDA)

```bash
git clone https://github.com/drimeF0/backpropfree.git
cd backpropfree
pip install -r requirements.txt
```

> [!WARNING]
> **Не устанавливайте `flash-linear-attention`, `fla-core` или `causal_conv1d` на Tesla T4 (SM 7.5)!** Triton-ядра зависают на этапе JIT-компиляции. Встроенные PyTorch-фоллбэки в `transformers` для `GatedDeltaNet` полностью рабочие и ожидаемы.

Минимальный пример вызова готовых блоков из `ornith_nobackprop_lab/`:

```python
import sys
sys.path.insert(0, "ornith_nobackprop_lab")

from unified_model_utils import load_model_by_scale
from universal_benchmark import build_domain_spec, load_smoltalk_disjoint
from blocks_library.universal_o1_posttrain_blocks import (
    universal_o1_sft,
    universal_o1_dpo,
    universal_o1_grpo,
)

model, tok, spec = load_model_by_scale("large", device="cuda")  # 8-bit Ornith-1.0-9B
cal_texts, _ = load_smoltalk_disjoint(tok)
domain = build_domain_spec("bio_logic", seed=42)

mgr_sft, diag_sft = universal_o1_sft(model, tok, spec, domain.doc_text, cal_texts, "cuda")
mgr_dpo, diag_dpo = universal_o1_dpo(model, tok, spec, domain.pref_pairs, cal_texts, "cuda", existing_mgr=mgr_sft)
```

---

## Основные результаты по этапам проекта

Все приведённые метрики зафиксированы в JSON-артефактах и журналах внутри [`ornith_nobackprop_lab/`](ornith_nobackprop_lab/README.md).

### 1. Инъекция 25 синтетических фактов на 8-bit `Ornith-1.0-9B` ([`lab_notebook.md`](ornith_nobackprop_lab/lab_notebook.md))

| Метод | Режим | Verbatim | Paraphrase | Locality | Bleed | Retention | KL Div | Stage-2 @ 2048 Overhead | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_0_Unedited` | База (без правок) | `0.00` | `0.00` | `0.6333`* | `0.00` | `1.00` | `0.00` | `0.0 MB` | `0.0s` |
| `Baseline_C_InContext` | Документ в промпте | `1.00` | `1.00` | `0.1667` | `0.0667` | `1.00` | `0.00` | `0.0 MB` | `0.0s` |
| `Baseline_A_seq512` (`ckpt`) | Полный backprop (5 шагов) | `0.04` | `0.04` | `0.1667` | `0.1333` | `0.9833` | `0.1909` | `+3242.66 MB` (@ 512) | `374.31s` |
| `Baseline_A_seq2048` (`ckpt`) | Полный backprop (5 шагов) | — | — | — | — | — | — | **`+4111.93 MB` (OOM)** | — |
| `Baseline_B_100step` | Полный backprop (100 шагов) | `0.84` | `0.84` | `0.1333` | `0.40` | `0.9667` | `1.0655` | `+3234.47 MB` (@ 64) | `1374.98s` |
| **`Mech A13`** (3 сида) | **0-Backprop** (`no_grad`) | `0.400 ± 0.086` | `0.440 ± 0.059` | `0.878 ± 0.016` | `0–3.3%` | **`1.000`** | **`0.00079`** | **`3451.55 MB`** (`0.839x` OOM) | `168.2 ± 9.1s` |
| **`Shared4Null-Stable`** (`s42/1337`) | **1-Layer Detached** | `0.64 / 0.48` | `0.56 / 0.36` | `0.30 / 0.40` | `13–23%` | `0.983 / 1.00` | `0.0015–0.0026` | **`2355.35 MB`** (`0.573x` OOM) | `~222s` |

\* Значение до исправления несоответствия batch size между эталоном и eval (исправлено в `eval_harness.py`).

### 2. Биография и multi-hop логика — *Dr. Seren Valenwood* (`Ornith-1.0-9B`)

| Режим | Direct (6) | Logic no-think (9) | Logic thinking (9) | Self-recalled (9) | KL Div | Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_Unedited` | `0.0000` | `0.1111` | `0.2222` | `0.1111` | `0.0` | `1.00` |
| `InContext_Oracle` | `1.0000` | `0.4444` | **`1.0000`** | — | `0.0` | — |
| `Mech A13` (0-backprop) | `0.3333` | `0.2222` | `0.3333` | `0.4444` | `0.000387` | `1.00` |
| `Shared4Null-Stable` (1-layer) | **`0.8333`** | `0.1111` | `0.3333` | **`1.0000`** | `0.008044` | `0.9667` |

**Вывод:** `Shared4Null-Stable` лучше всего **записывает** атомарные факты (`5/6` direct, `9/9` при самовызове фактов в CoT), но спонтанная одноходовая композиция остаётся узким местом (`1–3/9`). Подробный кросс-масштабный перенос (`360M ↔ 9B`, итерации 0–15, где `Iter 9` на `9B` и `Iter 15` на `360M` достигли **9/10 ворот**) разобран в [`lab_notebook_transfer.md`](ornith_nobackprop_lab/lab_notebook_transfer.md) и [`NEXT_SESSION_HANDOFF.md`](ornith_nobackprop_lab/NEXT_SESSION_HANDOFF.md).

### 3. Картография навыков и универсальный $O(1)$-стек M1–M4 ([`lab_notebook_universal.md`](ornith_nobackprop_lab/lab_notebook_universal.md))

Строгий анти-чит протокол: ноль ручных якорей, ноль regex-парсинга документа (только `Model Self-Extraction` в `no_grad()`), $\le 4$ слагаемых в функции потерь, изолированная 2-секундная Python-песочница и скрытый Domain 4 (`kestrel_rpc` v3).

1. **Картография (`cartography.py` → `skill_cartography.json`):** в гибридной `Ornith-1.0-9B` извлечение фактов, привязка API (`30×` сильнее) и multi-hop маршрутизация (`8.6×` сильнее) идут через **`full_attention` слои `[15, 19, 23, 27, 31]`**, а не `GatedDeltaNet`. Ось ложных отказов линейно разделяется на `L18–L23` (`AUC = 1.00`, `cos > 0.91` на обеих моделях).
2. **O(1) & 0-Backprop DPO (`o1_dpo.py` — главный положительный результат):**

| Метод | Модель | Implicit Win | Retention | KL Div | Peak Activation Overhead | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard_FullBackprop_DPO` | `360M` | `1.000` | `0.9286` | `0.0055` | `4046.85 MB` | `11.95s` |
| **`CachedRef_O1_ResSkip_DPO`** | `360M` | **`0.9444`** | `0.9643` | `0.0016` | **`266.16 MB`** (`15.2×` меньше) | `5.81s` |
| **`ZeroBackprop_Pref_Ridge`** | `360M` | `0.8333` | `0.9822` | `0.000085` | **`277.90 MB`** | `3.62s` |
| `Standard_FullBackprop_DPO` (`ckpt`) | `9B` | **OOM** (`14.3–14.6 GB`) | — | — | `3819.78–4119.11 MB` (**OOM**) | — |
| **`CachedRef_O1_ResSkip_DPO`** | `9B` | **`0.8333`** | **`1.0000`** | `0.0089` | **`1010.00 MB`** | `53.85s` |
| **`ZeroBackprop_Pref_Ridge`** | `9B` | **`0.9167`** | **`1.0000`** | `0.0036` | `2637.77 MB` | `291.85s` |

3. **SFT, Verifiable RL и скрытый Domain 4 (`kestrel_rpc` v3):**
   - `O(1) SFT` переносит декларативные знания на `9B` (`bio direct=0.50`, `pop para=0.50`, на скрытом Domain 4 `d4_qa` удваивается `0.1667 -> 0.3333` при `retention=1.0, KL=0.0164`), но **`code_pass1 = 0.00`** на обоих масштабах (самоэкстракция без фильтрации через песочницу даёт неисполняемые примеры кода).
   - `O(1) GRPO` и `0-Backprop AdvRidge RL` работают в рамках $O(1)$ памяти (`+194–349 MB` на 360M), но при `0/36` успешных роллаутах на `9B code_api` корректно фиксируют нулевую дисперсию наград: RL не создаёт компетентность с нуля ниже порога SFT.

---

## Ключевые инженерные находки для `Qwen3.5` / `LLM.int8()`

- **`Qwen3_5RMSNorm` центрирован в нуле:** реальный множитель нормировки равен `1.0 + norm.weight.float()`, а не `norm.weight`.
- **Выборочная деквантизация `Linear8bitLt`:** масштабы `SCB` могут находиться на `weight.SCB` (до первого forward) или `state.SCB` (после); декодируются только $r \le 16$ нужных строк (`dequantize_rows` в [`model_loader.py`](ornith_nobackprop_lab/model_loader.py)).
- **Чанкование `lm_head` (`248,320 × 4096`):** перевод всей матрицы в `fp32` стоит `4.07 GB` (OOM), поэтому проекция идёт чанками по токенам (`tok_chunk <= 96`).
- **Спектральное отбеливание $12288 \times 12288$:** плотный `eigh(12288)` падает с cuSOLVER OOM (`2.26 GB`); заменён на блочную симметризацию + `torch.svd_lowrank(q=512)` в [`nullspace_cache.py`](ornith_nobackprop_lab/nullspace_cache.py).

---

## Подробная документация

- **[`algos_explained_ru/`](algos_explained_ru/README.md)** — 8 русскоязычных глав от устройства моделей и геометрии Вороного до `O(1)` SFT/DPO/RL.
- **[`ornith_nobackprop_lab/README.md`](ornith_nobackprop_lab/README.md)** — полный индекс скриптов и JSON-артефактов.
- **[`ornith_nobackprop_lab/blocks_library/README.md`](ornith_nobackprop_lab/blocks_library/README.md)** — API и честная сводка статусов переиспользуемых блоков.
- **[`research_orig/README.md`](research_orig/README.md)** — архив первоначального исследования на `SmolLM2-360M-Instruct`.
