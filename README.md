# CT-STL-SCvx — Gate-0, Gate-0B & Stage-1 Q1 Dataset Archive

Воспроизводимый архив экспериментов **Gate-0**, **Gate-0B** и генерации Q1-датасета **Stage-1 (`n = 4 100`)** (0% обучения нейросетей — реальный решатель `QOCO 0.3.2` / `Clarabel 0.11.1` без `dual_warm_start`, независимая проверка `DOP853`).

**Все результаты, таблицы, профилирование, тесты МакНемара, аудит датасета и вердикты собраны в одном файле:** [`RESULTS.md`](./RESULTS.md).

## Структура репозитория

```text
.
├── RESULTS.md                          # Сводный отчёт по всем прогонам (v1, v2, 0B, Stage-1)
├── kaggle_gate0_ct_stl_scvx/           # Gate-0: Сценарий A (6-DoF PDG) + Сценарий B (6-DoF Swarm)
├── kaggle_gate0b_swarm/                # Gate-0B: Swarm (M ∈ {4,5,6}, n=180, 4-class homotopy, OOD cal)
├── stage1_kaggle_shards/               # Stage-1: ядро генератора, 5 шардов и merge_and_audit_stage1.py
├── dataset_stage1_ct_stl_scvx/         # Итоговый Q1-датасет (32.11 MB, allow_pickle=False, n=4100)
│   ├── train.npz                       # 3 000 (1000×M=4, 1000×M=5, 1000×M=6)
│   ├── val.npz                         # 600 (200×M=4, 200×M=5, 200×M=6)
│   ├── test_id.npz                     # 300 (100×M=4, 100×M=5, 100×M=6) + branch_ids + V0(seq)
│   ├── test_ood_m8.npz                 # 100 (M=8, 28 пар избегания) + branch_ids + V0(seq)
│   ├── test_ood_shift.npz              # 100 (M∈{4,5,6}, сдвиг физики/ограничений) + branch_ids + V0(seq)
│   └── manifest.json                   # Версии пакетов, константы физики, статистика по сплитам
└── results/
    ├── gate0_v1/                       # Kaggle v1 (первичный прогон)
    ├── gate0_v2/                       # Kaggle v2 (полный Gate-0: A=200, B=100)
    ├── gate0b_swarm/                   # Kaggle Gate-0B (n=180, 60/60/60, аналит. градиенты)
    ├── stage1_shards/                  # Метаданные и логи всех 5 шардов Stage-1
    └── smoke/                          # Локальный smoke-test артефакт
```

## Ключевые требования и гарантии честности

- **0% обучения нейросетей** (чистая oracle-noise диагностика).
- **Решатель:** `QOCO 0.3.2` (резервный `Clarabel 0.11.1`), `dual_warm_start = False`, BLAS `1` поток на процесс.
- **Независимая проверка непрерывности:** каждая сошедшаяся траектория интегрируется заново через `scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-9, atol=1e-11)` на плотной сетке `>= 2001` точек.
- **Валидация решателя:** прямой конический билдер сверен с `Clarabel` (`diff = 1.34e-07`) и `CVXPY/CLARABEL` (`diff = 6.60e-08`, `cvxpy_match = true`).

## Запуск

Локальный smoke-test:

```bash
python kaggle_gate0_ct_stl_scvx/gate0_ct_stl_scvx_killtest.py --smoke
python kaggle_gate0b_swarm/gate0b_swarm_diagnostic.py --smoke
python stage1_kaggle_shards/stage1_gen_core.py --shard smoke_all --smoke
```

Полный прогон на Kaggle (CPU, `4 vCPU / ~31 GB RAM`, `enable_gpu: false`):

```bash
kaggle kernels push -p kaggle_gate0_ct_stl_scvx
kaggle kernels push -p kaggle_gate0b_swarm
# Stage-1 (5 параллельных шардов):
kaggle kernels push -p stage1_kaggle_shards/shard_1_m4
kaggle kernels push -p stage1_kaggle_shards/shard_2_m5
kaggle kernels push -p stage1_kaggle_shards/shard_3_m6
kaggle kernels push -p stage1_kaggle_shards/shard_4_tests
kaggle kernels push -p stage1_kaggle_shards/shard_5_m8
```
