# CT-STL-SCvx — Gate-0 & Gate-0B Kill-Test Archive

Воспроизводимый архив экспериментов **Gate-0** и **Gate-0B** (0% обучения нейросетей — чистая oracle-noise диагностика поверх реального решателя `QOCO 0.3.2` / `Clarabel 0.11.1` без dual warm-start) для проверки гипотезы об амортизированном предсказании логических ветвей и расписания гомотопии $c_k$ в непрерывном последовательном выпуклом программировании (**CT-STL-SCvx**).

**Все результаты, таблицы, профилирование, тесты МакНемара и вердикты собраны в одном файле:** [`RESULTS.md`](./RESULTS.md).

## Структура репозитория

```text
.
├── RESULTS.md                          # Сводный отчёт по всем прогонам (v1, v2, 0B)
├── kaggle_gate0_ct_stl_scvx/
│   ├── gate0_ct_stl_scvx_killtest.py   # Gate-0: Сценарий A (6-DoF PDG) + Сценарий B (6-DoF Swarm)
│   └── kernel-metadata.json            # Kaggle CPU metadata
├── kaggle_gate0b_swarm/
│   ├── gate0b_swarm_diagnostic.py      # Gate-0B: Swarm (M ∈ {4,5,6}, n=180, 4-class homotopy, OOD cal)
│   └── kernel-metadata.json            # Kaggle CPU metadata
└── results/
    ├── gate0_v1/                       # Kaggle v1 (первичный прогон, выявивший таймаут-клифф)
    ├── gate0_v2/                       # Kaggle v2 (полный Gate-0: A=200, B=100)
    ├── gate0b_swarm/                   # Kaggle Gate-0B (n=180, 60/60/60, аналит. градиенты)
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
```

Полный прогон на Kaggle (CPU, `4 vCPU / ~30 GB RAM`, `enable_gpu: false`):

```bash
kaggle kernels push -p kaggle_gate0_ct_stl_scvx
kaggle kernels push -p kaggle_gate0b_swarm
```
