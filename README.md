# Fit2Mix: Decoupling Local Dynamics Extrapolation from Pretrained Combination for Time Series Forecasting

**Xiang Ao**, **Fanda Fan\***, **Jianfeng Zhan**  
*Institute of Computing Technology, Chinese Academy of Sciences*

[GitHub](https://github.com/AStar678/Fit2Mix) · [Training](docs/TRAINING.md) · [Reproduction details](docs/REPRODUCIBILITY.md) · [License (MIT)](LICENSE)

![Fit2Mix forecasting error versus shared pretrained parameter count on LTSF and GIFT-Eval](assets/fig_intro_advantage.png)

*Forecasting error versus shared pretrained parameter count on (a) LTSF (28 long-horizon tasks) and (b) GIFT-Eval (97 cross-domain tasks). Lower-left is better.*

## Highlights

- **Ultra-compact 2.4K shared parameters**: Concentrates all cross-source pretraining capacity into a **2,430-parameter** (`~9.7 KB` in float32) hierarchical matching readout—**3–5 orders of magnitude** smaller than 2.5M–453M pretrained forecasters.
- **Strong zero-shot cross-domain accuracy**: Across **125 tasks** (28 LTSF + 97 GIFT-Eval), Fit2Mix outperforms lightweight pretrained models (Super-Linear, ROSE) and mainstream TSFMs (Chronos, Chronos-Bolt, Moirai, Time-MoE, Timer-XL, TimesFM) while approaching 100M-scale foundation models.
- **CPU-native, NumPy-only serving**: Averages **66.8 ms** per single-series request and **57.2 MiB** peak RSS on a single CPU thread (2.30×–33.44× faster and 85.4%–97.2% less memory than 2.5M–200M baselines), with zero GPU or PyTorch dependency at inference time.
- **Self-contained, verifiable release**: Packages the frozen final paper weights (`TinyCycle-FM v33 / reader_teacher__robust16384_guard2`), exact runtime, SHA-256 verification, regression fixtures, and full evaluation/training pipelines.

## Method Overview

![Fit2Mix unified architecture: multi-origin backtesting, 2.4K hierarchical readout, and bounded dual-bank fusion](assets/fig_replay_readout_bank.png)

Fit2Mix decouples **on-the-fly local dynamics extrapolation** from **pretrained reliability matching** into three stages per request:

1. **On-the-fly local dynamics extrapolation**: Fits up to 34 complementary local operators (local levels, damped trend, direct seasonal projections, root-stabilized Cycle-AR, multi-period phase templates, and short-term residual AR8) directly on the visible lookback window, making the shared network strictly invariant to context length and horizon.
2. **Multi-origin backtesting & 2.4K hierarchical readout**: Refits candidates on up to 3 historical origins inside the visible window to extract dimensionless log-regret errors, cycle-support features (`F in R^{S x 23}`), and context summary (`g in R^8`). Three shared 23→32→1 scoring experts and an 8→3 context gate (`3 × 801 + 27 = 2,430` shared parameters) infer full-horizon convex combination weights `w`.
3. **Bounded dual-bank fusion**: Reuses the same 2.4K readout across a short-term state bank (`L_b = 3,072`) and a robust long-history state bank (`L_l = 16,384`), projecting the long-bank forecast onto `[b_h - 2 s_b, b_h + 2 s_b]` to harvest slow seasonality without stale regime drift.

## Main Results

### Cross-Benchmark Forecasting Accuracy

![Overall forecasting error on LTSF (28 tasks) and GIFT-Eval (97 tasks)](assets/fig_main_benchmarks.png)

**LTSF Benchmark (28 tasks, equal 3,072-step context cap, arithmetic mean across 7 datasets × 4 horizons `{96, 192, 336, 720}`):**

| Baseline | Shared Params | Param Ratio vs. Fit2Mix | Shared Tasks | Fit2Mix MSE Gain (`ΔMSE`) | Fit2Mix MAE Gain (`ΔMAE`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fit2Mix (Ours)** | **2.4K** | **1×** | **28** | **0.314 (MSE)** | **0.326 (MAE)** |
| Super-Linear | 2.5M | 1,029× | 28 | **+3.8%** | **+5.2%** |
| ROSE\* | 7.4M | 3,045× | 28 | **+17.4%** | **+14.9%** |
| Timer-XL\* | 84M | 34.6K× | 24 | **+3.1%** | **+4.4%** |
| Moirai\* | 91M | 37.4K× | 24 | **+10.3%** | **+3.7%** |
| Time-MoE-base\* | 113M | 46.5K× | 20 | **+8.2%** | **+8.3%** |
| TimesFM\* | 200M | 82.3K× | 16 | **+15.5%** | **+7.6%** |
| Chronos\* | 201M | 82.7K× | 28 | **+28.6%** | **+16.9%** |
| Time-MoE-Large\* | 453M | 186K× | 20 | **+9.0%** | **+8.1%** |
| Chronos-2-small | 28M | 11.5K× | 28 | +0.0% | -5.0% |
| Chronos-2 | 120M | 49.4K× | 28 | -2.0% | -6.9% |
| TimesFM 2.5 | 200M | 82.3K× | 28 | -4.9% | -5.7% |

*\*Published zero-shot entries following Super-Linear / Time-MoE; positive `Δ` indicates lower error by Fit2Mix.*

**GIFT-Eval Benchmark (97 tasks, 371,330 official evaluation windows, geometric mean of Seasonal-Naive-normalized metrics ↓):**

| Model | Shared Params | nMASE ↓ | Relative nMASE Gain by Fit2Mix |
| --- | ---: | ---: | ---: |
| **Fit2Mix (Ours)** | **2.4K** | **0.7718** | — |
| Moirai | 91M | 0.9010 | **+14.34%** |
| Chronos | 201M | 0.8758 | **+11.87%** |
| Super-Linear | 2.5M | 0.8568 | **+9.92%** |
| Chronos-Bolt-small | 48M | 0.8221 | **+6.12%** |
| Chronos-Bolt-base | 205M | 0.8076 | **+4.43%** |

### Single-Request CPU Efficiency

![Single-request CPU latency and peak RSS comparison](assets/cpu_cost.png)

Measured across all 28 LTSF configurations (batch size 1, single-threaded BLAS/OpenMP, context cap 3,072) on an Intel Xeon Platinum 8380 host, including dual-bank fitting, 3-origin backtesting, and readout inference for Fit2Mix:

| Model | Shared Params | Mean Latency (ms) ↓ | Speedup | Peak RSS (MiB) ↓ | Memory Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fit2Mix (NumPy)** | **2.4K** | **66.8** | **1.00×** | **57.2** | — |
| Super-Linear | 2.5M | 11.2 | 0.17× | 391.3 | **85.4%** less |
| Chronos-2-small | 28M | 153.5 | **2.30× faster** | 619.7 | **90.8%** less |
| Chronos-2 | 120M | 653.5 | **9.78× faster** | 1,104.4 | **94.8%** less |
| TimesFM 2.5 | 200M | 2,233.6 | **33.44× faster** | 2,074.4 | **97.2%** less |

This release packages the final paper model, historically named `TinyCycle-FM v33 / reader_teacher__robust16384_guard2`. The pretrained weights and numerical runtime are preserved from that model. Inference requires only NumPy, runs on CPU, and does not load a teacher model.

## Install

Use Python 3.10 or newer; Python 3.12 is recommended for the recorded evaluation environment.

```bash
cd open-code
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Optional dependencies:

```bash
python -m pip install -e '.[train]'  # PyTorch readout training
python -m pip install -e '.[eval]'   # LTSF preparation and GIFT evaluation
```

The package includes all inference weights. No model download or parent project directory is needed. Copy this directory elsewhere or install it with `python -m pip install /path/to/open-code`.

## Quick start

```python
import numpy as np
from fit2mix import Fit2Mix

t = np.arange(512, dtype=np.float32)
history = 10 + 2 * np.sin(2 * np.pi * t / 24)
model = Fit2Mix()
forecast = model.predict(history, horizon=96, seasonality=24)
print(forecast.shape)       # (96,)
print(model.parameter_count)  # 2430
```

`history` is one chronological univariate series. `seasonality` is an integer number of observations per seasonal cycle; use 24 for an hourly daily cycle, 96 for a 15-minute daily cycle, and 1 when no frequency prior is available. It is metadata, not a period chosen using future labels. NaN/Inf are treated as missing observations. Empty or entirely missing contexts yield zero forecasts. Predictions are float32 point forecasts.

For multiple channels, pass `[time, channels]` to `model.predict_channels(...)`; the result is `[horizon, channels]`. Each channel is processed independently with the same weights. An instance owns mutable workspaces: use one model per worker. The forecast horizon affects the evidence and mixing weights, so different horizon requests need not have identical overlapping prefixes.

Run the example or forecast CSV columns:

```bash
python examples/predict.py
python -m fit2mix --input examples/history.csv --columns value \
  --horizon 96 --seasonality 24 --output outputs/forecast.csv
```

CSV input must have a header and numeric selected columns, ordered oldest to newest. Blank cells are missing observations. An unselected date column is allowed. Output contains the requested numeric forecast columns; it does not invent timestamps.

## Included files

| Path | Purpose |
| --- | --- |
| `fit2mix/model.py` | Portable `Fit2Mix` API and multichannel wrapper |
| `fit2mix/_runtime/` | Original candidate construction, history backtests, readout and bounded fusion |
| `fit2mix/weights/portfolio.json` | Outer 8→3 router and references to the three experts |
| `fit2mix/weights/expert_*/model.json` | Three 23→32→1 scoring networks and prior strengths, 801 parameters each |
| `fit2mix/weights/best.pt` | Original final PyTorch readout checkpoint |
| `fit2mix/weights/initial_readout.pt` | Original initialization for the source-distillation stage |
| `fit2mix/weights/final_model.json` | Frozen model identity, original hashes and provenance |
| `fit2mix/train.py`, `training_core.py` | Portable source-only readout training and NumPy export |
| `fit2mix/evaluate.py`, `prepare_ltsf.py`, `summarize.py` | Benchmark preparation, resumable evaluation and aggregation |
| `assets/` | Paper figures displayed in this README |
| `reference/` | Historical training records and 97-task point-result/reference tables |
| `tests/` | Original-runtime forecast fixtures and packaging/integrity checks |

The readout contributes `3 × 801 + 27 = 2430` shared parameters. Each bank can also fit up to 3,238 temporary context coefficients/phase slots and construct up to 34 states. Those local quantities, forecast buffers and backtesting refits are not included in the shared parameter count.

## Reproduce forecasts and check the release

```bash
python -m unittest discover -s tests -v
python verify_release.py
```

The regression fixture covers short, periodic, long, constant, empty and missing histories. It was generated by the original implementation. Runtime source hashes and expert hashes are checked when loading weights. Preserve LF line endings in `_runtime/`; changing these frozen files intentionally invalidates the corresponding weight checksums.

Packaging verification also reran the complete 4,000-step readout stage using the locally available original caches: step 3,400 was selected again, the minibatch index hash matched, and every learned parameter was bit-identical to the original checkpoint. The built wheel was installed and tested outside the source directory. See [the verification report](reference/release_verification.json) for the environment and limits of these checks.

## Reproduce benchmark results

Download benchmark data separately. Raw datasets, baseline model weights and teacher weights are not included.

### LTSF: seven datasets, four horizons

Prepare the ETT CSVs from [ETDataset](https://github.com/zhouhaoyi/ETDataset) and the Electricity, Traffic and Weather CSVs referenced by [Time-Series-Library](https://github.com/thuml/Time-Series-Library). Put them beneath a data root with these paths:

| Dataset | Relative CSV path | Seasonality |
| --- | --- | --- |
| ETTh1 / ETTh2 | `ETT-small/ETTh1.csv`, `ETT-small/ETTh2.csv` | 24 |
| ETTm1 / ETTm2 | `ETT-small/ETTm1.csv`, `ETT-small/ETTm2.csv` | 96 |
| Electricity | `electricity/electricity.csv` | 24 |
| Traffic | `traffic/traffic.csv` | 24 |
| Weather | `weather/weather.csv` | 144 |

```bash
python -m fit2mix.prepare_ltsf --data-root /path/to/ltsf_csv \
  --output data/ltsf
python -m fit2mix.evaluate --benchmark ltsf --data-root data/ltsf \
  --context-cap 3072 --cohort full --workers 8 --output outputs/ltsf_3072
python -m fit2mix.summarize --benchmark ltsf \
  --results outputs/ltsf_3072/point_results.csv
```

Preparation verifies the frozen CSV and normalized-array hashes, fits `StandardScaler` on the training segment only, and stores float32 normalized arrays. Evaluation uses all channels, horizons `{96, 192, 336, 720}`, stride-one origins, and the paper's endpoint convention: the last feasible origin is excluded. The main equal-context comparison uses a 3,072-point cap on the model's input, so both banks receive at most 3,072 observations in this protocol. Use `--context-cap 16384` only for the separately labeled native-context setting. The aggregate is an arithmetic mean over 28 task scores.

### GIFT-Eval: 97 tasks, 371,330 univariate windows

Prepare the official [GIFT-Eval repository](https://github.com/SalesforceAIResearch/gift-eval) and [GiftEval dataset](https://huggingface.co/datasets/Salesforce/GiftEval) following the upstream download instructions. Install the repository's dependencies in addition to the evaluation extra above, retaining `gluonts==0.16.2`.

```bash
python -m fit2mix.evaluate --benchmark gift \
  --gift-repo /path/to/gift-eval --data-root /path/to/GiftEval \
  --cohort full --workers 8 --output outputs/gift_native
python -m fit2mix.summarize --benchmark gift \
  --results outputs/gift_native/point_results.csv \
  --reference reference/seasonal_naive.csv
```

The reader expects `src/gift_eval/data.py` and `results/seasonal_naive/all_results.csv` in the upstream checkout. It checks the exact 97-task manifest hash and total window count. A newer benchmark version that changes these will fail rather than silently change the protocol. The model receives at most 16,384 history observations; the MASE denominator uses the **full visible history**, with official missing-value handling and a metric batch size of 256.

Both evaluations support `--resume` with the same command and output path. Completed chunks are hash-checked and reused. Use `--cohort sample` and a different output directory for a preliminary run; sample scores are not full benchmark scores. Full LTSF evaluation includes millions of channel/origin requests and can take substantial time.

The archived final-model GIFT results are:

| Metric | Geometric mean of task / Seasonal Naive ratios |
| --- | ---: |
| nMASE | 0.7717825317519317 |
| nMAE | 0.7594992512072742 |
| nMSE | 0.5847578269570127 |

Verify this aggregation without downloading data:

```bash
python -m fit2mix.summarize --benchmark gift \
  --results reference/gift_point_results.csv --reference reference/seasonal_naive.csv
```

These are archived results bound to the released checkpoint, not a new full benchmark run performed while packaging. Later manuscript tables may contain separately rerun/rounded results; the frozen tables above are the explicit numerical reference for this release.

## Train the readout

The release includes the actual readout objective, source-balanced sampler, optimizer, validation selection and export code, plus the original initialization checkpoint. See [docs/TRAINING.md](docs/TRAINING.md) for the data format and commands.

The historical stage uses 12,000 training windows and 2,200 validation windows from eleven real sources plus seven synthetic families. It jointly tunes all 2,430 parameters for 4,000 steps with seed 6121 and selects step 3,400 on source validation. Its objective combines **0.7 teacher log-MAE and 0.3 source-truth log-MAE**, not a convex combination of target trajectories. The fixed teacher is `autogluon/chronos-2-small`, revision `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`; it is used only during source training.

Exact historical retraining requires the original source-window/candidate caches and matching teacher predictions, which are **not included**. A hash-checked converter supports those inputs. A separate preparer accepts new source windows for training experiments, but those runs are not claimed to reproduce the original weights. Loading the included weights is the direct route to reproducing the final algorithm.

## Scope and provenance

The release contains the selected original v33 weights. It excludes later test-label-trained models, per-task test-score oracles, experimental baselines and private machine orchestration. Development and final configuration selection were informed by GIFT results. Exhaustive deduplication of all upstream teacher/source data was not established; this release does not certify an untouched blind benchmark or a fully audited zero-shot lineage.

Historical `TinyCycle` and `v18/v25/v33` identifiers inside `_runtime/` and checkpoints are retained because source hashes are part of the original format. The public import is `fit2mix`. Relative research paths in provenance JSON are historical identifiers, not files that the public API attempts to access.

Code and student weights are provided under [MIT](LICENSE). Third-party benchmark data, baseline scores and teacher assets retain their original terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you find Fit2Mix useful in your research or applications, please consider citing our paper:

```bibtex
@article{ao2026fit2mix,
  title   = {Fit2Mix: Decoupling Local Dynamics Extrapolation from Pretrained Combination for Time Series Forecasting},
  author  = {Ao, Xiang and Fan, Fanda and Zhan, Jianfeng},
  year    = {2026},
  note    = {Preprint},
  url     = {https://github.com/AStar678/Fit2Mix}
}
```
