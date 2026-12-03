# Fit2Mix: Decoupling Local Dynamics Extrapolation from Pretrained Combination for Time Series Forecasting

**Xiang Ao**, **Fanda Fan\***, **Jianfeng Zhan**  
*Institute of Computing Technology, Chinese Academy of Sciences*

[GitHub](https://github.com/AStar678/Fit2Mix) · [Training Guide](docs/TRAINING.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [License (MIT)](LICENSE)

![Fit2Mix forecasting error versus shared pretrained parameter count on LTSF and GIFT-Eval](assets/fig_intro_advantage.png)

*Forecasting error vs. shared pretrained parameter count on (a) LTSF (28 long-horizon tasks) and (b) GIFT-Eval (97 cross-domain tasks). Lower-left is better.*

## Highlights

- **2,430 (2.4K) shared parameters**: Concentrates all cross-source pretraining into a ~9.7 KB readout—**3–5 orders of magnitude** smaller than 2.5M–453M models.
- **Zero-shot accuracy across 125 tasks**: Outperforms lightweight models (Super-Linear, ROSE) and mainstream TSFMs (Chronos, Chronos-Bolt, Moirai, Time-MoE, Timer-XL, TimesFM), approaching 100M-scale foundation models.
- **CPU-native & NumPy-only**: Runs in **66.8 ms** per request with **57.2 MiB** peak RSS on a single CPU thread (2.30×–33.44× faster and 85.4%–97.2% less memory than 2.5M–200M baselines), with all frozen weights bundled.

## Method

![Fit2Mix unified architecture](assets/fig_replay_readout_bank.png)

Fit2Mix decouples **on-the-fly local dynamics extrapolation** from **pretrained reliability matching**:

1. **Local Dynamics Extrapolation**: Fits up to 34 complementary operators (levels, damped trend, direct seasonal, root-stabilized Cycle-AR, multi-period phase templates, and residual AR8) on the visible lookback window—invariant to context length and horizon.
2. **Backtesting & 2.4K Readout**: Runs multi-origin rolling backtesting inside the visible history to extract dimensionless error and cycle-support features; a 2,430-parameter hierarchical readout (`3 × 801 + 27`) outputs full-horizon convex weights.
3. **Bounded Dual-Bank Fusion**: Reuses the same readout across short-term (`3,072`) and robust long-history (`16,384`) banks, projecting the long-bank forecast onto `[b_h - 2 s_b, b_h + 2 s_b]`.

## Main Results

### Forecasting Accuracy (LTSF & GIFT-Eval)

![Overall forecasting error on LTSF and GIFT-Eval](assets/fig_main_benchmarks.png)

| Benchmark | Fit2Mix (2.4K) | Key Comparisons (Lower Error by Fit2Mix) |
| --- | --- | --- |
| **LTSF (28 tasks, cap 3,072)** | **0.314** MSE / **0.326** MAE | Beats Super-Linear (2.5M, +3.8% MSE), ROSE (7.4M, +17.4%), Timer-XL (84M, +3.1%), Moirai (91M, +10.3%), Time-MoE (113M–453M, +8.2%–9.0%), TimesFM (200M, +15.5%), Chronos (201M, +28.6%); matches Chronos-2-small (28M) |
| **GIFT-Eval (97 tasks, 371K windows)** | **0.7718** nMASE / **0.7595** nMAE / **0.5848** nMSE | Beats Moirai (91M, 0.9010), Chronos (201M, 0.8758), Super-Linear (2.5M, 0.8568), Chronos-Bolt-small (48M, 0.8221), and Chronos-Bolt-base (205M, 0.8076) |

### Single-Request CPU Efficiency

![Single-request CPU latency and peak RSS](assets/cpu_cost.png)

Single-threaded CPU benchmark on Intel Xeon Platinum 8380 (batch size 1, context 3,072, including dual-bank fitting and 3-origin backtesting):

| Model | Params | Latency (ms) ↓ | Peak RSS (MiB) ↓ |
| --- | ---: | ---: | ---: |
| **Fit2Mix (NumPy)** | **2.4K** | **66.8** | **57.2** |
| Super-Linear | 2.5M | 11.2 | 391.3 |
| Chronos-2-small | 28M | 153.5 | 619.7 |
| Chronos-2 | 120M | 653.5 | 1,104.4 |
| TimesFM 2.5 | 200M | 2,233.6 | 2,074.4 |

## Installation

Requires Python 3.10+ (Python 3.12 recommended). All inference weights are included; NumPy is the only runtime dependency.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Optional extras: `pip install -e '.[train]'` (PyTorch training) and `pip install -e '.[eval]'` (benchmark evaluation).

## Quick Start

```python
import numpy as np
from fit2mix import Fit2Mix

t = np.arange(512, dtype=np.float32)
history = 10 + 2 * np.sin(2 * np.pi * t / 24)
model = Fit2Mix()
forecast = model.predict(history, horizon=96, seasonality=24)
print(forecast.shape, model.parameter_count)  # (96,) 2430
```

- Use `model.predict_channels(history_2d, horizon, seasonality)` for multivariate `[time, channels]` input (channel-independent).
- `seasonality` is the known seasonal period (e.g., `24` for hourly, `96` for 15-min, `1` if unknown). `NaN`/`Inf` are treated as missing values.
- CLI example:

```bash
python examples/predict.py
python -m fit2mix --input examples/history.csv --columns value --horizon 96 --seasonality 24 --output outputs/forecast.csv
```

## Verification & Reproduction

Run unit tests, release checksum verification, and archived GIFT-Eval aggregation without downloading external data:

```bash
python -m unittest discover -s tests -v
python verify_release.py
python -m fit2mix.summarize --benchmark gift --results reference/gift_point_results.csv --reference reference/seasonal_naive.csv
```

For full LTSF (28 tasks) and GIFT-Eval (97 tasks) benchmark evaluation commands, dataset paths, and readout training details, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/TRAINING.md](docs/TRAINING.md).

## Repository Structure

- `fit2mix/model.py`, `fit2mix/_runtime/`: Portable `Fit2Mix` API and frozen NumPy runtime
- `fit2mix/weights/`: Bundled 2.4K inference weights (`portfolio.json`, `expert_*/model.json`), PyTorch checkpoints (`best.pt`, `initial_readout.pt`), and `final_model.json`
- `fit2mix/train.py`, `fit2mix/evaluate.py`, `fit2mix/prepare_ltsf.py`, `fit2mix/summarize.py`: Training and benchmark scripts
- `assets/`, `docs/`, `examples/`, `reference/`, `tests/`: Figures, guides, examples, archived results, and regression tests

## License

Code and model weights are released under the [MIT License](LICENSE). Third-party benchmark data and notices retain their original terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{ao2026fit2mix,
  title   = {Fit2Mix: Decoupling Local Dynamics Extrapolation from Pretrained Combination for Time Series Forecasting},
  author  = {Ao, Xiang and Fan, Fanda and Zhan, Jianfeng},
  year    = {2026},
  note    = {Preprint},
  url     = {https://github.com/AStar678/Fit2Mix}
}
```
