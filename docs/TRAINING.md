# Readout training

Install `python -m pip install -e '.[train]'` from the release root. Training runs on CPU with one PyTorch thread. Candidate trajectories are cached before optimization, so only the 2,430-parameter readout participates in gradient updates.

## Historical recipe

| Setting | Value |
| --- | --- |
| Initialization | Bundled `fit2mix/weights/initial_readout.pt`, the original source-trained parent |
| Train / validation windows | 12,000 / 2,200 |
| Seed / budget / selected step | 6121 / 4,000 / 3,400 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.001 |
| Gradient clipping | Global norm 1.0 |
| Sampling | 4 windows per real source + 11 synthetic windows, with replacement |
| Source balancing | 0.8 × mean of eleven real-source means + 0.2 × synthetic mean |
| Distillation | 0.7 × teacher log-MAE + 0.3 × source-truth log-MAE |
| Smoothing / reference | `log(normalized_MAE + 0.05) - log(fixed_reference + 0.05)` |
| Validation | Every 200 steps; equal real-source true log-MAE; initial parent also eligible |
| State bank | Original pole-repaired evidence bank; history capped to 3,072 |
| Normalization | Full original source history mean/std; source-history scale floor |
| Teacher | `autogluon/chronos-2-small`, revision `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`, median forecast |

The real source order is fixed: `BEIJING_SUBWAY_30MIN`, `m5`, `bdg-2_panther`, `ideal`, `australian_electricity_demand`, `oikolab_weather`, `monash_m3_monthly`, `monash_m3_quarterly`, `monash_m3_yearly`, `monash_m3_other`, `nn5_weekly`. Synthetic source names begin with `synthetic_`. Source order affects the sampled index stream.

The final v33 composition shares the resulting readout across the original and robust banks and applies guard coefficient 2.0. No further gradient training is performed for that composition. This is continuation from the provided source-trained initialization, not training the whole historical lineage from random initialization.

## Exact historical cache inputs

Raw source data, candidate caches and teacher predictions are external inputs. They are not included in this code release. To rerun the exact recorded readout stage, obtain the original artifacts listed in `fit2mix/resources/training_provenance.json`:

| Argument directory | Required files |
| --- | --- |
| `--cache-dir` | `train_pole_cache.pt`, `validation_pole_cache.pt` |
| `--teacher-dir` | `completion.json`, `train_teacher.npz`, `validation_teacher.npz`, `train_records.json`, `validation_records.json` |

The converter verifies every original file hash and each teacher/history/horizon alignment before converting to a data-only NPZ format. It rejects other pickle caches; do not bypass its checks.

```bash
python -m fit2mix.convert_training_cache \
  --cache-dir /path/to/gate_distillation \
  --teacher-dir /path/to/teacher_source14200 --output data/source_cache
python -m fit2mix.train \
  --train data/source_cache/train.npz --validation data/source_cache/validation.npz \
  --output outputs/readout
```

The training command defaults to the historical seed, 4,000 steps, 200-step validation cadence and teacher weight 0.7. Use `--teacher-weight 0` for a new truth-only control; it is not the released final checkpoint. Outputs include `best.pt`, `summary.json`, `history.json`, and the data-only NumPy export under `numpy/`.

The trainer evaluates the initialization through PyTorch, while the historical script recorded its initial score through an exact NumPy baseline. This can change the last few digits of the initial score. The sampling, training loss and subsequent source-validation arithmetic are retained. PyTorch/NumPy/BLAS versions may affect numerical retraining; use the original bundled weights when exact inference identity is required.

## Prepare new source windows

For new source-training experiments, provide one JSON object per line containing:

| Field | Required content |
| --- | --- |
| `source` | One of the eleven real source names above, or a `synthetic_...` family |
| `history` | Chronological one-dimensional source history; JSON `null` may mark missing values |
| `target` | Source future values for supervised training, with at least one finite observation |
| `seasonality` | Positive integer period, default 1 |
| `teacher` | Complete finite teacher forecast, same length as `target`; required for teacher weight 0.7 |
| `reference_error` | Optional fixed normalized reference MAE; defaults to the last-observation forecast's error |

Teacher forecasts must come from the fixed teacher revision using only `history[-3072:]`, with the corresponding horizon and median quantile. The package does not generate them or redistribute the teacher. Obtain teacher code and weights from the [official model page](https://huggingface.co/autogluon/chronos-2-small). Source train/validation windows must be separated before preparation; never insert benchmark future labels into these files. Source names alone do not establish disjoint data content.

```bash
python -m fit2mix.training_data --windows /path/to/train.jsonl --output data/new_train.npz
python -m fit2mix.training_data --windows /path/to/validation.jsonl --output data/new_validation.npz
python -m fit2mix.train --train data/new_train.npz --validation data/new_validation.npz \
  --output outputs/new_readout
```

Validation contains the eleven real sources only. New training windows, sampling or normalization changes define a new experiment; these commands do not reconstruct the original 14,200 windows from raw datasets. The reference term is fixed per window and does not affect its gradient, but changing it changes reported absolute loss/validation values.

Run a newly exported readout with the same two-bank inference composition:

```python
from fit2mix import Fit2Mix
model = Fit2Mix.from_portfolio("outputs/new_readout/numpy/portfolio.json")
forecast = model.predict(history, horizon=96, seasonality=24)
```

This explicit constructor loads an experimental readout. `Fit2Mix()` always loads and verifies the original paper checkpoint.
