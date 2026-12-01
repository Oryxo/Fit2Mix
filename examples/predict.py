"""Run after `pip install -e .` from the release directory."""
import numpy as np
from fit2mix import Fit2Mix

t = np.arange(512, dtype=np.float32)
history = 10 + 2 * np.sin(2 * np.pi * t / 24) + 0.01 * t
model = Fit2Mix()
prediction = model.predict(history, horizon=96, seasonality=24)
assert prediction.shape == (96,)
print("Parameters:", model.parameter_count)
print("Forecast (first 8 steps):", prediction[:8])
