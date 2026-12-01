"""Context-only cycle states and evidence for a subsequently trained router.

The default softmin is an untrained baseline, not a pretrained foundation model.
Pseudo forecasts use only their own prefix. Period discovery is frozen before
the first pseudo origin, so even FFT period selection cannot see their labels.
The router is horizon-aware; mixtures need not agree across requested horizons.
Each fixed state does preserve forecast prefixes when its specification is fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


_KINDS = ("last", "mean", "median", "trend", "naive", "phase_mean", "cycle_ar", "context_ar")
FEATURE_NAMES = (
    "pseudo_mae_scaled", "pseudo_relative_best", "pseudo_error_std",
    "pseudo_evidence_fraction", "log_period", "log_memory", "cycle_support",
    "cycle_stability", "log_horizon_cycles", "missing_fraction",
    "log_context_length", "recent_level_shift_scaled", "noise_ratio",
    "forecast_shift_scaled", "forecast_volatility_scaled",
) + tuple(f"kind_{kind}" for kind in _KINDS)


@dataclass(frozen=True)
class _State:
    kind: str
    period: int = 1
    memory: int = 1

    @property
    def name(self) -> str:
        if self.kind in {"last", "trend"}:
            return self.kind
        if self.kind in {"mean", "median"}:
            return f"{self.kind}_{self.memory}"
        return f"{self.kind}_p{self.period}_m{self.memory}"


@dataclass(frozen=True)
class CycleStateBankOutput:
    states: np.ndarray
    features: np.ndarray
    state_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    weights: np.ndarray
    prediction: np.ndarray
    pseudo_mae: np.ndarray
    pseudo_origins: tuple[int, ...]
    validation_horizon: int
    periods: tuple[int, ...]
    discovery_cutoff: int
    scale: float


def _observations(history: np.ndarray, observed_mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(history, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError("history must be a one-dimensional array")
    valid = np.isfinite(raw)
    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != raw.shape:
            raise ValueError("observed_mask must have the same shape as history")
        valid &= mask
    # Causal forward filling: leading missing values use zero, never later data.
    positions = np.maximum.accumulate(np.where(valid, np.arange(raw.size), -1))
    filled = np.zeros_like(raw)
    usable = positions >= 0
    filled[usable] = raw[positions[usable]]
    return filled, valid


def _scale(values: np.ndarray) -> float:
    if values.size == 0:
        return 1.0
    changes = float(np.mean(np.abs(np.diff(values)))) if values.size > 1 else 0.0
    spread = float(np.std(values))
    return max(changes, 0.1 * spread, abs(float(np.mean(values))) * 1e-5, 1e-5)


def _cycle_rollout(history: np.ndarray, horizon: int, period: int, weights: np.ndarray) -> np.ndarray:
    """Each state's full cycle recurses independently; only output is trimmed."""
    order = weights.size
    blocks = (horizon + period - 1) // period
    buffer = np.empty((order + blocks, period), dtype=np.float64)
    buffer[:order] = history[-order * period:].reshape(order, period)
    for step in range(blocks):
        buffer[order + step] = np.einsum("o,op->p", weights, buffer[step:order + step][::-1], optimize=False)
    return buffer[order:].reshape(-1)[:horizon].copy()


class CycleStateBank:
    """Generate at most 24 structured states without access to future targets.

    ``features`` has a fixed schema but the number of states can vary. A shared
    state-wise Torch router can consume it without assigning parameters to state
    indices. ``pseudo_mae`` is normalized MAE averaged across available origins;
    ``scale`` normalizes a future training loss using this history alone.

    Signed context AR is an opt-in ablation: its coefficients are solved locally
    from each prefix, and it must be distinguished from a frozen pretrained gate.
    """

    feature_names = FEATURE_NAMES

    def __init__(
        self,
        *,
        max_periods: int = 2,
        max_states: int = 24,
        validation_origins: int = 3,
        temperature: float = 0.15,
        include_context_ar: bool = False,
    ) -> None:
        if max_periods not in (1, 2):
            raise ValueError("max_periods must be 1 or 2")
        if not 8 <= max_states <= 24:
            raise ValueError("max_states must be between 8 and 24")
        if not 1 <= validation_origins <= 3:
            raise ValueError("validation_origins must be between 1 and 3")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.max_periods = max_periods
        self.max_states = max_states
        self.validation_origins = validation_origins
        self.temperature = float(temperature)
        self.include_context_ar = bool(include_context_ar)

    def _discover_periods(self, prefix: np.ndarray, seasonality: int) -> tuple[int, ...]:
        n = prefix.size
        maximum = max(1, min(512, n // 2))
        periods: list[int] = []
        # Metadata carries no observed target labels; require two available cycles.
        if 1 <= seasonality <= maximum:
            periods.append(seasonality)
        if n >= 16 and float(np.std(prefix)) > 1e-10:
            recent = prefix[-2048:]
            # Remove affine drift before searching the spectrum.
            time = np.arange(recent.size, dtype=np.float64)
            time -= time.mean()
            centered = recent - recent.mean()
            centered -= time * (np.sum(time * centered) / max(np.sum(time * time), 1.0))
            power = np.abs(np.fft.rfft(centered * np.hanning(recent.size))) ** 2
            frequencies = np.arange(power.size)
            power[:2] = 0.0
            valid = (frequencies > 0) & (frequencies >= recent.size / maximum)
            power[~valid] = 0.0
            # Rank a small set, deduplicate rounded periods, keep metadata first.
            for index in np.argsort(power)[-8:][::-1]:
                if power[index] <= 1e-16:
                    continue
                period = int(round(recent.size / int(index)))
                distinct = all(abs(period - old) > max(1.0, 0.05 * old) for old in periods)
                if 2 <= period <= maximum and distinct:
                    periods.append(period)
                if len(periods) >= self.max_periods:
                    break
        if not periods:
            periods = [1]
        return tuple(periods[:self.max_periods])

    def _specifications(self, periods: Sequence[int]) -> tuple[_State, ...]:
        states = [_State("last")]
        states += [_State(kind, memory=width) for width in (8, 32, 128) for kind in ("mean", "median")]
        states.append(_State("trend", memory=32))
        for period in periods:
            states.append(_State("naive", period))
            states.extend(_State("phase_mean", period, depth) for depth in (4, 16, 64))
            states.extend(_State("cycle_ar", period, memory) for memory in (2, 8))
        if self.include_context_ar:
            for period in periods:
                states.extend(_State("context_ar", period, order) for order in (4, 8))
        return tuple(states[:self.max_states])

    @staticmethod
    def _context_weights(values: np.ndarray, period: int, order: int) -> np.ndarray:
        """Small sum-one ridge solve; reject unstable non-unit companion roots."""
        order = min(order, max(1, (values.size - 1) // period))
        default = np.exp(-np.arange(order) / 2.0)
        default /= default.sum()
        start = order * period
        if values.size - start < order + 2:
            return default
        indices = np.arange(max(start, values.size - 512), values.size)
        x = np.stack([values[indices - (j + 1) * period] for j in range(order)], axis=1)
        y = values[indices]
        center, scale = float(y.mean()), _scale(values)
        x, y = (x - center) / scale, (y - center) / scale
        gram = np.einsum("ti,tj->ij", x, x, optimize=False)
        ridge = max(float(np.trace(gram)) / order * 0.1, 1e-6)
        matrix = np.empty((order + 1, order + 1))
        matrix[:order, :order] = gram + ridge * np.eye(order)
        matrix[-1, :order] = matrix[:order, -1] = 1.0
        matrix[-1, -1] = 0.0
        try:
            cross = np.einsum("ti,t->i", x, y, optimize=False)
            weights = np.linalg.solve(matrix, np.r_[cross + ridge * default, 1.0])[:-1]
            roots = np.roots(np.r_[1.0, -weights])
            if not np.isfinite(weights).all() or np.abs(weights).sum() > 4.0 or np.max(np.abs(roots)) > 1.0001:
                return default
            return weights
        except np.linalg.LinAlgError:
            return default

    def _forecast_states(self, history: np.ndarray, horizon: int, specs: Sequence[_State]) -> np.ndarray:
        result = np.empty((horizon, len(specs)), dtype=np.float64)
        if history.size == 0:
            result.fill(0.0)
            return result
        for column, spec in enumerate(specs):
            if spec.kind == "last":
                result[:, column] = history[-1]
            elif spec.kind in {"mean", "median"}:
                window = history[-spec.memory:]
                result[:, column] = np.mean(window) if spec.kind == "mean" else np.median(window)
            elif spec.kind == "trend":
                width = min(spec.memory, history.size // 2)
                slope = (history[-width:].mean() - history[-2 * width:-width].mean()) / width if width > 1 else 0.0
                leads = np.arange(1, horizon + 1, dtype=np.float64)
                result[:, column] = history[-1] + slope * (-np.expm1(leads * np.log(0.98))) / 0.02
            else:
                period = min(spec.period, history.size)
                if spec.kind == "naive":
                    result[:, column] = np.resize(history[-period:], horizon)
                elif spec.kind == "phase_mean":
                    depth = min(spec.memory, history.size // period)
                    phase = history[-depth * period:].reshape(depth, period).mean(axis=0)
                    result[:, column] = np.resize(phase, horizon)
                else:
                    if spec.kind == "cycle_ar":
                        order = min(2 * spec.memory, history.size // period)
                        weights = np.exp(-np.arange(order, dtype=np.float64) / spec.memory)
                        weights /= weights.sum()
                    else:
                        weights = self._context_weights(history, period, spec.memory)
                    result[:, column] = _cycle_rollout(history, horizon, period, weights)
        return result

    def generate(
        self,
        history: np.ndarray,
        horizon: int,
        seasonality: int = 1,
        observed_mask: np.ndarray | None = None,
    ) -> CycleStateBankOutput:
        if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if not isinstance(seasonality, (int, np.integer)) or seasonality < 1:
            raise ValueError("seasonality must be a positive integer")
        values, observed = _observations(history, observed_mask)
        n = values.size
        validation_horizon = min(horizon, 128, max(1, n // 5))
        origins = tuple(sorted(n - k * validation_horizon for k in range(1, self.validation_origins + 1) if n - k * validation_horizon >= 8))
        discovery_cutoff = origins[0] if origins else n
        periods = self._discover_periods(values[:discovery_cutoff], int(seasonality))
        specs = self._specifications(periods)
        states = self._forecast_states(values, horizon, specs)
        errors = []
        evidence = 0
        for origin in origins:
            stop = min(n, origin + validation_horizon)
            mask = observed[origin:stop]
            if not mask.any():
                continue
            predicted = self._forecast_states(values[:origin], stop - origin, specs)
            error = np.abs(predicted[mask] - values[origin:stop][mask, None]).mean(axis=0)
            errors.append(error / _scale(values[:origin]))
            evidence += int(mask.sum())
        if errors:
            error_array = np.stack(errors)
            pseudo_mae = error_array.mean(axis=0)
            error_std = error_array.std(axis=0)
            logits = -(pseudo_mae - pseudo_mae.min()) / self.temperature
            weights = np.exp(np.clip(logits, -700.0, 0.0))
            weights /= weights.sum()
        else:
            # Missing evidence has an explicit feature. Use persistence instead
            # of reporting invented pseudo errors or assuming uniform reliability.
            pseudo_mae = np.zeros(len(specs))
            error_std = np.zeros(len(specs))
            weights = np.zeros(len(specs))
            weights[0] = 1.0
        scale = _scale(values)
        features = np.zeros((len(specs), len(FEATURE_NAMES)), dtype=np.float64)
        best = float(pseudo_mae.min())
        mean = float(values.mean()) if n else 0.0
        recent = float(values[-32:].mean()) if n else 0.0
        spread = float(values.std()) if n else 0.0
        noise = float(np.std(np.diff(values))) if n > 1 else 0.0
        missing_fraction = 1.0 - float(observed.mean()) if n else 1.0
        stability: dict[int, float] = {}
        for spec in specs:
            p = spec.period
            if p not in stability:
                difference = float(np.mean(np.abs(values[p:] - values[:-p]))) if n > p else scale
                stability[p] = float(np.exp(-min(difference / max(spread, scale), 50.0)))
        for index, spec in enumerate(specs):
            features[index, :15] = (
                pseudo_mae[index], (pseudo_mae[index] - best) / max(best, 0.05), error_std[index],
                evidence / max(1, len(origins) * validation_horizon),
                np.log1p(spec.period) / np.log(2049.0), np.log1p(spec.memory) / np.log(65.0),
                min(n / max(1, spec.period * spec.memory), 1.0), stability[spec.period],
                np.log1p(horizon / spec.period) / np.log(2049.0), missing_fraction,
                np.log1p(n) / np.log(16385.0), (recent - mean) / scale,
                noise / max(spread, scale), (float(states[:, index].mean()) - recent) / scale,
                float(states[:, index].std()) / scale,
            )
            features[index, 15 + _KINDS.index(spec.kind)] = 1.0
        features = np.clip(np.nan_to_num(features, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
        return CycleStateBankOutput(
            states=states, features=features, state_names=tuple(s.name for s in specs),
            feature_names=FEATURE_NAMES, weights=weights,
            prediction=np.einsum("hs,s->h", states, weights, optimize=False),
            pseudo_mae=pseudo_mae, pseudo_origins=origins, validation_horizon=validation_horizon,
            periods=periods, discovery_cutoff=discovery_cutoff, scale=scale,
        )

    def predict(self, history: np.ndarray, horizon: int, seasonality: int = 1, observed_mask: np.ndarray | None = None) -> np.ndarray:
        return self.generate(history, horizon, seasonality, observed_mask).prediction
