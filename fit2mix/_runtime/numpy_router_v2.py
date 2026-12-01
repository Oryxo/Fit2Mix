"""Data-only, hash-checked NumPy inference for the second-generation tiny gates.

Hashes detect corruption and runtime drift, not maliciously re-signed artifacts.
The model JSON contains no executable objects. One instance is not reentrant.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from .state_bank import FEATURE_NAMES

FORMAT = "tinycycle_fm.numpy_router"
FORMAT_VERSION = 2
BASE_WEIGHTS = ("network.0.weight", "network.0.bias", "network.2.weight", "log_prior_strength")
RELATIVE_MODELS = {"BalancedCycleRouter", "LeadCycleRouter", "PhaseCycleRouter"}
MODEL_BANKS = {
    "BalancedCycleRouter": {"fixed", "adaptive", "adaptive_fast", "residual"},
    "LeadCycleRouter": {"fixed", "adaptive", "adaptive_fast", "residual"},
    "EvidenceCycleRouter": {"evidence"},
    "PhaseCycleRouter": {"phase"},
    "PhaseEvidenceCycleRouter": {"phase_evidence"},
}
BANK_CLASSES = {
    "fixed": ("state_bank", "CycleStateBank"),
    "adaptive": ("cycle_adaptive", "AdaptiveCycleStateBank"),
    "adaptive_fast": ("cycle_adaptive_fast", "FastAdaptiveCycleStateBank"),
    "residual": ("cycle_residual", "ResidualCycleStateBank"),
    "evidence": ("evidence_bank", "EvidenceCycleStateBank"),
    "phase": ("cycle_phase_residual", "PhaseResidualCycleStateBank"),
    "phase_evidence": ("phase_evidence_bank", "PhaseEvidenceCycleStateBank"),
}
KNOTS = np.array([.125, .375, .625, .875])
LEAD_FEATURE_NAMES = ["lead_fraction", "log_lead", "log_lead_over_period"]
TOP_KEYS = {"format", "format_version", "dtype", "model_kind", "model_config", "feature_names",
            "parameter_count", "context_coefficients_upper_bound", "states_upper_bound", "weights",
            "derived_constants", "runtime_sha256", "provenance", "payload_sha256"}


def canonical_sha256(payload: dict) -> str:
    """Hash all fields except the hash itself, using canonical JSON bytes."""
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array, dtype="<f4").tobytes(order="C")).hexdigest()


def runtime_files(bank_kind: str, bank_config: dict) -> tuple[str, ...]:
    files = {"__init__.py", "numpy_router_v2.py", "state_bank.py"}
    if bank_kind == "fixed":
        return tuple(sorted(files))
    files.add("cycle_adaptive.py")
    if bank_kind == "adaptive":
        return tuple(sorted(files))
    files.add("cycle_adaptive_fast.py")
    inner = bank_config.get("inner_kind", "adaptive_fast") if bank_kind == "evidence" else bank_kind
    if inner in {"residual", "phase", "phase_evidence"}:
        files.add("cycle_residual.py")
    if inner in {"phase", "phase_evidence"}:
        files.add("cycle_phase_residual.py")
    if bank_kind in {"evidence", "phase_evidence"}:
        files.add("evidence_bank.py")
    if bank_kind == "phase_evidence":
        files.add("phase_evidence_bank.py")
    return tuple(sorted(files))


def runtime_hashes(bank_kind: str, bank_config: dict) -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in runtime_files(bank_kind, bank_config)}


def bank_counts(bank) -> tuple[int, int]:
    # Evidence wrappers deliberately do not expose max_states directly.
    states = bank.total_states_upper_bound if hasattr(bank, "total_states_upper_bound") else bank.max_states
    # The legacy fixed bank optionally fits order-4 and order-8 cycle ARs,
    # although it predates the explicit coefficient-accounting property.
    legacy = bank.max_periods * (4 + 8) if getattr(bank, "include_context_ar", False) else 0
    return int(getattr(bank, "context_coefficients_upper_bound", legacy)), int(states)


def _lead_features(features, horizon):
    # Exact float32 write order of LeadCycleRouter, with no Torch import.
    base = np.asarray(features)
    result = np.zeros((4, len(base), 26), dtype=np.float32)
    result[:, :, :23] = base
    periods = np.maximum(np.expm1(base[:, 4] * np.log(2049.)), 1.)
    for i, knot in enumerate(KNOTS):
        lead = max(1., knot * horizon)
        result[i, :, 23] = knot
        result[i, :, 24] = np.log1p(lead) / np.log(2049.)
        result[i, :, 25] = np.log1p(lead / periods) / np.log(2049.)
    return result


def _interpolation(horizon):
    leads = (np.arange(horizon) + .5) / horizon
    return np.stack([np.interp(leads, KNOTS, np.eye(4)[:, i]) for i in range(4)], axis=1)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON literal: {value}")


class NumpyRouterV2:
    """Frozen global gate with context-only states; predict(history, H, seasonality)."""

    def __init__(self, payload: dict) -> None:
        if not isinstance(payload, dict) or set(payload) != TOP_KEYS:
            raise ValueError("Unexpected or missing model JSON fields")
        if (payload["format"] != FORMAT or type(payload["format_version"]) is not int
                or payload["format_version"] != FORMAT_VERSION or payload["dtype"] != "float32"):
            raise ValueError("Unsupported model format, version or dtype")
        try:
            digest = canonical_sha256(payload)
        except (TypeError, ValueError) as error:
            raise ValueError("Payload is not finite JSON data") from error
        if payload["payload_sha256"] != digest:
            raise ValueError("Model payload SHA256 mismatch")
        self.model_kind = payload["model_kind"]
        if self.model_kind not in MODEL_BANKS:
            raise ValueError("Unknown model kind")
        config = payload["model_config"]
        if not isinstance(config, dict) or set(config) != {"hidden", "bank_kind", "bank_config"}:
            raise ValueError("Invalid model_config fields")
        self.hidden = config["hidden"]
        if type(self.hidden) is not int or self.hidden < 1:
            raise ValueError("hidden must be a positive integer")
        self.bank_kind = config["bank_kind"]
        self.bank_config = config["bank_config"]
        if self.bank_kind not in MODEL_BANKS[self.model_kind] or not isinstance(self.bank_config, dict):
            raise ValueError("Incompatible model and bank configuration")
        expected_runtime = runtime_hashes(self.bank_kind, self.bank_config)
        if payload["runtime_sha256"] != expected_runtime:
            raise ValueError("NumPy runtime source SHA256 mismatch; use the exported runtime version")
        lead = self.model_kind == "LeadCycleRouter"
        feature_names = list(FEATURE_NAMES) + (LEAD_FEATURE_NAMES if lead else [])
        if payload["feature_names"] != feature_names:
            raise ValueError("Feature schema mismatch")
        self.has_relative = self.model_kind in RELATIVE_MODELS
        names = BASE_WEIGHTS + (("relative_log_strength",) if self.has_relative else ())
        shapes = {"network.0.weight": (self.hidden, len(feature_names)),
                  "network.0.bias": (self.hidden,), "network.2.weight": (1, self.hidden),
                  "log_prior_strength": (), "relative_log_strength": ()}
        raw = payload["weights"]
        if not isinstance(raw, dict) or set(raw) != set(names):
            raise ValueError("Unexpected parameter array names")
        arrays = {}
        for name in names:
            item = raw[name]
            if not isinstance(item, dict) or set(item) != {"shape", "dtype", "values", "sha256"}:
                raise ValueError(f"Invalid array record: {name}")
            uncast = np.asarray(item["values"])
            if uncast.dtype.kind not in "ifu" or item["dtype"] != "float32":
                raise ValueError(f"Non-numeric weight or unsupported dtype: {name}")
            value = np.asarray(uncast, dtype=np.float32)
            if (value.shape != shapes[name] or item["shape"] != list(shapes[name])
                    or not np.isfinite(value).all() or item["sha256"] != array_sha256(value)):
                raise ValueError(f"Invalid shape, value or SHA256 for {name}")
            value.setflags(write=False)
            arrays[name] = value
        self.parameter_count = sum(value.size for value in arrays.values())
        if type(payload["parameter_count"]) is not int or payload["parameter_count"] != self.parameter_count:
            raise ValueError("Parameter count differs from stored arrays")
        constants = payload["derived_constants"]
        if not isinstance(constants, dict) or set(constants) != ({"relative_strength"} if self.has_relative else set()):
            raise ValueError("Invalid derived constant fields")
        if self.has_relative:
            # Torch softplus rounded to float32 is exported once for exact parity.
            # It is deterministic from one parameter, not an extra trained value.
            value = constants["relative_strength"]
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError("Invalid relative strength")
            x = float(arrays["relative_log_strength"])
            expected = float(np.float32(x if x > 20 else np.logaddexp(0., x)))
            if not np.isclose(value, expected, rtol=3e-7, atol=float(np.nextafter(np.float32(0), np.float32(1)))):
                raise ValueError("Derived softplus is inconsistent with its parameter")
            self.relative_strength = float(value)
        module, class_name = BANK_CLASSES[self.bank_kind]
        try:
            self.bank = getattr(importlib.import_module(f".{module}", __package__), class_name)(**self.bank_config)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid state-bank config") from error
        self.context_coefficients_upper_bound, self.states_upper_bound = bank_counts(self.bank)
        for name in ("context_coefficients_upper_bound", "states_upper_bound"):
            if type(payload[name]) is not int or payload[name] != getattr(self, name):
                raise ValueError(f"Incorrect independent count: {name}")
        self.w1, self.b1 = arrays["network.0.weight"], arrays["network.0.bias"]
        self.w2 = arrays["network.2.weight"][0]
        clipped = np.clip(arrays["log_prior_strength"], np.float32(-4.6), np.float32(2.3))
        self.prior_strength = np.exp(float(clipped))
        self.provenance = payload["provenance"]
        if not isinstance(self.provenance, dict):
            raise ValueError("Invalid provenance")

    @classmethod
    def load(cls, path: str | Path) -> "NumpyRouterV2":
        with Path(path).open(encoding="utf-8") as source:
            return cls(json.load(source, object_pairs_hook=_unique_object, parse_constant=_reject_constant))

    def _weights(self, features, prior):
        features = np.clip(features, -10, 10)
        hidden = np.tanh(np.einsum("sf,df->sd", features, self.w1, optimize=False) + self.b1)
        adjustment = 3 * np.tanh(np.einsum("sd,d->s", hidden, self.w2, optimize=False))
        scores = self.prior_strength * np.log(np.maximum(prior, 1e-12)) + adjustment
        if self.has_relative:
            errors = np.maximum(features[:, 0], 0)
            relative_log = -np.log((errors + .05) / (errors.min() + .05))
            scores = scores + self.relative_strength * relative_log
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    def predict(self, history, horizon: int, seasonality: int = 1) -> np.ndarray:
        for name, value in (("horizon", horizon), ("seasonality", seasonality)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        history = np.asarray(history)
        if history.ndim != 1 or history.dtype.kind not in "ifu":
            raise ValueError("history must be a one-dimensional real numeric array")
        out = self.bank.generate(history, int(horizon), int(seasonality))
        if self.model_kind == "LeadCycleRouter":
            knots = np.stack([self._weights(features, out.weights)
                              for features in _lead_features(out.features, horizon)])
            weights = np.einsum("hk,ks->hs", _interpolation(horizon), knots, optimize=False)
            result = np.einsum("hs,hs->h", out.states, weights, optimize=False).astype(np.float32)
        else:
            result = np.einsum("hs,s->h", out.states, self._weights(out.features, out.weights),
                               optimize=False).astype(np.float32)
        if result.shape != (horizon,) or not np.isfinite(result).all():
            raise ValueError("Nonfinite forecast; input magnitude exceeds the supported numeric range")
        return result

    predict_numpy = predict


__all__ = ["NumpyRouterV2"]
