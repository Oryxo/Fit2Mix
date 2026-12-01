"""Export a trusted local second-generation checkpoint as verified NumPy JSON.

Only export uses Torch and trusted checkpoint deserialization. Prediction loads
data-only JSON and the source-hash-matched NumPy state bank.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .numpy_router_v2 import (BASE_WEIGHTS, FORMAT, FORMAT_VERSION, LEAD_FEATURE_NAMES,
                              MODEL_BANKS, RELATIVE_MODELS, NumpyRouterV2, array_sha256,
                              bank_counts, canonical_sha256, runtime_hashes)
from .state_bank import FEATURE_NAMES

MODEL_MODULES = {"BalancedCycleRouter": "balanced_router", "LeadCycleRouter": "lead_router",
                 "EvidenceCycleRouter": "evidence_router", "PhaseCycleRouter": "phase_router",
                 "PhaseEvidenceCycleRouter": "phase_evidence_router"}


def load_trusted_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_kind") not in MODEL_MODULES:
        raise ValueError("Unsupported second-generation checkpoint")
    kind = checkpoint["model_kind"]
    config = checkpoint.get("model_config")
    if not isinstance(config, dict) or set(config) != {"hidden", "bank_kind", "bank_config"}:
        raise ValueError("Checkpoint needs an explicit complete model_config")
    if config["bank_kind"] not in MODEL_BANKS[kind]:
        raise ValueError("Model kind and bank kind disagree")
    module = importlib.import_module(f".{MODEL_MODULES[kind]}", __package__)
    model = getattr(module, kind)(**config)
    state = checkpoint.get("model_state", {})
    if not isinstance(state, dict) or any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32
                                          for v in state.values()):
        raise ValueError("Checkpoint gate must contain float32 tensors only")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint


def export_router_v2(checkpoint_path: str | Path, output_path: str | Path) -> dict:
    """Export exactly the recorded model, without bank or gate overrides.

Do not pass untrusted .pt files: the training checkpoint contains pickle data.
The resulting JSON needs only NumPy and matching source files to run.
"""
    checkpoint_path, output_path = Path(checkpoint_path), Path(output_path)
    if checkpoint_path.resolve() == output_path.resolve() or output_path.exists():
        raise ValueError("Output must be new and must differ from the checkpoint")
    before = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    model, checkpoint = load_trusted_checkpoint(checkpoint_path)
    kind = checkpoint["model_kind"]
    config = {"hidden": model.hidden, "bank_kind": model.bank_kind, "bank_config": model.bank_config}
    names = BASE_WEIGHTS + (("relative_log_strength",) if kind in RELATIVE_MODELS else ())
    state = model.state_dict()
    if set(state) != set(names):
        raise ValueError("Unexpected gate parameters")
    weights = {}
    for name in names:
        array = state[name].detach().cpu().numpy()
        weights[name] = {"shape": list(array.shape), "dtype": "float32", "values": array.tolist(),
                         "sha256": array_sha256(array)}
    derived = {}
    if kind in RELATIVE_MODELS:
        derived["relative_strength"] = float(torch.nn.functional.softplus(model.relative_log_strength.detach()))
    coefficients, states = bank_counts(model.bank)
    payload = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "dtype": "float32",
        "model_kind": kind, "model_config": config,
        "feature_names": list(FEATURE_NAMES) + (LEAD_FEATURE_NAMES if kind == "LeadCycleRouter" else []),
        "parameter_count": sum(array.numel() for array in state.values()),
        "context_coefficients_upper_bound": coefficients, "states_upper_bound": states,
        "weights": weights, "derived_constants": derived,
        "runtime_sha256": runtime_hashes(model.bank_kind, model.bank_config),
        "provenance": {"checkpoint_sha256": before, "source_model_config": checkpoint["model_config"],
                       "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "numpy_version": np.__version__, "torch_version_at_export": str(torch.__version__),
                       "source_model_sha256": hashlib.sha256(Path(importlib.import_module(
                           f".{MODEL_MODULES[kind]}", __package__).__file__).read_bytes()).hexdigest(),
                       "bank_override": False},
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    NumpyRouterV2(payload)
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != before:
        raise RuntimeError("Checkpoint changed during export")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = export_router_v2(args.checkpoint, args.output)
    print(json.dumps({"output": str(args.output), "model_kind": payload["model_kind"],
                      "parameter_count": payload["parameter_count"],
                      "payload_sha256": payload["payload_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
