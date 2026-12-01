"""Train the shared readout from source-only candidate caches."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .model import WEIGHTS
from .training_core import SOURCE_NAMES, export_portfolio, indices, make_torch_portfolio, objective, sha, statistics
from .training_data import load_records


@torch.inference_mode()
def evaluate(model, rows):
    """Equal-source validation on ground truth, never on teacher outputs."""
    grouped = {}
    for source in SOURCE_NAMES:
        selected = [row for row in rows if row["source"] == source]
        if not selected:
            raise ValueError("Missing validation source: " + source)
        values = []
        for start in range(0, len(selected), 32):
            chunk = selected[start:start + 32]
            _, points, _, _ = statistics(model, chunk)
            points = points.numpy()
            for k, row in enumerate(chunk):
                mask = row["target_mask"]
                error = points[k, :len(mask)][mask].astype(float) - row["target"][mask].astype(float)
                values.append(float(np.log(np.abs(error).mean() + .05) - np.log(row["reference_error"] + .05)))
        grouped[source] = float(np.mean(values))
    return {"selection_score": float(np.mean(list(grouped.values()))), "by_source": grouped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path, default=WEIGHTS / "initial_readout.pt")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=6121)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--teacher-weight", type=float, choices=(0., .7), default=.7)
    args = parser.parse_args()
    if args.output.exists() or args.steps < 1 or args.validate_every < 1:
        parser.error("Use a new output directory and positive step counts")
    if args.train.resolve() == args.validation.resolve():
        parser.error("Training and validation must use separate source splits")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train = load_records(args.train, require_teacher=bool(args.teacher_weight))
    validation = load_records(args.validation)
    if any(r["source"] not in SOURCE_NAMES and not r["source"].startswith("synthetic_") for r in train):
        raise ValueError("Unknown training source; see SOURCE_NAMES and docs/TRAINING.md")
    if any(r["source"] not in SOURCE_NAMES for r in validation):
        raise ValueError("Validation uses the eleven real sources only")
    pools = {name: np.array([i for i, r in enumerate(train) if r["source"] == name]) for name in SOURCE_NAMES}
    pools["synthetic"] = np.array([i for i, r in enumerate(train) if r["source"].startswith("synthetic_")])
    if any(len(pool) == 0 for pool in pools.values()):
        raise ValueError("Training requires all eleven real sources and a synthetic pool")
    model = make_torch_portfolio(args.initial)
    best = evaluate(model, validation)
    initial_score = best["selection_score"]
    best_state, best_step = copy.deepcopy(model.state_dict()), 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    rng, sequence, history = np.random.default_rng(args.seed), hashlib.sha256(), []
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        draw = indices(rng, pools)
        sequence.update(draw.astype("<i8").tobytes())
        minibatch = [train[int(i)] for i in draw]
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, minibatch, args.teacher_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Missing or nonfinite readout gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.validate_every == 0 or step == args.steps:
            score = evaluate(model, validation)
            history.append({"step": step, "loss": float(loss.detach()), **score})
            if score["selection_score"] < best["selection_score"]:
                best, best_state, best_step = score, copy.deepcopy(model.state_dict()), step
            print(f"step={step} validation={score['selection_score']:.8f} best_step={best_step}", flush=True)
    info = dict(seed=args.seed, steps=args.steps, best_step=best_step, teacher_weight=args.teacher_weight,
                initial_validation=initial_score, best_validation=best, train_windows=len(train),
                validation_windows=len(validation), parameters=2430, minibatch_indices_sha256=sequence.hexdigest(),
                input_sha256={"train": sha(args.train), "validation": sha(args.validation), "initial": sha(args.initial)},
                training_seconds=time.perf_counter() - started, arm="user_source_training",
                data_policy="User-supplied source splits; source identity/content must be checked by the caller",
                original_paper_checkpoint=False)
    model.load_state_dict(best_state)
    torch.save({"model_kind": "ExpertPortfolioV18", "model_config": {"expert_config": model.expert_config},
                "model_state": best_state, "training_metadata": info}, args.output / "best.pt")
    export_portfolio(model, args.output / "numpy", info)
    (args.output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
