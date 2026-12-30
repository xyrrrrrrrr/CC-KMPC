"""Retrain Det-L2 and fit four heads on identical, frozen lifted residuals."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from data import HORIZON, SIZES, SYSTEMS
from stage1 import MODES, SEEDS, common_args, configure, fit, load_model, measure, model_path, trajectories, transitions, write_json
from stage2 import encode_data, fit_head, head_path
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS


HEADS = ("Const-Cov", "BlackBox-LRD", "JacBlock-Diag", "JacBlock-LRD")
REPRESENTATION = "Det-L2"


def stage1_path(root: Path, system: str, mode: str, seed: int) -> Path:
    return model_path(root, system, mode, "A", f"{REPRESENTATION}_{seed}")


def fit_case(args, system: str, mode: str, device: torch.device) -> None:
    root = args.output
    train, val = [trajectories(root, system, split, device, BACKGROUNDS[0]) for split in ("train", "val")]
    if not args.smoke:
        assert (len(train[0]), len(val[0])) == SIZES[system][:2]
    assert train[1].shape[1] == val[1].shape[1] == HORIZON
    tests = {str(sigma): trajectories(root, system, "test", device, sigma) for sigma in BACKGROUNDS}
    selection = model_path(args.prior, system, mode, "A", "selection.json")
    l2 = json.loads(selection.read_text(encoding="utf-8"))["l2"]
    manifest = []
    for seed in SEEDS[:1] if args.smoke else SEEDS:
        path = stage1_path(root, system, mode, seed)
        stage1 = fit(path, system, mode, REPRESENTATION, seed, 0., 0., l2, train, val, args)
        weights = path / "model.pt"
        original = sha256(weights.read_bytes()).hexdigest()
        model = load_model(path, system, mode, device)
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        test = {sigma: measure(model, dataset, REPRESENTATION, encoder_metrics=False)
                for sigma, dataset in tests.items()}
        write_json(path / "test.json", test)
        # Keep Stage II initialization from the same shuffled trajectory order for all heads.
        indices = np.random.default_rng(np.random.SeedSequence([2026120309, seed])).permutation(len(train[0]))
        indices = torch.as_tensor(indices, device=device)
        train_enc = encode_data(model, transitions(tuple(a[indices] for a in train)), args.batch)
        val_enc = encode_data(model, transitions(val), args.batch)
        results = {}
        for name in HEADS:
            head_dir = head_path(root, system, mode, name, seed)
            stats = fit_head(head_dir, name, 1., seed, model, train_enc, val_enc, val, args)
            assert stats["stage1_max_change"] == 0. and stats["transitions"] == len(train[0]) * HORIZON
            results[name] = str(head_dir / "head.pt")
        assert sha256(weights.read_bytes()).hexdigest() == original
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        manifest.append(dict(
            seed=seed, l2=l2, val=stage1["val"], tests=test, stage1=str(weights), stage1_sha256=original,
            heads={name: dict(path=filename, sha256=sha256(Path(filename).read_bytes()).hexdigest())
                   for name, filename in results.items()},
        ))
    chosen = min(manifest, key=lambda row: (row["val"]["mse_10"], row["val"]["mse_1"], row["seed"]))
    write_json(root / "models" / f"{system}_{mode}.json", dict(
        system=system, mode=mode, selected_seed=chosen["seed"], selection_source=str(selection), rows=manifest
    ))
    print(f"{system}/{mode} selected validation seed {chosen['seed']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--epochs-stage1", type=int, default=64)
    parser.add_argument("--epochs-stage2", type=int, default=80)
    args = parser.parse_args()
    if args.prior.resolve() == args.output.resolve():
        parser.error("Route 1 requires a separate output directory")
    device = configure(args)
    if args.smoke:
        args.epochs_stage1 = args.epochs_stage2 = 2
    modes = MODES if args.mode == "both" else (args.mode,)
    for mode in modes:
        fit_case(args, args.system, mode, device)


if __name__ == "__main__":
    main()
