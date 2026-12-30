"""Calibrate three covariance heads on the archived, frozen Det-L2 models."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from data import HORIZON, SIZES, SYSTEMS
from stage1 import MODES, SEEDS, configure, load_model, model_path, trajectories, transitions
from stage2 import encode_data, fit_head, head_path


HEADS = ("Const-Cov", "BlackBox-LRD", "JacBlock-Diag")


def representation_path(source, system, mode, seed):
    return model_path(source, system, mode, "A", f"Det-L2_{seed}")


def fit_case(args, system, mode, device):
    train = trajectories(args.source, system, "train", device)
    validation = trajectories(args.source, system, "val", device)
    assert (len(train[0]), len(validation[0])) == SIZES[system][:2]
    assert train[1].shape[1] == validation[1].shape[1] == HORIZON
    val_flat = transitions(validation)
    for seed in SEEDS:
        model_dir = representation_path(args.source, system, mode, seed)
        weights = model_dir / "model.pt"
        origin = sha256(weights.read_bytes()).hexdigest()
        model = load_model(model_dir, system, mode, device)
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
        assert not any(module.training for module in model.modules())
        order = np.random.default_rng(np.random.SeedSequence([2026120309, seed])).permutation(len(train[0]))
        order = torch.as_tensor(order, device=device)
        train_encoded = encode_data(model, transitions(tuple(a[order] for a in train)), args.batch)
        val_encoded = encode_data(model, val_flat, args.batch)
        for name in HEADS:
            saved = head_path(args.output, system, mode, name, seed)
            result = fit_head(saved, name, 1.0, seed, model, train_encoded, val_encoded, validation, args)
            assert result["stage1_max_change"] == 0
            assert result["transitions"] == SIZES[system][0] * HORIZON
            assert not any(module.training for module in model.modules())
        assert sha256(weights.read_bytes()).hexdigest() == origin
        print(f"{system}/{mode}/{seed} Det-L2 SHA256 {origin}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--epochs-stage2", type=int, default=80)
    args = parser.parse_args()
    args.smoke = False
    assert args.source.resolve() != args.output.resolve(), "Use a separate output directory"
    device = configure(args)
    systems = SYSTEMS if args.system == "both" else (args.system,)
    modes = MODES if args.mode == "both" else (args.mode,)
    for system, mode in product(systems, modes):
        fit_case(args, system, mode, device)


if __name__ == "__main__":
    main()
