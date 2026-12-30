"""Fit the rank-three physical covariance ablation on frozen Franka means."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from model import JacobianBlockCovHead
from run_benchmark import digest
from stage1 import EarlyStopping, MODES, load_model, measure, optimizer_for, trajectories, transitions, write_json
from stage2 import batch_loss, encode_data, evaluate, initialize_head, val_loss

from experiments.route1_heteroscedastic.control import model_record
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS
from experiments.route1_heteroscedastic.train import REPRESENTATION


RANK3 = "JacBlock-LRD-q3"


def head_dir(output: Path, mode: str, seed: int) -> Path:
    return output / "rank3" / mode / str(seed)


def fit(root: Path, output: Path, mode: str, device: torch.device) -> None:
    system, batch = "franka", 8192
    train, validation = [trajectories(root, system, split, device, BACKGROUNDS[0])
                         for split in ("train", "val")]
    for row in model_record(root, system, mode)["rows"]:
        seed = row["seed"]
        dest = head_dir(output, mode, seed)
        if (dest / "metrics.json").exists():
            assert digest(dest / "head.pt") == json.loads((dest / "metrics.json").read_text())["sha256"]
            continue
        weights = Path(row["stage1"])
        assert digest(weights) == row["stage1_sha256"]
        model = load_model(weights.parent, system, mode, device).eval().requires_grad_(False)
        frozen = [p.clone() for p in model.parameters()]
        indices = np.random.default_rng(np.random.SeedSequence([2026120309, seed])).permutation(len(train[0]))
        indices = torch.as_tensor(indices, device=device)
        data = encode_data(model, transitions(tuple(a[indices] for a in train)), batch)
        val = encode_data(model, transitions(validation), batch)
        torch.manual_seed(seed + 1000)
        head = JacobianBlockCovHead(model, "lowrank_diag", rank_x=3).to(device)
        initialize_head(head, model, data)
        optimizer = optimizer_for(head.parameters(), device)
        stop = EarlyStopping(optimizer, 10)
        epochs = []
        started = perf_counter()
        for epoch in range(1, 81):
            head.train()
            total = torch.zeros((), device=device)
            for batch_ids in torch.randperm(len(data[0]), device=device).split(batch):
                loss = batch_loss(RANK3, head, model, tuple(a[batch_ids] for a in data), None)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch_ids)
            head.eval()
            loss_val = val_loss(RANK3, head, model, val, batch)
            loss_train = float(total / len(data[0]))
            if not np.isfinite([loss_val, loss_train]).all():
                raise FloatingPointError(f"{mode}/{seed} rank-three loss at epoch {epoch}")
            epochs.append(dict(epoch=epoch, train_loss=loss_train, val_loss=loss_val))
            if stop.step(loss_val, epoch, head):
                break
        stop.restore(head)
        assert all(p.grad is None and torch.equal(p, old) for p, old in zip(model.parameters(), frozen))
        assert digest(weights) == row["stage1_sha256"]
        dest.mkdir(parents=True, exist_ok=True)
        torch.save(head.state_dict(), dest / "head.pt")
        result = dict(
            seed=seed, rank=3, parameters=sum(p.numel() for p in head.parameters()),
            train=evaluate(RANK3, head, model, data, batch), val=evaluate(RANK3, head, model, val, batch),
            mse=measure(model, validation, REPRESENTATION, encoder_metrics=False),
            stage1_max_change=0., stage1_sha256=row["stage1_sha256"], sha256=digest(dest / "head.pt"),
            epochs=epoch, best_epoch=stop.epoch, seconds=perf_counter()-started,
        )
        write_json(dest / "epochs.json", epochs)
        write_json(dest / "metrics.json", result)
        print(f"{mode} seed {seed} epoch {epoch} best {stop.epoch} val NLL {result['val']['nll']:.5f}", flush=True)


def load(output: Path, model, mode: str, seed: int) -> JacobianBlockCovHead:
    path = head_dir(output, mode, seed) / "head.pt"
    head = JacobianBlockCovHead(model, "lowrank_diag", rank_x=3).double()
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return head.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.set_device(device)
    fit(args.root, args.output, args.mode, device)


if __name__ == "__main__":
    main()
