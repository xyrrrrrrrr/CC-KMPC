"""Two-stage and E2E training with compact best-validation checkpoints."""

import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from models import MeanModel, CovarianceHead, NumpyModel, NumpyCovariance


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def transitions(data):
    valid = data["valid"]
    return tuple(torch.from_numpy(a).double() for a in (
        data["states"][:, :-1][valid], data["controls"][valid], data["states"][:, 1:][valid]))


def batches(arrays, batch_size, generator=None):
    count = len(arrays[0])
    ids = torch.randperm(count, generator=generator) if generator is not None else torch.arange(count)
    for offset in range(0, count, batch_size):
        selected = ids[offset:offset+batch_size]
        yield tuple(a[selected] for a in arrays)


def initialize_operators(model, arrays):
    """Ridge initialization of the bias-free linear maps, before joint Adam."""
    with torch.no_grad():
        x, u, y = arrays
        z, following = model.lift(x), model.lift(y)
        effective = u*model.gains(x) if model.mode == "control-lifted" else u
        features = [z, effective]
        if model.mode == "bilinear":
            features.append((u.unsqueeze(-1)*z.unsqueeze(-2)).flatten(-2))
        design = torch.cat(features, dim=-1)
        ridge = 1e-5 * torch.eye(design.shape[-1], dtype=design.dtype)
        weights = torch.linalg.solve(design.T @ design + ridge, design.T @ following)
        model.A.weight.copy_(weights[:model.h].T)
        model.B.copy_(weights[model.h:model.h+model.m].T)
        if model.mode == "bilinear":
            model.Btilde.copy_(weights[model.h+model.m:].reshape(model.m, model.h, model.h).transpose(-1, -2))


def rollout_diagnostics(model, dataset, horizon=10):
    nm = NumpyModel(model)
    rows = []
    for episode in range(min(10, len(dataset["states"]))):
        good = np.flatnonzero(dataset["valid"][episode])
        if len(good) < horizon:
            continue
        z = nm.lift(dataset["states"][episode, 0])
        for k in range(horizon):
            z = nm.predict(z, dataset["controls"][episode, k])
            rows.append((z[:nm.n] - dataset["states"][episode, k+1]) ** 2)
    physical_rmse = float(np.sqrt(np.mean(rows))) if rows else 0.0
    points = dataset["states"][:, :-1][dataset["valid"]]
    phi = nm.lift(points[:2048])[..., nm.n:]
    norm = np.linalg.norm(phi, axis=-1)
    return dict(physical_10step_rmse=physical_rmse, latent_norm_mean=float(norm.mean()),
                latent_norm_p95=float(np.quantile(norm, 0.95)),
                latent_variance_mean=float(np.var(phi, axis=0).mean()))


def save_mean(path, model):
    torch.save(dict(specification=model.specification(), state=model.state_dict()), path)


def load_mean(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = MeanModel(**data["specification"]).double()
    model.load_state_dict(data["state"])
    return model


def train_mean(folder, n, m, h, mode, seed, training, validation, config):
    folder = Path(folder)
    if (folder/"mean.pt").exists():
        return load_mean(folder/"mean.pt")
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = MeanModel(n, m, h, mode, config["training"]["encoder_hidden"],
                      config["training"]["gate_bounds"]).double()
    train, val = transitions(training), transitions(validation)
    initialize_operators(model, train)
    generator = torch.Generator().manual_seed(seed+1234)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rates"][0])
    best, best_state, rows = float("inf"), None, []
    for epoch in range(config["prototype"]["epochs"][0]):
        start = perf_counter()
        total, count = 0.0, 0
        for x, u, y in batches(train, config["training"]["batch_size"], generator):
            optimizer.zero_grad(set_to_none=True)
            loss = model.mean_loss(x, u, y, config["training"]["lambda_l2"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite mean loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total += float(loss.detach())*len(x)
            count += len(x)
        with torch.no_grad():
            value = float(model.mean_loss(*val, config["training"]["lambda_l2"]))
        rows.append(dict(epoch=epoch+1, loss=total/count, validation_loss=value,
                         seconds=perf_counter()-start))
        if value < best:
            best, best_state = value, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    save_mean(folder/"mean.pt", model)
    write_json(folder/"mean_epochs.json", rows)
    write_json(folder/"mean_summary.json",
               dict(seed=seed, mode=mode, best_validation_loss=best,
                    parameters=sum(p.numel() for p in model.parameters()),
                    diagnostics=rollout_diagnostics(model, validation),
                    epoch_seconds_mean=float(np.mean([r["seconds"] for r in rows]))))
    return model


def frozen_cache(model, dataset):
    with torch.no_grad():
        x, u, y = transitions(dataset)
        z, next_z = model.lift(x), model.lift(y)
        predicted = model(z, u)
        residual = next_z-predicted
        jacobian = model.jacobian(predicted[..., :model.n])
    return z, u, residual, jacobian


def initialize_head(head, cache):
    z, u, residual, jacobian = cache
    with torch.no_grad():
        error = residual
        if head.kind == "JacBlock":
            off = residual[..., head.n:] - (jacobian @ residual[..., :head.n, None])[..., 0]
            error = torch.cat((residual[..., :head.n], off), dim=-1)
        variance = error.square().mean(0).clamp_min(1e-9)
        inverse_softplus = torch.log(torch.expm1(variance))
        head.net[-1].weight.zero_()
        if head.kind == "BB-Chol":
            head.net[-1].bias.zero_()
            head.net[-1].bias[head.tril_rows == head.tril_cols] = inverse_softplus
        else:
            head.net[-1].bias.copy_(inverse_softplus)


def train_head(folder, model, training, validation, config, kind):
    folder = Path(folder)
    target = folder/(kind+".pt")
    head = CovarianceHead(model, kind, config["training"]["covariance_hidden"],
                          config["training"]["variance_floors"]).double()
    if target.exists():
        head.load_state_dict(torch.load(target, map_location="cpu", weights_only=False))
        return head
    frozen_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    for p in model.parameters():
        p.requires_grad_(False)
    train, val = frozen_cache(model, training), frozen_cache(model, validation)
    initialize_head(head, train)
    optimizer = torch.optim.Adam(head.parameters(), lr=config["training"]["learning_rates"][1])
    generator = torch.Generator().manual_seed(1205)
    rows, best, state = [], float("inf"), None
    for epoch in range(config["prototype"]["epochs"][1]):
        start, total, count = perf_counter(), 0.0, 0
        for z, u, residual, jacobian in batches(train, config["training"]["batch_size"], generator):
            optimizer.zero_grad(set_to_none=True)
            loss = head.nll(residual, z, u, jacobian).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite covariance NLL")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
            optimizer.step()
            total += float(loss.detach())*len(z)
            count += len(z)
        with torch.no_grad():
            zv, uv, rv, jv = val
            value = float(head.nll(rv, zv, uv, jv).mean())
        rows.append(dict(epoch=epoch+1, nll=total/count, validation_nll=value,
                         seconds=perf_counter()-start))
        if value < best:
            best, state = value, copy.deepcopy(head.state_dict())
    head.load_state_dict(state)
    torch.save(head.state_dict(), target)
    write_json(folder/(kind+"_epochs.json"), rows)
    after_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    assert frozen_hash == after_hash
    write_json(folder/(kind+"_summary.json"),
               dict(best_validation_nll=best, stage1_sha256_before=frozen_hash,
                    stage1_sha256_after=after_hash, stage1_frozen=True,
                    parameters=sum(p.numel() for p in head.parameters()),
                    epoch_seconds_mean=float(np.mean([r["seconds"] for r in rows]))))
    return head


def train_e2e(folder, n, m, h, mode, seed, training, validation, config):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if (folder/"mean.pt").exists():
        model = load_mean(folder/"mean.pt")
        head = CovarianceHead(model).double()
        head.load_state_dict(torch.load(folder/"JacBlock.pt", map_location="cpu", weights_only=False))
        return model, head
    model = MeanModel(n, m, h, mode, config["training"]["encoder_hidden"],
                      config["training"]["gate_bounds"]).double()
    train, val = transitions(training), transitions(validation)
    initialize_operators(model, train)
    head = CovarianceHead(model, floors=config["training"]["variance_floors"]).double()
    initialize_head(head, frozen_cache(model, training))
    parameters = list(model.parameters())+list(head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=config["training"]["learning_rates"][0])
    generator = torch.Generator().manual_seed(seed+4321)
    rows, best, state = [], float("inf"), None

    def loss_on(x, u, y):
        z = model.lift(x)
        predicted = model(z, u)
        residual = model.lift(y)-predicted
        jac = model.jacobian(predicted[..., :n])
        return head.nll(residual, z, u, jac).mean() + config["training"]["lambda_l2"]*model.operator_penalty()

    epochs = sum(config["prototype"]["epochs"])
    initial_diagnostics = rollout_diagnostics(model, validation)
    for epoch in range(epochs):
        start, total, count, gradient = perf_counter(), 0.0, 0, 0.0
        for x, u, y in batches(train, config["training"]["batch_size"], generator):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on(x, u, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite E2E NLL")
            loss.backward()
            gradient = max(gradient, float(torch.nn.utils.clip_grad_norm_(parameters, 10.0)))
            optimizer.step()
            total += float(loss.detach())*len(x)
            count += len(x)
        with torch.no_grad():
            value = float(loss_on(*val))
        row = dict(epoch=epoch+1, nll=total/count, validation_nll=value,
                   gradient_norm_max=gradient, seconds=perf_counter()-start)
        if epoch % 5 == 0 or epoch == epochs-1:
            row.update(rollout_diagnostics(model, validation))
        rows.append(row)
        if value < best:
            best, state = value, (copy.deepcopy(model.state_dict()), copy.deepcopy(head.state_dict()))
    model.load_state_dict(state[0])
    head.load_state_dict(state[1])
    save_mean(folder/"mean.pt", model)
    torch.save(head.state_dict(), folder/"JacBlock.pt")
    write_json(folder/"e2e_epochs.json", rows)
    write_json(folder/"e2e_summary.json", dict(initial=initial_diagnostics,
               selected=rollout_diagnostics(model, validation), best_validation_nll=best,
               epoch_seconds_mean=float(np.mean([r["seconds"] for r in rows]))))
    return model, head


def load_head(folder, model, kind, config):
    head = CovarianceHead(model, kind, config["training"]["covariance_hidden"],
                          config["training"]["variance_floors"]).double()
    head.load_state_dict(torch.load(Path(folder)/(kind+".pt"), map_location="cpu", weights_only=False))
    return head


def train_task(root, system, mode, seed, config):
    torch.set_num_threads(config["runtime"]["training_num_threads"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    data = {}
    for split in ("train", "validation"):
        with np.load(Path(root)/"data"/(system+"_"+split+".npz")) as saved:
            data[split] = dict(saved)
    folder = Path(root)/"models"/system/mode/str(seed)
    cfg = config["systems"][system]
    model = train_mean(folder, cfg["n"], cfg["m"], cfg["lifted_dimension"], mode, seed,
                       data["train"], data["validation"], config)
    if seed in config["prototype"]["training_seeds"] and mode != "linear":
        for kind in ("JacBlock", "DiagCov", "BB-Chol"):
            train_head(folder, model, data["train"], data["validation"], config, kind)
        train_e2e(folder/"E2E", cfg["n"], cfg["m"], cfg["lifted_dimension"], mode, seed,
                   data["train"], data["validation"], config)
        with torch.no_grad():
            residual = frozen_cache(model, data["train"])[2].numpy()
            constant = residual.T @ residual / len(residual) + 1e-9*np.eye(model.h)
        np.savez_compressed(folder/"ConstCov.npz", covariance=constant)
    print("TRAINED", system, mode, seed, flush=True)
    return dict(system=system, mode=mode, seed=seed)
