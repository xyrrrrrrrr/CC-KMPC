"""Use the existing horizon-five CC-KMPC with all Route 1 covariance heads."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are
import torch

from cc_controller import ChanceConstrainedKMPC, directional_margin, propagate
from diagnose_gate import jacobians
from model import JacobianBlockCovHead, ProbKoopmanStage1
from run_benchmark import digest
from run_closed_loop import EPS_Q, spectral_radius
from scenarios import Scenario, franka_scenario, pendulum_scenario
from stage1 import MODES, SEEDS, load_model, write_json
from stage2 import load_head

from experiments.rep_verification.data import SYSTEMS, coordinate_maps, pendulum_step
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda
from experiments.route1_heteroscedastic.train import HEADS


DETERMINISTIC = "Det-MPC"
SHIFTS = ("Const-Cov+Shift", "JacBlock-LRD+Shift")
SCENARIOS = ("1A", "1B", "eight-2A", "eight-2B", "star-2A", "star-2B")


def covariance(
    model: ProbKoopmanStage1,
    head: torch.Tensor | torch.nn.Module,
    z: torch.Tensor,
    u: torch.Tensor,
    predicted: torch.Tensor,
    extra_variance: float = 0.,
) -> torch.Tensor:
    """Use the same physical isotropic variance increment for every head.

    With a lift tangent L = [I; J_phi], the increment in full coordinates is
    delta * L @ L.T. The analytic JacBlock update is algebraically identical.
    """
    n, h = model.n, model.h
    if isinstance(head, JacobianBlockCovHead):
        sx, diagonal, jacobian = head.components(model, z, u, predicted)
        if extra_variance:
            sx = sx + extra_variance * torch.eye(n, dtype=z.dtype, device=z.device)
        return head.assemble(sx, diagonal, jacobian)
    result = head.expand(*z.shape[:-1], h, h) if isinstance(head, torch.Tensor) else head(z, u)
    if extra_variance:
        jacobian = model.encoder_mean_jacobian(predicted[..., :n])
        identity = torch.eye(n, dtype=z.dtype, device=z.device).expand(*z.shape[:-1], n, n)
        tangent = torch.cat((identity, jacobian), dim=-2)
        result = result + extra_variance * (tangent @ tangent.transpose(-2, -1))
    return result


def extra_variance(method: str, sigma: float) -> float:
    if method not in SHIFTS:
        return 0.
    if sigma <= BACKGROUNDS[0]:
        raise ValueError(f"{method} requires an increased background standard deviation")
    return sigma**2 - BACKGROUNDS[0]**2


class Route1KMPC(ChanceConstrainedKMPC):
    """Retain the Clarabel QP and apply the Route 1 covariance to its wall margins."""

    def __init__(self, *args, variance_increment: float = 0., **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.variance_increment = variance_increment

    def tighten(self, prior, following, warm, coupling, gate):
        process = covariance(self.model, self.head, prior, warm, following, self.variance_increment).numpy()
        transition = self.model.predictor_state_jacobian(prior, warm, gate).numpy() + coupling @ self.K_anc
        physical = propagate(transition, process)[:, :self.n, :self.n]
        return directional_margin(self.Gamma, physical, self.kappa), physical


@dataclass
class Case:
    system: str
    mode: str
    seed: int
    model: ProbKoopmanStage1
    heads: dict
    q: np.ndarray
    r: np.ndarray
    p: np.ndarray
    k: np.ndarray

    def controller(self, scenario: Scenario, method: str, sigma: float, kappa: float) -> Route1KMPC:
        n, m, h = self.model.n, self.model.m, self.model.h
        ancillary = np.zeros((m, h))
        ancillary[:, :n] = self.k
        return Route1KMPC(
            self.model, self.heads.get(method.split("+", 1)[0]), self.q, self.r, self.p, ancillary,
            scenario.Gamma, scenario.gamma, kappa=kappa, variance_increment=extra_variance(method, sigma),
        )

    def static(self, x: np.ndarray, reference: np.ndarray) -> np.ndarray:
        gain = self.model.gain(torch.from_numpy(x)).numpy() if self.mode == "control-lifted" else 1.
        return np.clip((self.k @ (x - reference)) / gain, -1., 1.)


def make_scenarios(references: Path, previous_walls: Path) -> dict[str, Scenario]:
    """Regenerate the same scenarios and verify geometry against the previous run."""
    velocity = json.loads((previous_walls / "braking_preflight.json").read_text())["velocity"]
    available = {name: pendulum_scenario(name, velocity) for name in SCENARIOS[:2]}
    panda = DisturbedPanda()
    try:
        with np.load(references) as stored:
            for name in SCENARIOS[2:]:
                task, wall = name.split("-")
                inputs = [stored[f"{task}_{key}"] for key in ("references", "targets", "ik_positions")]
                available[name] = franka_scenario(task, wall, *inputs, panda)
    finally:
        panda.close()
    verified = json.loads((previous_walls / "scenarios.json").read_text(encoding="utf-8"))
    for name, scenario in available.items():
        for field in ("Gamma_x", "gamma_x", "physical_Gamma_x", "physical_gamma_x", "initial_normalized", "steps"):
            np.testing.assert_allclose(scenario.detail[field], verified[name][field], rtol=0., atol=2e-12)
    return available


def model_record(root: Path, system: str, mode: str) -> dict:
    return json.loads((root / "models" / f"{system}_{mode}.json").read_text(encoding="utf-8"))


def archived_model(row: dict, system: str, mode: str) -> ProbKoopmanStage1:
    path = Path(row["stage1"])
    assert digest(path) == row["stage1_sha256"], path
    return load_model(path.parent, system, mode, torch.device("cpu")).double()


def archived_heads(root: Path, row: dict, system: str, mode: str, model: ProbKoopmanStage1) -> dict:
    for file in row["heads"].values():
        assert digest(file["path"]) == file["sha256"], file["path"]
    return {head: load_head(root, system, mode, head, row["seed"], model) for head in HEADS}


@torch.no_grad()
def fit_terminal(
    system: str, model: ProbKoopmanStage1, old: dict, scenario: Scenario, panda: DisturbedPanda
) -> dict:
    """Solve the previous physical DARE formula on the new Det-L2 linearization."""
    point, q, r = (np.asarray(old[name]) for name in ("reference_norm", "Q_n", "R_n"))
    n, m, h = model.n, model.m, model.h
    x, zero = torch.from_numpy(point), torch.zeros(m, dtype=torch.float64)
    z = model.lift(x)
    tangent = np.vstack((np.eye(n), model.encoder_mean_jacobian(x).numpy()))
    ax = (model.predictor_state_jacobian(z, zero).numpy() @ tangent)[:n]
    bx = model.coupling(z).numpy()[:n]
    gain = model.gain(x).numpy() if model.mode == "control-lifted" else np.ones(m)
    r_ref = r / np.outer(gain, gain)
    q_dare = q + (EPS_Q if system == "franka" else 0.) * np.eye(n)
    px = solve_discrete_are(ax, bx, q_dare, r_ref)
    k = -np.linalg.solve(r_ref + bx.T @ px @ bx, bx.T @ px @ ax)
    p = np.zeros((h, h))
    p[:n, :n] = px
    a_k = ax + bx @ k
    residual = float(np.linalg.norm(px - q_dare - k.T @ r_ref @ k - a_k.T @ px @ a_k))
    assert residual < 1e-7 and spectral_radius(a_k) < 1.0

    def plant(state, command):
        if system == "pendulum":
            return pendulum_step(state, command)
        panda.restart(state)
        return panda.step(command)

    a_true, b_true = jacobians(plant, point, zero.numpy(), 1e-5)
    design = Case(system, model.mode, 0, model, {}, q, r, px, k)
    det = design.controller(scenario, DETERMINISTIC, BACKGROUNDS[0], 0.)
    refs = np.broadcast_to(point, (det.H + 1, n)).copy()

    def closed(state, _):
        det.reset()
        return plant(state, det.compute_control(state, refs))

    sim_closed, _ = jacobians(closed, point, zero.numpy(), 1e-5)
    return dict(
        reference=point.tolist(), Q_n=q.tolist(), R_n=r.tolist(), P_x=px.tolist(), P_f=p.tolist(), K_x=k.tolist(),
        A_x=ax.tolist(), B_x=bx.tolist(), B_physical=(bx * gain).tolist(),
        A_true=a_true.tolist(), B_true=b_true.tolist(),
        A_rel=float(np.linalg.norm(ax - a_true) / np.linalg.norm(a_true)),
        B_rel=float(np.linalg.norm(bx * gain - b_true) / np.linalg.norm(b_true)),
        rho_model_open=spectral_radius(ax), rho_model_closed=spectral_radius(a_k),
        rho_true_open=spectral_radius(a_true), rho_sim_det_mpc=spectral_radius(sim_closed),
        rho_sim_static=spectral_radius(a_true + b_true @ (k / gain[:, None])),
        model_drift=float(np.linalg.norm(model(z, zero).numpy()[:n] - point)),
        residual=residual, trace=float(np.trace(px)),
    )


def design_models(root: Path, baseline: Path, scenarios: dict[str, Scenario], smoke: bool = False) -> dict:
    old = {(row["system"], row["mode"]): row for row in json.loads(baseline.read_text(encoding="utf-8"))}
    panda = DisturbedPanda()
    records = {}
    try:
        for system, mode in product(SYSTEMS, MODES):
            trained = model_record(root, system, mode)
            if not smoke:
                assert tuple(row["seed"] for row in trained["rows"]) == SEEDS
            for row in trained["rows"]:
                seed = row["seed"]
                model = archived_model(row, system, mode)
                use_scenario = scenarios["1A" if system == "pendulum" else "eight-2A"]
                terminal = fit_terminal(system, model, old[system, mode], use_scenario, panda)
                records[system, mode, seed] = dict(
                    **terminal, **row, system=system, mode=mode, selected=seed == trained["selected_seed"]
                )
                print(f"{system} {mode} seed={seed}: DARE rho_model={terminal['rho_model_closed']:.6f}, "
                      f"rho_sim={terminal['rho_sim_det_mpc']:.6f}", flush=True)
    finally:
        panda.close()
    return records


def assemble_case(root: Path, row: dict) -> Case:
    system, mode, seed = (row[key] for key in ("system", "mode", "seed"))
    model = archived_model(row, system, mode)
    heads = archived_heads(root, row, system, mode, model)
    q, r, p, k = (np.asarray(row[key]) for key in ("Q_n", "R_n", "P_x", "K_x"))
    return Case(system, mode, seed, model, heads, q, r, p, k)


def save_design(output: Path, scenarios: dict[str, Scenario], designs: dict) -> None:
    write_json(output / "scenarios.json", {key: scenario.detail for key, scenario in scenarios.items()})
    write_json(output / "manifold_dare.json", list(designs.values()))
