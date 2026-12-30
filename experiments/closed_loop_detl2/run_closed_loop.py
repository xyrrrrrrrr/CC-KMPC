"""Step 0 and paired H=5 closed-loop diagnostics with frozen Det-L2 models."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from controller import CautiousLQTController, sym
from data import Panda, coordinate_maps, pendulum_step
from rkvae import franka_reference, normalized_cost_matrices, wrap_angle
from stage1 import MODES, load_model, write_json
from stage2 import head_path, load_head
from train_covariance import representation_path


HORIZON = 5
EPS_Q = 1e-6
R_PHYSICAL = .1
TRAIN_SIGMA = .002
PENDULUM_STEPS = 200
FRANKA_STEPS = 3000
PENDULUM_SEEDS = tuple(range(10001, 10101))
FRANKA_SEEDS = tuple(range(26112621, 26112626))
HEAD = "JacBlock-Diag"
NOMINAL = "Nominal-LQT"
INFINITE = "Inf-LQR"
QUADRATIC = "Cautious-R"
FULL = "Cautious-Full"
SHIFT = "Cautious-Full+Shift"


@dataclass(frozen=True)
class Case:
    system: str
    mode: str
    seed: int
    model: torch.nn.Module
    head: torch.nn.Module
    q_phys: np.ndarray
    r_phys: np.ndarray
    q: np.ndarray
    r: np.ndarray
    A: np.ndarray
    B: np.ndarray
    g_ref: np.ndarray
    P: np.ndarray
    K: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    scale: np.ndarray
    limit: np.ndarray
    validation: dict


class PendulumCoordinates:
    name = "damping"

    def __init__(self):
        self.center, self.scale, self.limit = coordinate_maps("pendulum")
        self.m = len(self.limit)

    def norm(self, x):
        return (x - self.center) / self.scale


def load_references(output, panda):
    path = output / "references.npz"
    if not path.exists():
        content = {}
        for task in ("eight", "star"):
            panda.restart(np.zeros(14))
            physical_refs, targets = franka_reference(panda.system, panda.center, FRANKA_STEPS, task)
            normalized = panda.system.norm(physical_refs)
            fk_positions = []
            for ref in normalized:
                panda.set(ref)
                fk_positions.append(panda.system.env.get_state()[:3])
            content.update({f"{task}_references": normalized, f"{task}_targets": targets,
                            f"{task}_ik_positions": np.asarray(fk_positions)})
        np.savez_compressed(path, **content)
    with np.load(path) as file:
        return {task: tuple(file[f"{task}_{item}"] for item in ("references", "targets", "ik_positions"))
                for task in ("eight", "star")}


def spectral_radius(matrix):
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def refine_terminal(A, B, Q, R, candidate):
    """Check the SciPy solution and refine it by evaluating its feedback policy."""
    import mpmath as mp

    with mp.workdps(40):
        A, B, Q, R, P = (mp.matrix(value.tolist()) for value in (A, B, Q, R, candidate))

        def evaluate(value):
            gram = R + B.T * value * B
            gain = -(gram**-1) * B.T * value * A
            closed = A + B * gain
            stage = Q + gain.T * R * gain
            residual = mp.norm(value - (stage + closed.T * value * closed))
            return gain, closed, stage, float(residual)

        def extended(matrix):
            return np.array([[mp.nstr(v, 40) for v in row] for row in matrix.tolist()], dtype=np.longdouble)

        initial_gain, closed, stage, original_residual = evaluate(P)
        _, _, _, residual = evaluate(P)
        refinements = 0
        while residual >= 1e-7 and refinements < 3:
            if spectral_radius(np.array(closed.tolist(), dtype=float)) >= 1.:
                raise np.linalg.LinAlgError("DARE's initial feedback is not Schur stable")
            # Sum the infinite Lyapunov series by doubling.
            for _ in range(28):
                stage = stage + closed.T * stage * closed
                closed = closed * closed
                if mp.norm(closed) < mp.mpf("1e-18"):
                    break
            P = (stage + stage.T) / 2
            _, closed, stage, residual = evaluate(P)
            refinements += 1
        matrix = sym(extended(P)) if refinements else sym(candidate)
        # Check the matrix representation passed to the online controller.
        stored = mp.matrix(matrix.astype(str).tolist())
        K, _, _, residual = evaluate(stored)
        return matrix, np.array(K.tolist(), dtype=float), residual, original_residual, refinements, float(mp.norm(K-initial_gain))


def solve_terminal(A, B, Q, R):
    regularized = Q + EPS_Q * np.eye(len(Q))
    raw = solve_discrete_are(A, B, regularized, R)
    P, K, residual, initial_residual, refinements, gain_change = refine_terminal(A, B, regularized, R, raw)
    closed = A + B @ K
    P64 = np.asarray(P, dtype=float)
    diagnostics = dict(rho_A=spectral_radius(A), rho_closed=spectral_radius(closed), trace=float(P.trace()),
                       residual_fro=residual, min_eigenvalue=float(np.linalg.eigvalsh(P64).min()),
                       symmetry_error=float(np.max(np.abs(raw - raw.T))),
                       gain_norm=float(np.linalg.norm(K, 2)),
                       terminal_condition=float(np.linalg.cond(P64)),
                       scipy_initial_residual_fro=initial_residual,
                       refinement_gain_difference=gain_change, refinements=refinements)
    diagnostics["passed"] = (diagnostics["symmetry_error"] < 1e-10 and diagnostics["min_eigenvalue"] >= -1e-9
                             and diagnostics["residual_fro"] < 1e-7 and diagnostics["rho_closed"] < 1.)
    return P, K, diagnostics


@torch.no_grad()
def prepare_case(source, heads, mode, system, coordinates, reference):
    validation = json.loads((heads / "evaluation" / f"{system}_{mode}.json").read_text())["selection"]
    seed = validation["seed_D"]
    assert seed == min(validation["table"], key=lambda row: (row["mse_10"], row["mse_1"], row["seed"]))["seed"]
    folder = representation_path(source, system, mode, seed)
    model = load_model(folder, system, mode, torch.device("cpu")).double()
    head = load_head(heads, system, mode, HEAD, seed, model)
    q_phys, r_phys, q, r, input_scale = normalized_cost_matrices(coordinates, {}, mode, R_PHYSICAL)
    rng = np.random.default_rng(2026120319)
    for error, input in zip(rng.standard_normal((16, model.n)), rng.standard_normal((16, model.m))):
        np.testing.assert_allclose(error @ q @ error, (error * coordinates.scale) @ q_phys @ (error * coordinates.scale))
        np.testing.assert_allclose(input @ r @ input, (input * input_scale) @ r_phys @ (input * input_scale))
    ref = torch.from_numpy(reference)
    z_ref = model.lift(ref)
    A = model.transition.weight.numpy()
    B = model.coupling(z_ref).numpy()
    g_ref = model.gain(ref).numpy() if mode == "control-lifted" else np.ones(model.m)
    R_ref = r / np.outer(g_ref, g_ref)
    Q = np.zeros_like(A)
    Q[:model.n, :model.n] = q
    P, K, diagnostics = solve_terminal(A, B, Q, R_ref)
    zero = torch.zeros(model.m, dtype=torch.float64)
    defect = (model(z_ref, zero) - z_ref).numpy()
    shift = -np.linalg.lstsq(B, defect, rcond=None)[0]
    weights = folder / "model.pt"
    cov_weights = head_path(heads, system, mode, HEAD, seed) / "head.pt"
    diagnostics.update(
        system=system, mode=mode, seed=seed, q_phys=q_phys.tolist(), r_phys=r_phys.tolist(),
        q=q.tolist(), r=r.tolist(), r_ref=R_ref.tolist(), g_ref=g_ref.tolist(),
        reference_norm=reference.tolist(), scale=coordinates.scale.tolist(),
        physical_input_limit=input_scale.tolist(), Q_regularizer=EPS_Q,
        stage1_path=str(weights), stage2_path=str(cov_weights),
        stage1_sha256=sha256(weights.read_bytes()).hexdigest(),
        stage2_sha256=sha256(cov_weights.read_bytes()).hexdigest(),
        reference_defect_norm=float(np.linalg.norm(defect)),
        reference_defect_phys_norm=float(np.linalg.norm(defect[:model.n] * coordinates.scale)),
        reference_defect_after_effective_input_norm=float(np.linalg.norm(B @ shift + defect)),
    )
    if system == "pendulum":
        lo, hi = -np.ones(2), np.ones(2)
    else:
        env = coordinates.env
        lo = coordinates.norm(np.r_[env.joint_low, env.joint_vel_low])
        hi = coordinates.norm(np.r_[env.joint_high, env.joint_vel_high])
    return Case(system, mode, seed, model, head, q_phys, r_phys, q, r, A, B, g_ref, P, K,
                lo, hi, coordinates.scale, coordinates.limit, diagnostics)


def controller(case, kind, sigma, rollout="closed_loop"):
    shift = None
    if kind == SHIFT:
        assert sigma > TRAIN_SIGMA
        shift = (sigma**2 - TRAIN_SIGMA**2) * np.eye(case.model.n)
    return CautiousLQTController(
        case.model, case.head, case.q, case.r, case.P, case.lo, case.hi, horizon=HORIZON,
        initial_gain=case.K, enable_cautious_cov=kind in (QUADRATIC, FULL, SHIFT),
        enable_linear_cautious=kind in (FULL, SHIFT), kappa_safe=0., project_reference=False,
        jacobian_rollout_mode=rollout, delta_sigma_v=shift,
    )


@torch.no_grad()
def infinite_action(case, x, reference):
    state = torch.from_numpy(x)
    z = case.model.lift(state)
    desired = case.model.lift(torch.from_numpy(reference))
    effective = case.K @ (z - desired).numpy()
    gain = case.model.gain(state).numpy() if case.mode == "control-lifted" else 1.
    request = effective / gain
    return np.clip(request, -1., 1.)


def initial_state(system, seed, reference):
    if system == "franka":
        return reference[0].copy()
    rng = np.random.default_rng(seed)
    width = np.array([2., 2.]) if seed % 2 == 0 else np.ones(2)
    _, scale, _ = coordinate_maps(system)
    return rng.uniform(-width, width) / scale


def step_matrices(panda, x, u, noise):
    if panda is None:
        return pendulum_step(x, u) + noise
    x = panda.step(u) + noise
    panda.set(x)
    return x


def simulate(case, task, methods, seeds, sigma, panda=None, references=None, targets=None):
    steps = PENDULUM_STEPS if task == "pendulum" else FRANKA_STEPS
    if references is None:
        references = np.zeros((steps+1, 2))
    padded = np.concatenate((references, np.repeat(references[-1:], HORIZON-1, axis=0)))
    rows, traces = [], {}
    for kind, rollout in methods:
        ctl = None if kind == INFINITE else controller(case, kind, sigma, rollout)
        for seed in seeds:
            x = initial_state(case.system, seed, references)
            noise = np.random.default_rng(np.random.SeedSequence([2026120318, seed])).standard_normal((steps, case.model.n)) * sigma
            states = np.empty((steps+1, case.model.n))
            states[0] = x
            actions = np.empty((steps, case.model.m))
            times = np.empty(steps)
            positions = np.empty((steps+1, 3)) if panda is not None else None
            if ctl is not None:
                ctl.reset()
            if panda is not None:
                panda.restart(x)
                positions[0] = panda.system.env.get_state()[:3]
            failure = None
            count = 0
            for k in range(steps):
                try:
                    t = perf_counter()
                    if ctl is None:
                        u = infinite_action(case, x, references[k+1])
                        times[k] = (perf_counter() - t) * 1000
                    else:
                        u = ctl.compute_control(x, padded[k:k+HORIZON+1])
                        times[k] = ctl.diag["timing"][2]
                    if not np.isfinite(u).all() or np.any(abs(u) > 1.):
                        raise FloatingPointError("Invalid applied input")
                    x = step_matrices(panda, x, u, noise[k])
                    if not np.isfinite(x).all():
                        raise FloatingPointError("Nonfinite simulator state")
                    states[k+1] = x
                    actions[k] = u * case.limit
                    if positions is not None:
                        positions[k+1] = panda.system.env.get_state()[:3]
                    count += 1
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    failure = f"step {k}: {type(exc).__name__}: {exc}"
                    break
            # State x_k is compared with reference k for costs. The accuracy
            # metrics use post-step states and exact times k+1.
            states, actions, times = states[:count+1], actions[:count], times[:count]
            error = (states-references[:count+1]) * case.scale
            if panda is None:
                error[:, 0] = wrap_angle(error[:, 0])
            track = np.einsum("bi,ij,bj->b", error[:-1], case.q_phys, error[:-1])
            input_cost = float(np.einsum("bi,ij,bj->", actions, case.r_phys, actions))
            violations = np.any((states < case.lo) | (states > case.hi), axis=-1)
            row = dict(system=case.system, mode=case.mode, task=task, checkpoint_seed=case.seed,
                       seed=seed, sigma=sigma, variant=kind, rollout=rollout, steps=count, success=None,
                       completed=bool(count == steps and failure is None), failure=failure, input_cost=input_cost,
                       total_cost=float(track.sum() + input_cost),
                       tracking_cost=float(track.sum()), mean_ms=float(times.mean()) if count else None,
                       saturation_rate=float(np.mean(np.abs(actions) >= case.limit)) if count else None,
                       state_violation_rate=float(violations.mean()))
            if panda is None:
                tail = float(np.mean(np.square(error[-20:]).sum(1)))
                row.update(tail=tail, angle_rmse=float(np.sqrt(np.mean(error[1:, 0]**2))) if count else None,
                           success=bool(row["completed"] and tail <= .01))
            else:
                positions = positions[:count+1]
                magnitude = np.linalg.norm(positions - targets[:count+1], axis=1)
                row.update(rmse_m=float(np.sqrt(np.mean(magnitude[1:]**2))) if count else None,
                           max_error_m=float(magnitude[1:].max()) if count else None,
                           start_error_m=float(magnitude[0]))
            rows.append(row)
            traces[(kind, seed, rollout)] = dict(states=states, actions=actions, forces=noise[:count],
                                                  ee=positions, references=references[:count+1], time_ms=times)
    return rows, traces


def run_gate(source, heads, output):
    panda = Panda()
    try:
        refs = load_references(output, panda)
        average = np.concatenate([references for references, _, _ in refs.values()]).mean(0)
        diagnostics, sanity, all_traces = [], [], {}
        methods = ((NOMINAL, "closed_loop"), (INFINITE, "closed_loop"))
        for system, mode in product(("pendulum", "franka"), MODES):
            env = PendulumCoordinates() if system == "pendulum" else panda.system
            reference = np.zeros(2) if system == "pendulum" else average
            try:
                case = prepare_case(source, heads, mode, system, env, reference)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                diagnostics.append(dict(system=system, mode=mode, passed=False, error=f"{type(exc).__name__}: {exc}"))
                continue
            diagnostics.append(case.validation)
            if case.validation["passed"]:
                if system == "pendulum":
                    rows, traces = simulate(case, system, methods, PENDULUM_SEEDS[:10], 0.)
                else:
                    references, targets, ik_positions = refs["eight"]
                    rows, traces = simulate(case, "eight", methods, FRANKA_SEEDS[:1], 0., panda, references, targets)
                    for row in rows:
                        row["ik_reference_rmse_m"] = float(np.sqrt(np.mean(np.square(ik_positions-targets).sum(1))))
                sanity.extend(rows)
                all_traces.update({(system, mode, *key): value for key, value in traces.items()})
        pendulum = [r for r in sanity if r["variant"] == NOMINAL and r["system"] == "pendulum"]
        panda_nominal = [r for r in sanity if r["variant"] == NOMINAL and r["system"] == "franka"]
        passed = (all(r["passed"] for r in diagnostics) and len(pendulum) == 20
                  and all(r["success"] for r in pendulum) and len(panda_nominal) == 2
                  and all(r["completed"] and r["rmse_m"] <= .03 for r in panda_nominal))
        flat = {}
        for key, value in all_traces.items():
            for name, array in value.items():
                if array is not None:
                    flat["__".join(map(str, (*key, name)))] = array
        np.savez_compressed(output / "step0_traces.npz", **flat)
        write_json(output / "step0.json", dict(passed=passed, dare=diagnostics, episodes=sanity,
                                              horizon=HORIZON, kappa_safe=0., r_phys=R_PHYSICAL))
        for row in diagnostics:
            print(row["system"], row["mode"], "DARE", row.get("rho_A"), row.get("rho_closed"),
                  row.get("trace"), row.get("residual_fro"), row.get("error", ""), flush=True)
        for system, mode, method in product(("pendulum", "franka"), MODES, (NOMINAL, INFINITE)):
            yy = [r for r in sanity if (r["system"], r["mode"], r["variant"]) == (system, mode, method)]
            if yy:
                keys = ("success", "angle_rmse", "tail") if system == "pendulum" else ("rmse_m", "total_cost")
                print(system, mode, method, {k: float(np.mean([r[k] for r in yy])) for k in keys}, flush=True)
        print("STEP 0 PASS" if passed else "STEP 0 FAIL", flush=True)
    finally:
        panda.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    run_gate(args.source, args.heads, args.output)


if __name__ == "__main__":
    main()
