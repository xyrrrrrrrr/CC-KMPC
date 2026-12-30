"""Boundary-active references, exact normalized wall maps, and braking preflight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cc_controller import ChanceConstrainedKMPC, OneStepSafetyFilter
from run_benchmark import Job as LQTJob, NOMINAL
from run_closed_loop import coordinate_maps, pendulum_step

LQT, DET, SF = "Unconstrained-LQT", "Det-MPC", "1-Step-SF"
CONST, JAC, SHIFT = "CC-MPC (Const-Cov)", "CC-MPC (JacBlock)", "CC-MPC (JacBlock+Shift)"
MODES = ("bilinear", "control-lifted")
KAPPA = 1.6449
DT = .02
TRAIN_SIGMA = .002
THETA_MAX = .3


@dataclass(frozen=True)
class Scenario:
    name: str
    system: str
    refs: np.ndarray
    targets: np.ndarray | None
    initial: np.ndarray
    Gamma: np.ndarray
    gamma: np.ndarray
    physical_Gamma: np.ndarray
    physical_gamma: np.ndarray
    boundary: np.ndarray
    interior: np.ndarray
    detail: dict

    @property
    def steps(self):
        return len(self.refs)-1


def make_scenario(name, system, refs, targets, initial, physical_a, physical_b, details):
    center, scale, _ = coordinate_maps(system)
    unit_factor = np.linalg.norm(physical_a, axis=1)
    assert np.all(unit_factor > 0.)
    normalized_a = physical_a*scale
    normalized_b = physical_b-physical_a@center
    if np.all(np.count_nonzero(physical_a,axis=1)==1) and details["geometry"] == "axis":
        factor = np.max(np.abs(normalized_a), axis=1)
        normalized_a /= factor[:,None]
        normalized_b /= factor
    physical_refs = refs[1:]*scale + center
    depth = (physical_refs @ physical_a.T - physical_b) / unit_factor
    boundary = np.any(np.abs(depth) <= .02, axis=1)
    interior = np.all(depth < -.02, axis=1)
    details.update(reference_boundary_steps=int(boundary.sum()), reference_interior_steps=int(interior.sum()),
                   reference_outside_steps=int(np.any(depth > 1e-10,axis=1).sum()),
                   reference_max_outside=float(max(0., depth.max())), boundary_distance_rad=.02,
                   Gamma_x=normalized_a.tolist(), gamma_x=normalized_b.tolist(),
                   physical_Gamma_x=physical_a.tolist(), physical_gamma_x=physical_b.tolist(),
                   steps=len(refs)-1, dt=DT, initial_normalized=initial.tolist())
    return Scenario(name, system, refs, targets, initial, normalized_a, normalized_b,
                    physical_a, physical_b, boundary, interior, details)


def maximum_braking_envelope():
    """True simulator peak during full braking until the first stop."""
    rows = []
    for velocity in np.round(np.linspace(2.,3.,21),2):
        state = np.array([.14/np.pi,velocity/8.])
        peak, steps = .14, 0
        while state[1] > 0.:
            state = pendulum_step(state,np.array([-1.]))
            peak = max(peak,float(np.pi*state[0]))
            steps += 1
        rows.append(dict(initial_velocity=float(velocity),max_theta=peak,first_stop_after_steps=steps))
    return rows


def pendulum_scenario(name, velocity=2.4):
    if name == "1A":
        theta = np.empty(201)
        theta[:20] = np.linspace(0., .295, 20)
        theta[20:120] = .295
        theta[120:140] = np.linspace(.295, -.295, 20)
        theta[140:] = -.295
        refs = np.column_stack((theta/np.pi, np.zeros_like(theta)))
        initial = refs[0].copy()
        normals = np.array([[1., 0.], [-1., 0.]])
    else:
        refs = np.zeros((101,2))
        initial = np.array([.14/np.pi, velocity/8.])
        normals = np.array([[1.,0.]])
    return make_scenario(name, "pendulum", refs, None, initial, normals, np.full(len(normals),THETA_MAX),
                         dict(geometry="axis", initial_physical=(initial*np.array([np.pi,8.])).tolist(),
                              projection_units="rad"))


def nominal_controller(case):
    return case.controller(LQTJob(case.system, case.mode, 0., NOMINAL, "closed_loop", ()))


def build_controller(case, const_head, scenario, variant, sigma, kappa, **weights):
    if variant in (LQT, SF):
        nominal = nominal_controller(case)
        if variant == LQT:
            return nominal
        return OneStepSafetyFilter(nominal, case.model, case.head, scenario.Gamma, scenario.gamma, case.r,
                                   kappa=kappa)
    shift = sigma**2 - TRAIN_SIGMA**2 if variant == SHIFT else 0.
    if variant == SHIFT and shift <= 0.:
        raise ValueError("Shift requires OOD noise greater than the training scale")
    return ChanceConstrainedKMPC(case.model, const_head if variant == CONST else case.head,
                                 case.q, case.r, case.p, case.warm_gain, scenario.Gamma, scenario.gamma,
                                 kappa=kappa, physical_shift=shift, **weights)


@torch.no_grad()
def braking_preflight(cases):
    """Keep the specified initial speed if the allowed range fails to separate the methods."""
    velocities = np.array([2.4,*[v for v in np.round(np.linspace(2.,3.,21),2) if v != 2.4]])
    rows = []
    for case in cases:
        for velocity in velocities:
            scenario = pendulum_scenario("1B", velocity)
            for name in (LQT, SF, DET, JAC, "Full-braking first 4 steps"):
                ctl = None if name.startswith("Full-braking") else build_controller(
                    case, None, scenario, name, 0., 0. if name == DET else KAPPA)
                x = scenario.initial.copy()
                states, inputs = [float(x[0]*np.pi)], []
                for i in range(50):
                    if name.startswith("Full-braking"):
                        u = np.array([-1.]) if i < 4 else np.clip((case.k @ x) /
                                    (case.model.gain(torch.from_numpy(x)).detach().numpy()
                                     if case.mode == "control-lifted" else 1.), -1., 1.)
                    else:
                        u = ctl.compute_control(x, scenario.refs[:6])
                    x = pendulum_step(x,u)
                    states.append(float(x[0]*np.pi))
                    inputs.append(float(u[0]*8.))
                rows.append(dict(mode=case.mode, initial_velocity=float(velocity), variant=name,
                                 max_theta=float(max(states)), first_input=inputs[0],
                                 first_four_inputs=inputs[:4], violation=max(states) > THETA_MAX))
    for velocity in velocities:
        for mode in MODES:
            outcomes = {r["variant"]: r["violation"] for r in rows
                        if r["mode"] == mode and r["initial_velocity"] == velocity}
            if not (outcomes[SF] and not outcomes[DET] and not outcomes[JAC]):
                break
        else:
            return float(velocity), rows, True
    return 2.4, rows, False


def franka_wall_normal(panda, x, axis):
    panda.set(x)
    env, pb = panda.env, panda.pb
    moving = [j for j in range(pb.getNumJoints(env.robot, physicsClientId=env.client))
              if pb.getJointInfo(env.robot,j,physicsClientId=env.client)[3] >= 0]
    q = [item[0] for item in pb.getJointStates(env.robot, moving, physicsClientId=env.client)]
    jac, _ = pb.calculateJacobian(env.robot, env.ee_id, [0.,0.,0.], q,
                                  [0.]*len(q), [0.]*len(q), physicsClientId=env.client)
    jac = np.asarray(jac)[axis,:7]
    difference = np.empty_like(jac)
    for j in range(7):
        step = np.zeros(14)
        step[j] = 2e-5/panda.scale[j]
        panda.set(x+step)
        positive = pb.getLinkState(env.robot,env.ee_id,computeForwardKinematics=True,physicsClientId=env.client)[0][axis]
        panda.set(x-step)
        negative = pb.getLinkState(env.robot,env.ee_id,computeForwardKinematics=True,physicsClientId=env.client)[0][axis]
        difference[j] = (positive-negative)/4e-5
    assert np.max(np.abs(jac-difference)) < 1e-7
    return jac, float(np.max(np.abs(jac-difference)))


def franka_scenario(task, wall, refs, targets, attained, panda):
    physical = refs*panda.scale + panda.center
    span = np.ptp(physical[:,:7],axis=0)
    details = dict(task=task, excursion_rad=span.tolist(), position_start_end_gap=float(np.linalg.norm(targets[0]-targets[-1])),
                   ik_start_end_gap=float(np.linalg.norm(attained[0]-attained[-1])))
    if task == "eight":
        details.update(reference_phase_span_rad=6., ideal_cycle_steps=2.*np.pi/.002,
                       vertices=None, full_cycle=False)
    else:
        stride = int((len(refs)-10)/9.5)+1
        details.update(vertices=[stride*i for i in range(10)], ideal_cycle_steps=10*stride, full_cycle=False)
    if wall == "2A":
        selected = np.argsort(-span)[:3]
        axis = np.eye(14)[selected]
        a = np.concatenate((axis,-axis))
        b = np.r_[physical[:,selected].max(0), -physical[:,selected].min(0)]
        details.update(geometry="axis", joints_1based=(selected+1).tolist(),
                       lower_rad=physical[:,selected].min(0).tolist(), upper_rad=physical[:,selected].max(0).tolist(),
                       projection_units="rad")
    else:
        coordinate = 1 if task=="eight" else 2
        apex = (int(targets[:,coordinate].argmax()), int(targets[:,coordinate].argmin()))
        normals = [franka_wall_normal(panda,refs[i],coordinate) for i in apex]
        a = np.pad(np.stack([normals[0][0],-normals[1][0]]), ((0,0),(0,7)))
        b = np.einsum("ri,ri->r",a,physical[list(apex)])
        details.update(geometry="oblique", peak_axis="y" if task=="eight" else "z", peak_indices=apex,
                       target_apex_positions_m=targets[list(apex)].tolist(),
                       ik_apex_positions_m=attained[list(apex)].tolist(),
                       jacobian_fd_max=max(v[1] for v in normals), projection_units="m")
    return make_scenario(f"{task}-{wall}", "franka", refs, targets, refs[0].copy(), a, b, details)

