# CC-KMPC

Code for **Probabilistic Koopman Representation and Adaptive
Chance-Constrained Manifold Controller for Nonlinear Systems**.

The implementation combines a state-inclusive Koopman representation,
two-stage mean/covariance learning, manifold-projected physical DARE terminal
weights, and residual-driven online covariance adaptation.

## Main implementation

The Q1-Q3 experiment suite is in
[experiments/complete_q123_20261205](experiments/complete_q123_20261205/).
Run its scripts from that directory.

| File | Purpose |
| --- | --- |
| models.py | Smooth lifting, bilinear/control-lifted predictors, Jacobian-structured covariance heads |
| training.py | Stage I mean learning and Stage II covariance calibration |
| controllers.py | Physical DARE, feedback covariance propagation, online OOD estimation, condensed MPC |
| envs.py | Duffing, inverted pendulum, Panda dynamics, bounded symmetric process noise |
| panda_qp_units.py / panda_realtime_qp.py | QP variable scaling and realtime solver implementation |
| configs/ | Experiment configurations and configuration history |
| tests/ | Mathematical and numerical unit tests |
| phase3_full.py | Formal Q1-Q3 multi-seed experiment workflow |
| phase4_export.py / phase4_panels.py | Result aggregation and figure/table export |

The primary implementations use OSQP. Earlier Clarabel-based CC-KMPC and
heteroscedastic extensions are in experiments/cc_kmpc/ and
experiments/route1_heteroscedastic/. Other experiment modules and the train/,
franka/, utility/, and gym_env/ packages retain their original relative paths
for legacy imports.

## Installation

The reference environment uses Python 3.9 and the package versions pinned in
requirements.txt. Detailed version information is in
[docs/reference_environment.json](docs/reference_environment.json).

    git clone https://github.com/xyrrrrrrrr/CC-KMPC.git
    cd CC-KMPC
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Install the PyTorch wheel appropriate to your platform if your system needs a
specific CUDA build. Panda assets for the primary suite come from pybullet_data.

## Quick numerical checks

    cd experiments/complete_q123_20261205
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python -B -m pytest -q -p no:cacheprovider tests

## Data generation and experiments

The repository provides source code, configurations, and documentation.
Datasets, checkpoints, rollout arrays, and generated reports are produced by
the experiment workflows. A fresh clone must generate its inputs before
running workflows that load checkpoints or export reports.

For the Panda preparation workflow:

    cd experiments/complete_q123_20261205
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -u phase2_6_run.py
    python -u phase2_6_finish.py

The formal Q1-Q3 workflow checks the generated Panda health record, then
prepares scalar data, trains scalar models, evaluates frozen models, and
exports results:

    python -u phase3_full.py

The full experiment requires training and many closed-loop episodes.
Additional prerequisites for individual diagnostics and exports are documented
in [the experiment guide](experiments/complete_q123_20261205/README.md).

## Documentation

- [Experiment guide](experiments/complete_q123_20261205/README.md)
- [Code and experiment map](docs/CODE_MAP.md)
- [Reference dependency versions](docs/reference_environment.json)

The mathematical specification accompanying the archived experiment code is
retained in experiments/complete_q123_20261205/inputs/source.tex.
