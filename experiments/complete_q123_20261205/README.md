# Q1-Q3 experiments

Run commands from this directory. The primary modules are models.py, training.py,
controllers.py, envs.py, panda_qp_units.py, and panda_realtime_qp.py.

## Configuration and tests

configs/phase3_scalar_locked.yaml defines the formal scalar benchmark.
configs/phase2_6_panda.yaml defines Panda generation and training.
configs/phase2_6_panda.locked.yaml records archived locked Panda settings.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider tests

## Full generation and evaluation

1. phase2_pipeline.py generates and trains the earlier scalar diagnostics.
2. dimension_retraining.py supplies the independent Duffing dimension audit.
3. phase2_6_run.py performs Panda generation, training, validation, tuning and evaluation.
4. phase2_6_finish.py performs final checks, timing and health reporting.
5. phase3_full.py checks the generated Panda health record, then executes the formal Q1-Q3 benchmark.
6. phase4_export.py exports the completed run's reports, figures and tables.

The export step requires completed trajectories, trained models and the dimension audit.
The primary code-only repository distributes generation and training code, with
datasets and checkpoints produced by those workflows.
A full new run involves training and many closed-loop episodes.

## Protocol

Duffing is used for representation and dimension diagnostics. The inverted
pendulum and Panda Eight/Star tasks test closed-loop behavior. Formal conditions
use 50 paired Monte Carlo noise seeds. Stage II freezes the mean model.
OOD evaluation freezes learned weights. Timing excludes plant integration and
reference generation. See the locked configuration files for exact settings.

Outputs are written under results/ and reports/. Main formal results use
results/phase3/ and reports/phase4/. Panda preparation uses results/phase2_6_panda/.
