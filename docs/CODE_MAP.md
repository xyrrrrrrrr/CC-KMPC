# Implementation map

The main implementation is experiments/complete_q123_20261205/.

- models.py implements smooth state-inclusive lifting, bilinear and control-lifted predictors,
  analytical Jacobians, and Jacobian-structured covariance heads.
- training.py implements Stage I mean learning and frozen-mean Stage II covariance calibration.
- controllers.py implements physical DARE, embedded terminal weights, residual EWMA,
  PSD projection, feedback covariance propagation and chance-constrained condensed QPs.
- envs.py implements the scalar/Panda environments and bounded noise sampling.
- panda_qp_units.py and panda_realtime_qp.py implement numerical scaling and solver handling.
- phase3_full.py runs the formal benchmark; phase4_export.py and phase4_panels.py export it.

Earlier Clarabel and heteroscedastic implementations are in experiments/cc_kmpc/
and experiments/route1_heteroscedastic/. Other source packages retain the original
directory structure for legacy imports.

The code-only checkout is checked using the existing primary numerical tests.
Full reproduction requires generating data and training models. Reproducing an
archived table exactly additionally depends on its frozen assets and environment.
