"""Supply the checkpoints normally passed through legacy CLI test drivers."""
import os
from pathlib import Path
import pytest
root=Path('results/tsmc_control_sweep_20261201')
checkpoint=str(root/'model_sigma_0p02/model.pt')
os.environ.update(TSMC_TEST_BILINEAR_CHECKPOINT=checkpoint,
    TSMC_TEST_LIFTED_CHECKPOINT='results/tsmc_koopman_kalman_lifted_20261202/model.pt',
    TSMC_TEST_LEGACY_SOURCE=str(root/'source'))
import test_tsmc_control, test_tsmc_diagnose, test_tsmc_falsification
test_tsmc_control.CHECKPOINT=test_tsmc_diagnose.CHECKPOINT=checkpoint
test_tsmc_falsification.ROOT=root
raise SystemExit(pytest.main(['-q','-s','experiments/cautious_lqt/tests',
                              *map(str,sorted(Path('experiments').glob('test_*.py')))]))

