"""The demo's conclusions must not depend on its seed.

Runs the full demo configuration on seeds other than the README's and checks the qualitative
claims: leaky features look good even on null data, purged walk-forward does not, the null
verdict is "no edge" and the planted verdict is "edge".
"""

import pytest

from walkforward_lab.data import make_returns
from walkforward_lab.experiment import LabConfig, Validation, leakage_table, significance


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_conclusions_hold_across_seeds(seed: int) -> None:
    cfg = LabConfig(seed=seed)
    planted = make_returns(cfg.n, cfg.beta, seed)
    null = make_returns(cfg.n, 0.0, seed)
    rows = {(r.validation, r.leaky): r for r in leakage_table(planted, null, cfg)}
    leaky_naive = rows[(Validation.KFOLD, True)]
    purged = rows[(Validation.WALK_FORWARD, False)]
    assert leaky_naive.sharpe_null > purged.sharpe_null + 3.0
    assert abs(purged.sharpe_null) < 1.0
    assert purged.sharpe_planted > purged.sharpe_null

    null_sig = significance(null, cfg)
    planted_sig = significance(planted, cfg)
    assert not null_sig.edge
    assert planted_sig.edge
    assert planted_sig.sharpe_ci.low > 0.0
