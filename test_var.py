"""Tests for var.py. Run with:  pytest"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from var import (historical, parametric, student_t, ewma, filtered_historical, monte_carlo, kupiec_test,
                 christoffersen_test, basel_zone, backtest)


def test_historical_var_on_known_data():
    # Returns -1%, -2%, ..., -100% shifted so the worst 1% is easy to know
    returns = -np.arange(1, 101) / 100          # losses are 0.01 ... 1.00
    var, es = historical(returns, 0.95)
    assert abs(var - 0.9505) < 1e-9             # 95th percentile of the losses
    assert es >= var


def test_parametric_matches_normal_formulas():
    np.random.seed(0)
    returns = np.random.normal(0.0, 0.01, 200_000)
    var, es = parametric(returns, 0.99)
    assert abs(var - 0.01 * norm.ppf(0.99)) < 2e-4
    assert es > var


def test_three_methods_agree_on_normal_data():
    np.random.seed(1)
    cov = [[1e-4, 0.5e-4], [0.5e-4, 1e-4]]
    assets = pd.DataFrame(np.random.multivariate_normal([0, 0], cov, 50_000))
    w = np.array([0.5, 0.5])
    port = assets.values @ w
    v_h, _ = historical(port, 0.99)
    v_p, _ = parametric(port, 0.99)
    v_m, _ = monte_carlo(assets, w, 0.99)
    assert abs(v_h - v_p) < 5e-4 and abs(v_m - v_p) < 5e-4


def test_kupiec_accepts_expected_number_of_exceptions():
    # 99% VaR, 1000 days: 10 exceptions is exactly what we expect
    assert kupiec_test(10, 1000, 0.99) > 0.99
    # 30 exceptions is far too many: model rejected
    assert kupiec_test(30, 1000, 0.99) < 0.001
    # zero exceptions must not crash
    assert 0 < kupiec_test(0, 250, 0.99) < 1


def test_basel_zones():
    assert basel_zone(4) == "green"
    assert basel_zone(5) == "yellow"
    assert basel_zone(9) == "yellow"
    assert basel_zone(10) == "red"


def test_backtest_exception_rate_on_normal_data():
    # If returns really are normal, the 99% parametric VaR should fail about 1% of the days
    np.random.seed(2)
    assets = pd.DataFrame(np.random.normal(0, 0.01, (3000, 1)),
                          index=pd.date_range("2010-01-01", periods=3000, freq="B"))
    var, loss = backtest(assets, np.array([1.0]), 0.99, "parametric")
    rate = (loss > var).mean()
    assert 0.005 < rate < 0.02


def test_student_t_es_formula_matches_simulation():
    # Draw many returns from a known Student-t; the closed-form VaR/ES of the fitted
    # distribution must agree with the empirical (historical) values of the sample.
    from scipy.stats import t
    np.random.seed(3)
    returns = 0.01 * t.rvs(df=4, size=400_000)
    var_t, es_t = student_t(returns, 0.99)
    var_h, es_h = historical(returns, 0.99)
    assert abs(var_t - var_h) < 0.001
    assert abs(es_t - es_h) < 0.002
    assert es_t > var_t


def test_student_t_is_close_to_normal_on_normal_data():
    np.random.seed(4)
    returns = np.random.normal(0, 0.01, 100_000)
    var_t, _ = student_t(returns, 0.99)
    var_n, _ = parametric(returns, 0.99)
    assert abs(var_t - var_n) < 5e-4


def test_ewma_reacts_to_a_recent_shock():
    # A calm year, then a crash yesterday: EWMA risk jumps, the equal-weight normal VaR barely moves
    calm = np.tile([0.01, -0.01], 125)
    shocked = np.append(calm[1:], -0.08)
    assert ewma(shocked, 0.99)[0] > 2 * ewma(calm, 0.99)[0]
    assert ewma(shocked, 0.99)[0] > parametric(shocked, 0.99)[0]


def test_ewma_with_constant_size_returns():
    # If every day moves exactly 1%, the EWMA volatility is 1% whatever the weights
    returns = np.tile([0.01, -0.01], 50)
    var, _ = ewma(returns, 0.99)
    assert abs(var - 0.01 * norm.ppf(0.99)) < 1e-12


def test_christoffersen_detects_clusters():
    # 1000 days, 10 exceptions (exactly 1%): spread out vs all in a row
    spread = np.zeros(1000, dtype=bool)
    spread[::100] = True
    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    p_ind_spread, p_cc_spread = christoffersen_test(spread, 0.99)
    p_ind_clust, p_cc_clust = christoffersen_test(clustered, 0.99)
    assert p_ind_spread > 0.5 and p_cc_spread > 0.5     # right number, no clusters: accepted
    assert p_ind_clust < 0.001 and p_cc_clust < 0.001   # right number, but clustered: rejected


def test_christoffersen_accepts_independent_exceptions():
    # Exceptions drawn independently with probability 1%: should not be rejected
    rng = np.random.default_rng(5)
    exceptions = rng.random(5000) < 0.01
    p_ind, p_cc = christoffersen_test(exceptions, 0.99)
    assert p_ind > 0.05 and p_cc > 0.05


def test_christoffersen_with_no_exceptions_does_not_crash():
    p_ind, p_cc = christoffersen_test(np.zeros(250, dtype=bool), 0.99)
    assert 0 <= p_ind <= 1 and 0 <= p_cc <= 1


def test_filtered_reacts_to_higher_volatility_but_historical_does_not():
    # Same shape of returns, but the last 30 days are 3 times more volatile
    rng = np.random.default_rng(6)
    returns = rng.standard_t(5, 250) * 0.01
    returns[-30:] *= 3
    var_f, _ = filtered_historical(returns, 0.99)
    var_f_calm, _ = filtered_historical(returns[:220], 0.99)
    assert var_f > 2 * var_f_calm


def test_filtered_scales_with_the_returns():
    # Doubling every return must exactly double the VaR and the ES
    rng = np.random.default_rng(7)
    returns = rng.normal(0, 0.01, 250)
    v1, e1 = filtered_historical(returns, 0.99)
    v2, e2 = filtered_historical(2 * returns, 0.99)
    assert abs(v2 - 2 * v1) < 1e-12 and abs(e2 - 2 * e1) < 1e-12
