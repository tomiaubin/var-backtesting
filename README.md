# Value at Risk and Expected Shortfall with backtesting

How much can a stock portfolio lose in one day? This project computes **Value at Risk (VaR)**
and **Expected Shortfall (ES)** of an equal-weighted portfolio of 5 US stocks
(AAPL, MSFT, JPM, XOM, JNJ, daily data 2015-2025) with six methods, and then **backtests**
them: on how many days did the real loss exceed the VaR, is that number acceptable, and did the
exceptions come in clusters?

- **VaR (99%)**: the loss that should only be exceeded on 1% of the days.
- **ES (99%)**: the average loss on those worst 1% of days.

## Methods

| Method | Idea |
|---|---|
| Historical | Percentile of the past 250 returns. No assumption about the distribution. |
| Parametric (normal) | Normal returns; VaR and ES from the mean and standard deviation. |
| Student-t | Like the normal, but with fat tails; degrees of freedom, location and scale fitted by maximum likelihood. |
| EWMA | Normal VaR with an exponentially weighted volatility (RiskMetrics, λ = 0.94): recent days weigh more. |
| Filtered historical | Each past return is divided by its EWMA volatility, the historical VaR of these standardized returns is taken and scaled by today's volatility. Fat tails from the data, fast reaction from EWMA. |
| Monte Carlo | Simulate days from a multivariate normal with the sample mean and covariance of the 5 stocks. |

Note: with normal returns, Monte Carlo and parametric are the same model, so they give
practically the same answer (the simulation is only a way of computing it). It becomes
useful when the simulated distribution is not normal.

## Results

### The data has fat tails

Over the full sample the excess kurtosis of daily returns is 13.5 (0 for a normal), there were
7 days with losses beyond 4 standard deviations (a normal predicts 0.09), and a Student-t fit
gives **ν = 2.9 degrees of freedom**, very fat tails.

One-day risk of the portfolio, using the full sample:

| Method | 95% VaR | 95% ES | 99% VaR | 99% ES |
|---|---|---|---|---|
| Historical | 1.66% | 2.77% | 3.35% | 4.81% |
| Parametric (normal) | 1.86% | 2.36% | 2.67% | 3.07% |
| Student-t | 1.57% | 2.69% | 3.16% | 5.02% |
| Monte Carlo | 1.85% | 2.34% | 2.69% | 3.09% |

The normal model **underestimates tail risk**: at 99% its ES is 3.1% against 4.8% in the
data. The Student-t gets the tail right (ES 5.0%).

![Returns and VaR](imgs/returns_var.png)

### Backtest

Rolling window of 250 days, 2 514 test days. Each day's VaR uses only the previous days.
Three tests (p-value below 0.05 means the model is rejected):

- **Kupiec**: is the number of exceptions compatible with 1% or 5%?
- **Christoffersen independence**: is an exception more likely the day after another one? Clustered exceptions mean the model reacts too slowly when risk rises.
- **Conditional coverage**: both at once.

| Method | Confidence | Exceptions | Expected | Kupiec p | Independence p | Cond. coverage p |
|---|---|---|---|---|---|---|
| Historical | 95% | 131 | 125.7 | 0.630 | < 0.001 | 0.001 |
| Parametric | 95% | 123 | 125.7 | 0.804 | < 0.001 | < 0.001 |
| Student-t | 95% | 142 | 125.7 | 0.144 | < 0.001 | < 0.001 |
| EWMA | 95% | 115 | 125.7 | 0.321 | 0.118 | 0.180 |
| **Filtered historical** | 95% | 127 | 125.7 | **0.905** | **0.165** | **0.379** |
| Monte Carlo | 95% | 124 | 125.7 | 0.876 | < 0.001 | < 0.001 |
| Historical | 99% | 37 | 25.1 | 0.026 | 0.002 | 0.001 |
| Parametric | 99% | 61 | 25.1 | < 0.001 | < 0.001 | < 0.001 |
| Student-t | 99% | 49 | 25.1 | < 0.001 | < 0.001 | < 0.001 |
| EWMA | 99% | 51 | 25.1 | < 0.001 | 0.389 | < 0.001 |
| **Filtered historical** | 99% | 34 | 25.1 | **0.092** | **0.086** | **0.055** |
| Monte Carlo | 99% | 62 | 25.1 | < 0.001 | < 0.001 | < 0.001 |

What the tests show:

1. **Kupiec alone is not enough.** At 95% the historical, normal and Monte Carlo models pass Kupiec,
   but the independence test rejects them: their exceptions come in clusters, because a window
   where all 250 days weigh the same reacts slowly when volatility rises.
2. **Each fix solves one problem.** The Student-t fixes the size of the tail but not the clusters
   (49 exceptions at 99%, still clustered). EWMA fixes the clusters but keeps normal tails
   (51 exceptions at 99%).
3. **Combining both works.** Filtered historical simulation is the only method that passes the
   three tests at both confidence levels; at 99% it passes, but close to the 5% threshold.

![Backtest](imgs/backtest_99.png)

**Basel traffic light** (99% VaR, exceptions in 250 days: green 0-4, yellow 5-9, red 10 or more):

| Method | Last 250 days (2025) | 250 days from 2020-01-01 (COVID crash) |
|---|---|---|
| Historical | 3, green | 7, yellow |
| Parametric | 4, green | 14, **red** |
| Student-t | 4, green | 11, **red** |
| EWMA | 5, yellow | 10, **red** |
| Filtered historical | 2, green | 4, green |
| Monte Carlo | 4, green | 14, **red** |

The price of reacting fast: right after the March 2020 crash the filtered VaR reaches about 22%,
far above the other models. A bank using it would hold much more capital in the weeks after a shock.

## Tests

`pytest` (15 tests) checks, among others: the historical VaR on a known array; the parametric VaR
against the normal formula; that the Student-t VaR/ES formulas match a large simulated sample and
reduce to the normal on normal data; that EWMA and filtered VaR react to a recent shock and scale
with the returns; the Kupiec test on known cases; that the Christoffersen test rejects clustered
exceptions and accepts independent ones; the Basel zones; and that a normal model backtested on
normal data gives about 1% of exceptions.

## How to run

```bash
git clone https://github.com/tomiaubin/var-backtesting.git
cd var-backtesting
pip install -r requirements.txt
pytest
python var.py     # prints the tables above and saves the figures (about 6 minutes)
```

Most of the running time is the Student-t fit, repeated every day of the backtest. The prices are
saved in `data/prices.csv`, so it works without internet; if the file is deleted, they are
downloaded again from Yahoo Finance with `yfinance`.

## Limitations and next steps

- Only 5 large US stocks that did well in this period (survivorship bias); one currency; no derivatives.
- The Student-t fit on 250 days is unstable: the estimated degrees of freedom jump from day to day,
  which shows as spikes in its VaR.
- λ = 0.94 is the standard RiskMetrics value, not fitted to this data; a GARCH model would estimate it.
- Next steps: Expected Shortfall backtesting (the Basel FRTB standard uses ES at 97.5%), and
  portfolios with options, where the Monte Carlo method would need full revaluation.

## Files

- `var.py`: data loading, six VaR/ES methods, backtest, Kupiec and Christoffersen tests, Basel zones and figures.
- `test_var.py`: tests.
- `data/prices.csv`: adjusted closing prices.

## Author

Tomás Aubin, Physics undergraduate at UBA.
