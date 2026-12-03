# Post-test analysis: choice on validation, BEFORE the new test

Validation = 6 rolling months ending on 17/09/2026 (fold 1 = the official test month, +21.1%),
5 seeds, 30 runs per scenario (`compare_experiments("SA", ["SB", "SC"])`).

| Scenario | mean | delta vs A | t | beats B&H | losing runs | Sharpe | drawdown | trades |
|---|---|---|---|---|---|---|---|---|
| A: 1 year of training | +0.1% | | | 67% | 40% | 0.09 | 10.9% | 58 |
| B: 2 years of training | −1.9% | −2.0 | −1.1 | 50% | 53% | −0.59 | 11.3% | 79 |
| C: 2 years + long only | −1.5% | −1.6 | −0.9 | 50% | 50% | −0.21 | 8.3% | 53 |

By month (mean return, %):

| fold | A | B | C | market |
|---|---|---|---|---|
| 1 (17/08, official test) | −16.0 | −9.7 | +0.5 | +21.1 |
| 2 (17/07) | +1.7 | 0.0 | −0.3 | −1.5 |
| 3 (17/06) | +5.4 | +3.6 | −2.9 | −2.8 |
| 4 (17/05) | −4.1 | −5.7 | −12.6 | −15.7 |
| 5 (17/04) | +1.3 | +1.5 | +1.8 | +4.3 |
| 6 (17/03) | +12.4 | −1.0 | +4.5 | −0.2 |

**Choice under the project's rule (D12)**: no change beats A (t < 0) → **A**.
All three scenarios (and the submitted model, A0) are still evaluated and ALL reported.
