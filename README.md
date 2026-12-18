# Volatility and Fat Tails in Daily S&P 500 Returns

ECON 9505 econometrics project. How much of the heavy-tailed behavior in S&P 500 returns can time-varying volatility explain? Do Student-t innovations improve the fit after accounting for volatility clustering?

## Run the analysis

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run:

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The default sample is January 2021 through December 2025. The script downloads daily S&P 500 closes (`^GSPC`) from [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/) and computes close-to-close simple returns in percent. To run offline, supply a CSV with `Date` (YYYY-MM-DD) and `Close` columns:

```sh
python analysis.py --prices-csv sp500_prices.csv
```

`--start` is inclusive and `--end` is exclusive. The loader uses any available prior close to compute the first return. The default announcement calendar covers 2021–2025. Use `--fomc-csv` with a `Date` column to supply a calendar covering other years.

## Econometric approach

All four models estimate the same AR(1) mean specification on the same sample. Mean coefficients are re-estimated in each model. The models cross constant variance and GARCH(1,1) variance with Gaussian and unit-variance Student-t innovations. Under GARCH, today's fitted conditional variance depends on yesterday's squared mean residual and conditional variance.

The Gaussian constant-variance benchmark gets a 10-lag ARCH-LM test. For each model, the analysis computes the standardized residual `z = residual / conditional_sd` and its square `z² = residual² / conditional_variance`. Ljung–Box tests at 5 and 10 lags check serial correlation in these two series. Their p-values are approximate diagnostics, especially for squared residuals under heavy tails. Q–Q plots compare each model's standardized residuals to its fitted innovation distribution. AIC and BIC are calculated on the common estimation sample.

## Monetary policy application

Compare the mean and median of squared standardized residuals on scheduled [FOMC policy statement dates](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) and other trading days, using each GARCH model. The calendar contains the final day of each regular meeting in 2021–2025. It excludes minutes-release days and notation votes. Event dates are matched to same-day closes and restricted to years covered by the supplied calendar. The comparison is descriptive and uses full-sample fitted parameters.

## Results

- `model_comparison.csv` and `model_parameters.csv` contain fit statistics, residual tests, and parameter estimates.
- `residuals.csv` contains fitted volatility, residuals, and squared standardized residuals by day and model.
- `qq_plots.png` and `conditional_volatility.png` show distribution fit and historical conditional volatility.
- `fomc_comparison.csv` summarizes the scheduled announcement-day comparison.
- `python analysis.py --tail-risk` also writes `tail_risk.csv`. The illustration uses the last fitted mean and volatility from Student-t GARCH for both innovation distributions and compares 95% and 99% one-day VaR and ES in percentage loss units.

References for implementation include the [arch model documentation](https://arch.readthedocs.io/en/stable/univariate/introduction.html) and [statsmodels Ljung–Box documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html).
