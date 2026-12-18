"""Fit and diagnose four AR(1) models for daily S&P 500 returns."""

import argparse
from pathlib import Path
import warnings

from arch import arch_model
from arch.univariate import Normal, StudentsT
import matplotlib
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS = (
    ("Gaussian AR(1)", "constant", "normal"),
    ("Student-t AR(1)", "constant", "t"),
    ("Gaussian AR(1)-GARCH(1,1)", "GARCH", "normal"),
    ("Student-t AR(1)-GARCH(1,1)", "GARCH", "t"),
)
BASELINE = MODELS[0][0]
GARCH_MODELS = tuple(name for name, vol, _ in MODELS if vol == "GARCH")
DEFAULT_CALENDAR = Path(__file__).resolve().parent / "data" / "fomc_dates.csv"
LAGS = (5, 10)


def read_dates(frame, path):
    dates = pd.DatetimeIndex(pd.to_datetime(frame["Date"], format="%Y-%m-%d"))
    if dates.hasnans or dates.has_duplicates:
        raise ValueError(f"{path} must have unique, nonmissing dates.")
    return dates


def load_returns(start, end, prices_csv):
    if prices_csv is None:
        import yfinance as yf

        history = yf.download(
            "^GSPC", start=(start - pd.Timedelta(days=14)).date().isoformat(),
            end=end.date().isoformat(), auto_adjust=False, multi_level_index=False,
            progress=False, threads=False,
        )
        if history.empty or "Close" not in history:
            raise ValueError("Yahoo Finance returned no closes. Use --prices-csv to run offline.")
        close = history["Close"].dropna()
    else:
        prices = pd.read_csv(prices_csv, usecols=["Date", "Close"])
        dates = read_dates(prices, prices_csv)
        close = pd.Series(pd.to_numeric(prices["Close"]).to_numpy(), index=dates)

    close = close.sort_index().loc[lambda s: s.index < end]
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")
    returns = close.pct_change(fill_method=None).mul(100).dropna()
    returns = returns.loc[returns.index >= start].rename("return_pct")
    if len(returns) < 100 or returns.std() == 0:
        raise ValueError("Provide at least 100 daily returns with positive sample variance.")
    return returns


def fit_models(returns):
    fitted = {}
    for name, vol, distribution in MODELS:
        model = arch_model(
            returns, mean="AR", lags=1, vol=vol, p=1, q=1,
            dist=distribution, hold_back=1, rescale=False,
        )
        result = model.fit(disp="off")
        if result.convergence_flag != 0:
            raise RuntimeError(f"{name} failed to converge: {result.optimization_result.message}")
        fitted[name] = result
    expected = returns.index[1:]
    if any(not result.resid.dropna().index.equals(expected) for result in fitted.values()):
        raise RuntimeError("The four models must use identical estimation dates.")
    return fitted


def residual_diagnostics(fitted, returns):
    comparisons, daily_frames = [], []
    for name, result in fitted.items():
        residual = result.resid.dropna()
        sd = result.conditional_volatility.loc[residual.index]
        z = residual.div(sd)
        z2 = z.pow(2)
        daily = pd.DataFrame({
            "model": name, "return_pct": returns.loc[z.index], "residual_pct": residual,
            "conditional_sd_pct": sd, "standardized_residual": z,
            "squared_standardized_residual": z2,
        }).rename_axis("Date")
        daily_frames.append(daily)

        mean_test = acorr_ljungbox(z, lags=list(LAGS), model_df=1)
        variance_test = acorr_ljungbox(z2, lags=list(LAGS))
        row = {
            "model": name, "observations": result.nobs, "log_likelihood": result.loglikelihood,
            "aic": result.aic, "bic": result.bic, "student_t_df": result.params.get("nu"),
            "standardized_excess_kurtosis": z.kurt(),
        }
        for lag in LAGS:
            row[f"ljung_box_z_lag_{lag}_p"] = mean_test.at[lag, "lb_pvalue"]
            row[f"ljung_box_z_squared_lag_{lag}_p"] = variance_test.at[lag, "lb_pvalue"]
        if name == BASELINE:
            lm = result.arch_lm_test(lags=10, standardized=False)
            row.update(arch_lm_lag_10_stat=lm.stat, arch_lm_lag_10_p=lm.pval)
        comparisons.append(row)

    return pd.DataFrame(comparisons), pd.concat(daily_frames)


def compare_fomc_days(daily, calendar_csv):
    calendar = read_dates(pd.read_csv(calendar_csv, usecols=["Date"]), calendar_csv)
    if calendar.empty:
        raise ValueError(f"No announcement dates in {calendar_csv}.")
    sample = daily.loc[daily["model"].isin(GARCH_MODELS)].copy()
    sample = sample.loc[sample.index.year.isin(range(calendar.year.min(), calendar.year.max() + 1))]
    if sample.empty:
        warnings.warn("The return sample and FOMC calendar do not overlap.")
    else:
        in_period = calendar[(calendar >= sample.index.min()) & (calendar <= sample.index.max())]
        unmatched = in_period.difference(sample.index.unique())
        if len(unmatched):
            warnings.warn("FOMC dates without fitted returns: " + ", ".join(unmatched.strftime("%Y-%m-%d")))
    sample["scheduled_fomc_day"] = sample.index.isin(calendar)
    return (sample.groupby(["model", "scheduled_fomc_day"])["squared_standardized_residual"]
            .agg(days="size", mean_z_squared="mean", median_z_squared="median"))


def save_charts(fitted, daily, output):
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for (name, result), ax in zip(fitted.items(), axes.flat, strict=True):
        z = np.sort(result.std_resid.dropna().to_numpy())
        probabilities = (np.arange(len(z)) + 0.5) / len(z)
        distribution = result.model.distribution
        params = result.params.reindex(distribution.parameter_names()).to_numpy()
        theoretical = distribution.ppf(probabilities, params)
        lower, upper = min(theoretical[0], z[0]), max(theoretical[-1], z[-1])
        ax.plot([lower, upper], [lower, upper], color="0.45", linewidth=1)
        ax.scatter(theoretical, z, s=8, color="#226C81", alpha=0.65)
        ax.set(title=name, xlabel="Fitted distribution quantile", ylabel="Standardized residual")
    figure.savefig(output / "qq_plots.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for name in GARCH_MODELS:
        rows = daily.loc[daily["model"] == name]
        ax.plot(rows.index, rows["conditional_sd_pct"], label=name, linewidth=1)
    ax.set(title="S&P 500 fitted conditional volatility", ylabel="Daily standard deviation (%)")
    ax.legend()
    figure.savefig(output / "conditional_volatility.png", dpi=160)
    plt.close(figure)


def illustrate_tail_risk(student_garch, returns):
    day = student_garch.resid.dropna().index[-1]
    mean = returns.loc[day] - student_garch.resid.loc[day]
    sd = student_garch.conditional_volatility.loc[day]
    rows = []
    for distribution, params in ((Normal(), None), (StudentsT(), [student_garch.params["nu"]])):
        for confidence in (0.95, 0.99):
            alpha = 1 - confidence
            quantile = distribution.ppf(alpha, params)
            tail_mean = distribution.partial_moment(1, quantile, params) / alpha
            rows.append({
                "date": day, "distribution": distribution.name, "confidence": confidence,
                "conditional_mean_pct": mean, "conditional_sd_pct": sd,
                "var_loss_pct": -(mean + sd * quantile),
                "es_loss_pct": -(mean + sd * tail_mean),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01", type=pd.Timestamp, help="Inclusive date.")
    parser.add_argument("--end", default="2026-01-01", type=pd.Timestamp, help="Exclusive date.")
    parser.add_argument("--prices-csv", type=Path, help="Optional offline Date,Close CSV.")
    parser.add_argument("--fomc-csv", type=Path, default=DEFAULT_CALENDAR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--tail-risk", action="store_true", help="Include the VaR and ES illustration.")
    args = parser.parse_args()
    if not args.start < args.end:
        parser.error("--start must be before --end.")

    returns = load_returns(args.start, args.end, args.prices_csv)
    fitted = fit_models(returns)
    comparison, daily = residual_diagnostics(fitted, returns)
    events = compare_fomc_days(daily, args.fomc_csv)
    parameters = pd.concat(
        {name: result.params for name, result in fitted.items()}, names=["model", "parameter"]
    ).rename("estimate")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    parameters.to_csv(output / "model_parameters.csv")
    daily.to_csv(output / "residuals.csv")
    events.to_csv(output / "fomc_comparison.csv")
    save_charts(fitted, daily, output)
    if args.tail_risk:
        illustrate_tail_risk(fitted[GARCH_MODELS[-1]], returns).to_csv(output / "tail_risk.csv", index=False)
    print(f"Fitted {len(fitted)} models with {fitted[BASELINE].nobs} observations each. Results: {output.resolve()}")


if __name__ == "__main__":
    main()
