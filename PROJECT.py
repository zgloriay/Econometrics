# ECON 9505: S&P 500 Market Risk Analysis
# Install dependencies in your VS Code Python environment:
# python -m pip install yfinance numpy pandas matplotlib scipy statsmodels arch

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA


def run_project(show_plots=True):
    # Run the ten original project workflow sections.

    # 1. Data Collection and Preparation

    price = yf.download(
        "^GSPC",
        start="2000-01-01",
        end="2026-01-01",
        auto_adjust=False
    )["Adj Close"].squeeze()

    price = price.dropna()
    if price.empty:
        raise RuntimeError('No S&P 500 prices returned. Check your Yahoo Finance connection.')
    print (price.head(10))

    returns = (100 * np.log(price / price.shift(1))).dropna()

    returns.name = "Return"

    print(returns.head())
    print(returns.describe())

    train = returns.loc[:"2019-12-31"]

    test = returns.loc["2020-01-01":]

    print("Training observations:", len(train))
    print("Testing observations:", len(test))

    # 2. Exploratory Data Analysis

    fig, ax = plt.subplots(2, 1, figsize=(14, 8))

    ax[0].plot(price)
    ax[0].set_title("S&P 500 Historical Prices")
    ax[0].set_ylabel("Index Level")

    ax[1].plot(returns, linewidth=0.6)
    ax[1].set_title("S&P 500 Daily Log Returns")
    ax[1].set_ylabel("Return (%)")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    descriptive = pd.Series({
        "Mean": train.mean(),
        "Standard Deviation": train.std(),
        "Skewness": train.skew(),
        "Excess Kurtosis": train.kurt(),
        "Minimum": train.min(),
        "Maximum": train.max()
    })

    print(descriptive.round(4))

    adf_result = adfuller(train)

    print("ADF Statistic:", adf_result[0])
    print("p-value:", adf_result[1])

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))

    plot_acf(train, lags=30, ax=ax[0])
    plot_pacf(train, lags=30, ax=ax[1])

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))

    plot_acf(train, lags=30, zero=False, ax=ax[0])
    plot_pacf(train, lags=30, zero=False, ax=ax[1])

    ax[0].set_ylim(-0.15, 0.15)
    ax[1].set_ylim(-0.15, 0.15)

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    # 3. Conditional Mean Model Selection

    results = []

    for p in range(4):
        for q in range(4):

            model = ARIMA(train, order=(p, 0, q)).fit()

            if model.mle_retvals.get("converged", False):
                results.append({
                    "p": p,
                    "q": q,
                    "AIC": model.aic,
                    "BIC": model.bic
                })

    model_selection = pd.DataFrame(results)

    print(model_selection.sort_values("BIC").round(4))

    print("Best BIC specification:")
    print(model_selection.loc[model_selection["BIC"].idxmin()])
    print("Best AIC specification:")
    print(model_selection.loc[model_selection["AIC"].idxmin()])

    ar_model = ARIMA(
        train,
        order=(2, 0, 0)
    ).fit()

    print(ar_model.summary())

    # 4. Baseline Residual Diagnostics

    residuals = ar_model.resid

    fig, ax = plt.subplots(2, 1, figsize=(14, 7))

    ax[0].plot(residuals, linewidth=0.6)
    ax[0].set_title("AR(2) Residuals")

    ax[1].plot(residuals ** 2, linewidth=0.6)
    ax[1].set_title("Squared AR(2) Residuals")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))

    plot_acf(residuals, lags=30, zero=False, ax=ax[0])
    ax[0].set_title("ACF of Residuals")

    plot_acf(residuals ** 2, lags=30, zero=False, ax=ax[1])
    ax[1].set_title("ACF of Squared Residuals")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    lb_residuals = acorr_ljungbox(
        residuals,
        lags=[10, 20, 30],
        model_df=2,
        return_df=True
    )

    lb_squared = acorr_ljungbox(
        residuals ** 2,
        lags=[10, 20, 30],
        return_df=True
    )

    print("Ljung-Box Test: Residuals")
    print(lb_residuals)

    print("\nLjung-Box Test: Squared Residuals")
    print(lb_squared)

    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(
        residuals,
        nlags=10,
        ddof=2
    )

    print("ARCH-LM Statistic:", lm_stat)
    print("LM p-value:", lm_pvalue)

    print("F-statistic:", f_stat)
    print("F p-value:", f_pvalue)

    # 5. Gaussian AR-GARCH Modelling

    garch_normal = arch_model(
        train,
        mean="AR",
        lags=2,
        vol="GARCH",
        p=1,
        q=1,
        dist="normal"
    )

    normal_result = garch_normal.fit(disp="off")

    print(normal_result.summary())

    residuals_garch = normal_result.resid

    volatility = normal_result.conditional_volatility

    std_residuals = (
        residuals_garch / volatility
    ).dropna()

    fig, ax = plt.subplots(3, 1, figsize=(14, 9))

    ax[0].plot(residuals_garch)
    ax[0].set_title("Raw Residuals")

    ax[1].plot(volatility)
    ax[1].set_title("Conditional Volatility")

    ax[2].plot(std_residuals)
    ax[2].set_title("Standardized Residuals")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))

    plot_acf(
        std_residuals,
        lags=30,
        zero=False,
        ax=ax[0]
    )

    ax[0].set_title("ACF of Standardized Residuals")

    plot_acf(
        std_residuals ** 2,
        lags=30,
        zero=False,
        ax=ax[1]
    )

    ax[1].set_title("ACF of Squared Standardized Residuals")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    print("Standardized Residuals:")

    print(acorr_ljungbox(
        std_residuals,
        lags=[10, 20, 30],
        model_df=2,
        return_df=True
    ))

    print("\nSquared Standardized Residuals:")

    print(acorr_ljungbox(
        std_residuals ** 2,
        lags=[10, 20, 30],
        return_df=True
    ))

    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(
        std_residuals,
        nlags=10
    )

    print("ARCH-LM Statistic:", lm_stat)
    print("p-value:", lm_pvalue)

    jb_stat, jb_pvalue = stats.jarque_bera(std_residuals)

    print("JB Statistic:", jb_stat)
    print("p-value:", jb_pvalue)

    # 6. Alternative Innovation Distributions

    garch_t = arch_model(
        train,
        mean="AR",
        lags=2,
        vol="GARCH",
        p=1,
        q=1,
        dist="t"
    )

    t_result = garch_t.fit(disp="off")

    print(t_result.summary())

    std_residuals_t = t_result.std_resid.dropna()
    nu = t_result.params["nu"]

    stats.probplot(
        std_residuals_t,
        dist=stats.t(
            df=nu,
            scale=np.sqrt((nu - 2) / nu)
        ),
        plot=plt
    )

    plt.title("Student-t Q-Q Plot")
    if show_plots:
        plt.show()
    else:
        plt.close()

    print("Skewness:", std_residuals_t.skew())
    print("Excess Kurtosis:", std_residuals_t.kurt())

    garch_skewt = arch_model(
        train,
        mean="AR",
        lags=2,
        vol="GARCH",
        p=1,
        q=1,
        dist="skewt"
    )

    skewt_result = garch_skewt.fit(disp="off")

    print(skewt_result.summary())

    models = {
        "Gaussian": normal_result,
        "Student-t": t_result,
        "Skewed Student-t": skewt_result
    }

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    for i, (name, result) in enumerate(models.items()):

        z = np.sort(result.std_resid.dropna())

        n = len(z)

        probabilities = (np.arange(1, n + 1) - 0.5) / n

        distribution = result.model.distribution

        params = result.params[
            distribution.parameter_names()
        ].to_numpy()

        theoretical = distribution.ppf(
            probabilities,
            params
        )

        ax[i].scatter(theoretical, z, s=5)

        lower = min(theoretical.min(), z.min())
        upper = max(theoretical.max(), z.max())

        ax[i].plot(
            [lower, upper],
            [lower, upper],
            color="red"
        )

        ax[i].set_title(name)
        ax[i].set_xlabel("Theoretical Quantiles")
        ax[i].set_ylabel("Actual Quantiles")

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    diagnostics = []

    for name, result in models.items():

        z = result.std_resid.dropna()

        lb = acorr_ljungbox(
            z, lags=[20], model_df=2, return_df=True
        )

        lb_squared = acorr_ljungbox(
            z ** 2, lags=[20], return_df=True
        )

        lm_stat, lm_pvalue, _, _ = het_arch(
            z, nlags=10
        )

        diagnostics.append({
            "Model": name,
            "LB p-value": lb["lb_pvalue"].iloc[0],
            "LB Squared p-value": lb_squared["lb_pvalue"].iloc[0],
            "ARCH-LM p-value": lm_pvalue
        })

    diagnostics = pd.DataFrame(diagnostics)

    print(diagnostics.round(4))

    # 7. VaR and Expected Shortfall Estimation

    #Gaussian
    forecast = normal_result.forecast(horizon=1)

    print(forecast.mean)
    print(forecast.variance)

    mu = forecast.mean.iloc[-1, 0]

    sigma = np.sqrt(forecast.variance.iloc[-1, 0])

    alpha = 0.01

    q = stats.norm.ppf(alpha)

    var = -mu - sigma * q

    es = -mu + sigma * stats.norm.pdf(q) / alpha

    print("99% VaR:", round(var, 4), "%")
    print("99% ES:", round(es, 4), "%")

    #For All Models
    alpha = 0.01

    risk_forecasts = []

    for name, result in models.items():

        forecast = result.forecast(horizon=1)

        mu = forecast.mean.iloc[-1, 0]

        sigma = np.sqrt(forecast.variance.iloc[-1, 0])

        distribution = result.model.distribution

        params = result.params[
            distribution.parameter_names()
        ].to_numpy()

        q = distribution.ppf(alpha, params)

        tail_mean = distribution.partial_moment(
            1, q, params
        ) / alpha

        var = -mu - sigma * q

        es = -mu - sigma * tail_mean

        risk_forecasts.append({
            "Model": name,
            "Mean": mu,
            "Volatility": sigma,
            "Quantile": q,
            "VaR": var,
            "ES": es
        })
    risk_forecasts = pd.DataFrame(risk_forecasts)

    print(risk_forecasts.round(4))

    # 8. Out-of-Sample Risk Forecasting

    #Forecast
    full_normal = arch_model(
        returns,
        mean="AR",
        lags=2,
        vol="GARCH",
        p=1,
        q=1,
        dist="normal"
    )

    fixed_normal = full_normal.fix(normal_result.params)

    forecast_normal = fixed_normal.forecast(
        horizon=1,
        start=train.index[-1],
        align="target"
    )

    print(forecast_normal.mean.head())
    print(forecast_normal.variance.head())

    mu = forecast_normal.mean["h.1"].reindex(test.index)

    sigma = np.sqrt(
        forecast_normal.variance["h.1"]
    ).reindex(test.index)

    alpha = 0.01

    q = stats.norm.ppf(alpha)

    var_normal = -mu - sigma * q

    es_normal = -mu + sigma * stats.norm.pdf(q) / alpha

    risk_normal = pd.DataFrame({
        "Actual Return": test,
        "Forecast Mean": mu,
        "Forecast Volatility": sigma,
        "VaR": var_normal,
        "ES": es_normal
    }).dropna()

    print(risk_normal.head())

    plt.figure(figsize=(15, 6))

    plt.plot(
        risk_normal["Actual Return"],
        label="Actual Return",
        color="grey",
        alpha=0.5
    )

    plt.plot(
        -risk_normal["VaR"],
        label="99% VaR",
        color="blue"
    )

    plt.plot(
        -risk_normal["ES"],
        label="99% ES",
        color="red"
    )

    plt.title("Gaussian GARCH: Out-of-Sample Risk Forecasts")
    plt.ylabel("Daily Return (%)")
    plt.legend()
    if show_plots:
        plt.show()
    else:
        plt.close()

    models = {
        "Gaussian": normal_result,
        "Student-t": t_result,
        "Skewed Student-t": skewt_result
    }

    distributions = {
        "Gaussian": "normal",
        "Student-t": "t",
        "Skewed Student-t": "skewt"
    }

    alpha = 0.01

    risk_by_model = {}

    for name, result in models.items():

        model = arch_model(
            returns,
            mean="AR",
            lags=2,
            vol="GARCH",
            p=1,
            q=1,
            dist=distributions[name]
        )

        fixed_result = model.fix(result.params)

        forecast = fixed_result.forecast(
            horizon=1,
            start=train.index[-1],
            align="target"
        )

        mu = forecast.mean["h.1"].reindex(test.index)
        sigma = np.sqrt(
            forecast.variance["h.1"]
        ).reindex(test.index)

        distribution = result.model.distribution

        params = result.params[
            distribution.parameter_names()
        ].to_numpy()

        q = distribution.ppf(alpha, params)

        tail_mean = distribution.partial_moment(
            1, q, params
        ) / alpha

        var = -mu - sigma * q
        es = -mu - sigma * tail_mean

        risk_by_model[name] = pd.DataFrame({
            "Actual Return": test,
            "Forecast Mean": mu,
            "Forecast Volatility": sigma,
            "VaR": var,
            "ES": es
        }).dropna()

        print(name)
        print(risk_by_model[name].head().round(4))
        print()

    fig, ax = plt.subplots(
        3, 1,
        figsize=(16, 12),
        sharex=True,
        sharey=True
    )

    for i, (name, risk) in enumerate(risk_by_model.items()):

        ax[i].plot(
            risk["Actual Return"],
            color="grey",
            alpha=0.5,
            label="Actual Return"
        )

        ax[i].plot(
            -risk["VaR"],
            color="blue",
            label="99% VaR"
        )

        ax[i].plot(
            -risk["ES"],
            color="red",
            label="99% ES"
        )

        ax[i].set_title(f"{name}: Out-of-Sample Risk Forecasts")
        ax[i].set_ylabel("Daily Return (%)")
        ax[i].legend()

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    fig, ax = plt.subplots(
        2, 1,
        figsize=(16, 8),
        sharex=True
    )

    for name, risk in risk_by_model.items():

        ax[0].plot(risk["VaR"], label=name)
        ax[1].plot(risk["ES"], label=name)

    ax[0].set_title("99% VaR Comparison")
    ax[0].set_ylabel("VaR (%)")
    ax[0].legend()

    ax[1].set_title("99% Expected Shortfall Comparison")
    ax[1].set_ylabel("ES (%)")
    ax[1].legend()

    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close()

    risk_summary = []

    for name, risk in risk_by_model.items():

        risk_summary.append({
            "Model": name,
            "Observations": len(risk),
            "Average Forecast Mean": risk["Forecast Mean"].mean(),
            "Average Volatility": risk["Forecast Volatility"].mean(),
            "Average VaR": risk["VaR"].mean(),
            "Maximum VaR": risk["VaR"].max(),
            "Average ES": risk["ES"].mean(),
            "Maximum ES": risk["ES"].max()
        })

    risk_summary = pd.DataFrame(risk_summary)

    print(risk_summary.round(4))

    # 9. Backtesting and Model Evaluation

    backtest = []

    for name, risk in risk_by_model.items():

        risk["Exception"] = (
            risk["Actual Return"] < -risk["VaR"]
        )

        n = len(risk)
        exceptions = risk["Exception"].sum()

        backtest.append({
            "Model": name,
            "Observations": n,
            "Expected Exceptions": n * alpha,
            "Actual Exceptions": exceptions,
            "Exception Rate (%)": exceptions / n * 100
        })

    backtest = pd.DataFrame(backtest)

    print(backtest.round(4))

    quantile_results = []

    for name, risk in risk_by_model.items():

        u = risk["Actual Return"] + risk["VaR"]

        loss = np.where(
            u >= 0,
            alpha * u,
            (alpha - 1) * u
        )

        quantile_results.append({
            "Model": name,
            "Quantile Loss": loss.mean()
        })

    quantile_results = pd.DataFrame(quantile_results)

    print(
        quantile_results
        .sort_values("Quantile Loss")
        .round(4)
    )

    es_results = []

    for name, risk in risk_by_model.items():

        exceptions = risk[risk["Exception"]]

        actual_loss = -exceptions["Actual Return"].mean()
        forecast_es = exceptions["ES"].mean()

        es_results.append({
            "Model": name,
            "Exceptions": len(exceptions),
            "Average Actual Loss": actual_loss,
            "Average Forecast ES": forecast_es,
            "ES Gap": actual_loss - forecast_es
        })

    es_results = pd.DataFrame(es_results)

    print(es_results.round(4))

    # 10. Risk Analysis

    risk = risk_by_model["Skewed Student-t"]

    distribution = skewt_result.model.distribution

    params = skewt_result.params[
        distribution.parameter_names()
    ].to_numpy()

    q = distribution.ppf(alpha, params)

    mean_change = -risk["Forecast Mean"].diff().dropna()

    vol_change = -q * risk["Forecast Volatility"].diff().dropna()

    var_change = mean_change + vol_change

    covariance = mean_change.cov(vol_change)

    decomposition = pd.Series({
        "Mean Contribution (%)":
            (mean_change.var() + covariance)
            / var_change.var() * 100,

        "Volatility Contribution (%)":
            (vol_change.var() + covariance)
            / var_change.var() * 100
    })

    print(decomposition.round(4))

    persistence_results = []

    for name, result in models.items():

        a = result.params["alpha[1]"]
        b = result.params["beta[1]"]

        persistence = a + b

        half_life = (
            np.log(0.5) / np.log(persistence)
            if 0 < persistence < 1 else np.nan
        )

        persistence_results.append({
            "Model": name,
            "Alpha": a,
            "Beta": b,
            "Persistence": persistence,
            "Half-Life (Trading Days)": half_life
        })

    persistence_results = pd.DataFrame(persistence_results)

    print(persistence_results.round(4))

    days = np.arange(0, 501)

    plt.figure(figsize=(12, 5))

    for name, result in models.items():

        persistence = (
            result.params["alpha[1]"]
            + result.params["beta[1]"]
        )

        if 0 < persistence < 1:

            shock_remaining = persistence ** days * 100

            plt.plot(days, shock_remaining, label=name)

    plt.axhline(50, color="grey", linestyle="--", label="Half-Life")

    plt.title("Persistence of Volatility Shocks")
    plt.xlabel("Trading Days after Shock")
    plt.ylabel("Remaining Variance Shock (%)")
    plt.legend()
    if show_plots:
        plt.show()
    else:
        plt.close()

    return ar_model, models, backtest, alpha


if __name__ == "__main__":
    run_project()
