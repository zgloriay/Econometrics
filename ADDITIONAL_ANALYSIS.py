# ECON 9505: Additional Statistical Analysis
# Run this script in the same directory as PROJECT.py.
# It fits the original models and calculates the supplementary diagnostics.

import pandas as pd
from scipy import stats
from scipy.special import xlogy


def run_additional_analysis(ar_model, models, backtest, alpha):
    # 4. Baseline Residual Diagnostics: Jarque-Bera Normality Test
    jb, p_value, skewness, kurtosis = ar_model.test_normality(
        method="jarquebera"
    )[0]
    print("AR(2) Residual Normality Test")
    print(pd.Series({
        "Jarque-Bera statistic": jb,
        "p-value": p_value,
        "Skewness": skewness,
        "Kurtosis": kurtosis,
    }).to_string())

    # 6. Alternative Innovation Distributions: Model Comparison
    fit_comparison = pd.DataFrame([
        {"Model": name, "Log likelihood": result.loglikelihood,
         "AIC": result.aic, "BIC": result.bic}
        for name, result in models.items()
    ]).sort_values("BIC").reset_index(drop=True)
    print(fit_comparison.round(1).to_string(index=False))

    # 9. Backtesting and Model Evaluation: Formal VaR Coverage
    coverage_rows = []
    for row in backtest.to_dict("records"):
        n_obs = int(row["Observations"])
        k = int(row["Actual Exceptions"])
        observed = k / n_obs
        lr_uc = 2 * (xlogy(k, observed / alpha)
                     + xlogy(n_obs - k, (1 - observed) / (1 - alpha)))
        coverage_rows.append({
            "Model": row["Model"], "Exceptions": k,
            "Rate (%)": 100 * observed,
            "Exact binomial p": stats.binomtest(k, n_obs, alpha).pvalue,
            "Kupiec LR": lr_uc, "Kupiec p": stats.chi2.sf(lr_uc, 1),
        })
    coverage = pd.DataFrame(coverage_rows)
    print(coverage.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    return fit_comparison, coverage


if __name__ == "__main__":
    from PROJECT import run_project

    ar_model, models, backtest, alpha = run_project(show_plots=False)
    run_additional_analysis(ar_model, models, backtest, alpha)
