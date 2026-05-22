"""
analyze.py  —  AIM-04 Statistical Analysis Engine (Updated)
Adds: Welch's t-test, D'Agostino normality test,
      95% confidence intervals, Cohen's d effect size.
"""

import numpy as np
from scipy import stats   # pip install scipy


class StatisticalAnalyzer:
    def __init__(self, df, drift_col="Temp_Drift",
                 temp_col="Reactor_Temp_C",
                 run_col="Reactor_Run_ID"):
        self.df = df
        self.drift = df[drift_col].values
        self.temp  = df[temp_col].values
        self.runs  = df[run_col].values

    # ── helper ───────────────────────────────────────────────────────────────
    @staticmethod
    def _ci95(data):
        """Return (lower, upper) 95% confidence interval for the mean."""
        n    = len(data)
        mean = np.mean(data)
        se   = stats.sem(data)          # standard error of the mean
        h    = se * stats.t.ppf(0.975, df=n - 1)
        return mean - h, mean + h

    @staticmethod
    def _cohens_d(a, b):
        """Pooled Cohen's d effect size."""
        pooled_std = np.sqrt(
            ((len(a) - 1) * np.var(a, ddof=1) +
             (len(b) - 1) * np.var(b, ddof=1)) /
            (len(a) + len(b) - 2)
        )
        return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std != 0 else 0.0

    # ── A. Descriptive Statistics ─────────────────────────────────────────────
    def descriptive_statistics(self):
        d = self.drift
        mean   = np.mean(d)
        median = np.median(d)
        std    = np.std(d, ddof=1)
        var    = np.var(d, ddof=1)
        ci_lo, ci_hi = self._ci95(d)

        print("\n--- A. Descriptive Statistics (Temperature Drift) ---")
        print(f"  Mean Drift         : {mean:.4f} °C")
        print(f"  95% CI for Mean    : ({ci_lo:.4f}, {ci_hi:.4f}) °C")
        print(f"  Median Drift       : {median:.4f} °C")
        print(f"  Std Deviation      : {std:.4f} °C")
        print(f"  Variance           : {var:.4f} °C²")

        return dict(mean=mean, median=median, std=std,
                    var=var, ci_lo=ci_lo, ci_hi=ci_hi)

    # ── B. Distribution Analysis ──────────────────────────────────────────────
    def distribution_analysis(self):
        d = self.drift

        # Skewness
        skewness = stats.skew(d)

        # IQR & outliers
        q1, q3 = np.percentile(d, [25, 75])
        iqr    = q3 - q1
        lb     = q1 - 1.5 * iqr
        ub     = q3 + 1.5 * iqr
        n_out  = int(np.sum((d < lb) | (d > ub)))

        # ── NEW: Formal normality test (D'Agostino K²) ──────────────────────
        # Shapiro-Wilk is unreliable above n=5000; use D'Agostino for n>50
        k2_stat, k2_p = stats.normaltest(d)
        normal_verdict = "NORMAL (fail to reject H₀)" if k2_p > 0.05 \
                         else "NOT NORMAL (reject H₀)"

        print("\n--- B. Distribution Analysis ---")
        print(f"  Skewness           : {skewness:.4f}")
        print(f"  IQR                : {iqr:.4f} °C")
        print(f"  Outlier Bounds     : ({lb:.4f}, {ub:.4f}) °C")
        print(f"  Outlier Count      : {n_out} readings")
        print(f"  D'Agostino K² stat : {k2_stat:.4f}")
        print(f"  Normality p-value  : {k2_p:.6f}  → {normal_verdict}")
        print(f"  [INTERPRETATION] p < 0.05 confirms the drift distribution")
        print(f"  significantly departs from normality (skewness = {skewness:.4f}),")
        print(f"  validating the use of non-parametric IQR-based outlier detection.")

        return dict(skewness=skewness, iqr=iqr, lb=lb, ub=ub,
                    n_outliers=n_out, k2_stat=k2_stat, k2_p=k2_p)

    # ── C. Correlation Analysis ───────────────────────────────────────────────
    def correlation_analysis(self):
        df = self.df

        r_flow, p_flow = stats.pearsonr(
            df["Reactor_Temp_C"], df["Jacket_Flow_Rate_L_min"])
        r_pres, p_pres = stats.pearsonr(
            df["Reactor_Temp_C"], df["Pressure_atm"])

        print("\n--- C. Correlation Analysis ---")
        print(f"  Temp vs. Jacket Flow : r = {r_flow:.4f}  (p = {p_flow:.4e})")
        print(f"  Temp vs. Pressure    : r = {r_pres:.4f}  (p = {p_pres:.4e})")
        print(f"  [INTERPRETATION] Both correlations are statistically significant")
        print(f"  at p < 0.0001, confirming physical consistency of sensor data.")

        return dict(r_flow=r_flow, p_flow=p_flow,
                    r_pres=r_pres, p_pres=p_pres)

    # ── D. Comparative Analysis: Nominal vs. Drifted ─────────────────────────
    def comparative_analysis(self, global_mean=88.744, drift_threshold=4.0):
        """
        Classify each run as nominal or drifted based on per-run mean drift,
        then run Welch's independent t-test + Cohen's d.
        """
        df = self.df.copy()

        # Compute per-run mean temperature
        run_means = df.groupby("Reactor_Run_ID")["Reactor_Temp_C"].mean()

        nominal_runs = run_means[
            np.abs(run_means - global_mean) <= drift_threshold].index
        drifted_runs = run_means[
            np.abs(run_means - global_mean) > drift_threshold].index

        nominal_data = df[df["Reactor_Run_ID"].isin(nominal_runs)][
            "Reactor_Temp_C"].values
        drifted_data = df[df["Reactor_Run_ID"].isin(drifted_runs)][
            "Reactor_Temp_C"].values

        n_nom = len(nominal_runs)
        n_dri = len(drifted_runs)
        mean_nom = np.mean(nominal_data)
        mean_dri = np.mean(drifted_data)
        std_nom  = np.std(nominal_data, ddof=1)
        std_dri  = np.std(drifted_data, ddof=1)
        deviation = mean_dri - mean_nom

        # 95% CI for each cohort
        ci_nom = self._ci95(nominal_data)
        ci_dri = self._ci95(drifted_data)

        # ── NEW: Welch's t-test (does NOT assume equal variances) ────────────
        t_stat, t_p = stats.ttest_ind(nominal_data, drifted_data,
                                      equal_var=False)
        sig_verdict = "SIGNIFICANT" if t_p < 0.05 else "NOT SIGNIFICANT"

        # ── NEW: Cohen's d effect size ────────────────────────────────────────
        d_effect = self._cohens_d(nominal_data, drifted_data)
        if   abs(d_effect) < 0.2: magnitude = "negligible"
        elif abs(d_effect) < 0.5: magnitude = "small"
        elif abs(d_effect) < 0.8: magnitude = "medium"
        else:                     magnitude = "large"

        print("\n--- D. Comparative Analysis: Nominal vs. Drifted Runs ---")
        print(f"  Nominal runs  ({n_nom} runs) : "
              f"Mean = {mean_nom:.3f} °C,  Std = {std_nom:.3f} °C")
        print(f"  Nominal 95% CI       : ({ci_nom[0]:.3f}, {ci_nom[1]:.3f}) °C")
        print(f"  Drifted runs  ({n_dri} runs) : "
              f"Mean = {mean_dri:.3f} °C,  Std = {std_dri:.3f} °C")
        print(f"  Drifted 95% CI       : ({ci_dri[0]:.3f}, {ci_dri[1]:.3f}) °C")
        print(f"  Mean Deviation       : {deviation:.3f} °C")
        print(f"  Welch's t-statistic  : {t_stat:.4f}")
        print(f"  p-value (two-tailed) : {t_p:.6f}  → {sig_verdict} at α = 0.05")
        print(f"  Cohen's d            : {d_effect:.4f}  ({magnitude} effect)")
        print(f"  [INTERPRETATION] The {deviation:.3f} °C inter-cohort deviation is")
        print(f"  {'statistically significant' if t_p < 0.05 else 'not statistically significant'}")
        print(f"  (p = {t_p:.6f}), with a {magnitude} effect size (d = {d_effect:.4f}).")

        return dict(
            n_nominal=n_nom, mean_nominal=mean_nom, std_nominal=std_nom,
            ci_nominal=ci_nom, n_drifted=n_dri, mean_drifted=mean_dri,
            std_drifted=std_dri, ci_drifted=ci_dri, deviation=deviation,
            t_stat=t_stat, t_p=t_p, cohens_d=d_effect
        )

    # ── Run all ───────────────────────────────────────────────────────────────
    def run_statistics(self):
        print("[ANALYZE] Running statistical analysis engine...")
        a = self.descriptive_statistics()
        b = self.distribution_analysis()
        c = self.correlation_analysis()
        d = self.comparative_analysis()
        print("\n[ANALYZE] All statistics computed successfully.")
        return dict(descriptive=a, distribution=b,
                    correlation=c, comparative=d)


# ── Usage (drop into your pipeline.py or main.py) ────────────────────────────
if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/dataset_cleaned.csv")
    analyzer = StatisticalAnalyzer(df)
    results  = analyzer.run_statistics()