"""Generate reproducible EDA outputs for the Give Me Some Credit training set."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "cs-training.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"
FIGURE_DIR = OUTPUT_DIR / "figures"
TARGET = "SeriousDlqin2yrs"
ID_COLUMN = "Unnamed: 0"


BUSINESS_BINS = {
    "age": ([-np.inf, 25, 35, 45, 55, 65, 75, np.inf],
            ["<=25", "26-35", "36-45", "46-55", "56-65", "66-75", ">75"]),
    "RevolvingUtilizationOfUnsecuredLines": (
        [-np.inf, 0, 0.1, 0.3, 0.5, 0.8, 1, np.inf],
        ["0", "(0,0.1]", "(0.1,0.3]", "(0.3,0.5]", "(0.5,0.8]", "(0.8,1]", ">1"],
    ),
    "DebtRatio": ([-np.inf, 0, 0.2, 0.4, 0.6, 1, 5, np.inf],
                  ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,1]", "(1,5]", ">5"]),
    "MonthlyIncome": ([-np.inf, 0, 3000, 5000, 8000, 12000, np.inf],
                      ["0", "(0,3k]", "(3k,5k]", "(5k,8k]", "(8k,12k]", ">12k"]),
    "NumberOfOpenCreditLinesAndLoans": ([-np.inf, 0, 3, 6, 10, 15, np.inf],
                                        ["0", "1-3", "4-6", "7-10", "11-15", ">15"]),
    "NumberRealEstateLoansOrLines": ([-np.inf, 0, 1, 2, 3, 5, np.inf],
                                     ["0", "1", "2", "3", "4-5", ">5"]),
    "NumberOfDependents": ([-np.inf, 0, 1, 2, 3, 5, np.inf],
                           ["0", "1", "2", "3", "4-5", ">5"]),
}

PAST_DUE_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def save_plot(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def bad_rate_table(data: pd.DataFrame, feature: str) -> pd.DataFrame:
    bins, labels = BUSINESS_BINS[feature]
    bucket = pd.cut(data[feature], bins=bins, labels=labels, include_lowest=True)
    bucket = bucket.cat.add_categories(["Missing"]).fillna("Missing")
    table = (
        data.assign(bucket=bucket)
        .groupby("bucket", observed=True, sort=True)[TARGET]
        .agg(sample_count="size", bad_count="sum", bad_rate="mean")
        .reset_index()
    )
    table.insert(0, "feature", feature)
    return table


def past_due_table(data: pd.DataFrame, feature: str) -> pd.DataFrame:
    values = data[feature]
    bucket_order = ["0", "1", "2", "3-5", "6-95", "96/98 abnormal", ">98"]
    bucket = pd.Categorical(
        np.select(
            [values.eq(0), values.eq(1), values.eq(2), values.between(3, 5),
             values.between(6, 95), values.isin([96, 98])],
            ["0", "1", "2", "3-5", "6-95", "96/98 abnormal"],
            default=">98",
        ),
        categories=bucket_order,
        ordered=True,
    )
    table = (
        data.assign(bucket=bucket)
        .groupby("bucket", observed=True, sort=True)[TARGET]
        .agg(sample_count="size", bad_count="sum", bad_rate="mean")
        .reset_index()
    )
    table.insert(0, "feature", feature)
    return table


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(TRAIN_PATH).drop(columns=[ID_COLUMN])
    features = [column for column in data.columns if column != TARGET]

    summary_rows = []
    for feature in features:
        values = data[feature]
        summary_rows.append({
            "feature": feature,
            "dtype": str(values.dtype),
            "missing_count": int(values.isna().sum()),
            "missing_rate": float(values.isna().mean()),
            "unique_count": int(values.nunique(dropna=True)),
            "min": float(values.min()),
            "p01": float(values.quantile(0.01)),
            "median": float(values.median()),
            "p99": float(values.quantile(0.99)),
            "max": float(values.max()),
            "spearman_with_target": float(values.corr(data[TARGET], method="spearman")),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "feature_summary.csv", index=False, encoding="utf-8-sig")

    missing_rows = []
    for feature in features:
        if data[feature].isna().any():
            for state, subset in data.groupby(data[feature].isna()):
                missing_rows.append({
                    "feature": feature,
                    "group": "Missing" if state else "Observed",
                    "sample_count": int(len(subset)),
                    "bad_rate": float(subset[TARGET].mean()),
                })
    missing_effect = pd.DataFrame(missing_rows)
    missing_effect.to_csv(OUTPUT_DIR / "missing_effect.csv", index=False, encoding="utf-8-sig")

    binned = pd.concat(
        [bad_rate_table(data, feature) for feature in BUSINESS_BINS]
        + [past_due_table(data, feature) for feature in PAST_DUE_COLUMNS],
        ignore_index=True,
    )
    binned.to_csv(OUTPUT_DIR / "binned_bad_rates.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="whitegrid", font_scale=0.9)
    plt.figure(figsize=(6.2, 4.2))
    counts = data[TARGET].value_counts().sort_index()
    ax = sns.barplot(x=["Good (0)", "Bad (1)"], y=counts.values, hue=["Good", "Bad"],
                     palette=["#4C78A8", "#E45756"], legend=False)
    ax.set(title="Target distribution", xlabel="", ylabel="Sample count")
    for index, value in enumerate(counts.values):
        ax.text(index, value, f"{value:,}\n({value / len(data):.2%})", ha="center", va="bottom")
    save_plot("target_distribution.png")

    missing_plot = summary.loc[summary.missing_rate.gt(0)].sort_values("missing_rate")
    plt.figure(figsize=(8, 3.8))
    ax = sns.barplot(data=missing_plot, x="missing_rate", y="feature", color="#F2CF5B")
    ax.set(title="Missing rate by feature", xlabel="Missing rate", ylabel="")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    save_plot("missing_rates.png")

    for feature, filename, title in [
        ("age", "age_bad_rate.png", "Bad rate decreases with age"),
        ("RevolvingUtilizationOfUnsecuredLines", "utilization_bad_rate.png", "Bad rate by revolving utilization"),
        ("NumberOfTimes90DaysLate", "late_90_bad_rate.png", "Bad rate by 90+ days-past-due count"),
    ]:
        plot_data = binned.loc[binned.feature.eq(feature)].copy()
        plt.figure(figsize=(8, 4.2))
        ax = sns.barplot(data=plot_data, x="bucket", y="bad_rate", color="#E45756")
        ax.set(title=title, xlabel="Bucket", ylabel="Bad rate")
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.tick_params(axis="x", rotation=25)
        save_plot(filename)

    report = f"""# Give Me Some Credit - EDA findings

## Dataset health

- Rows: {len(data):,}; predictors: {len(features)}; bad rate: {data[TARGET].mean():.3%}.
- MonthlyIncome missing: {data.MonthlyIncome.isna().mean():.3%}.
- NumberOfDependents missing: {data.NumberOfDependents.isna().mean():.3%}.
- age=0 records: {(data.age == 0).sum():,}.
- 96/98 abnormal codes in each past-due field: {data[PAST_DUE_COLUMNS[0]].isin([96, 98]).sum():,}.

## Modelling implications

- Preserve the raw files; remove only the row-number column during loading.
- Fit missing-value treatment on the training split only to avoid leakage.
- Treat 96/98 past-due values as a dedicated category before WOE binning.
- Do not blindly cap DebtRatio at 1; values above 1 are common and require joint interpretation with income missingness.
- Use monotonic or supervised binning next; the business buckets here are diagnostic, not final scorecard bins.
"""
    (OUTPUT_DIR / "eda_report.md").write_text(report, encoding="utf-8")

    print(f"EDA complete: {OUTPUT_DIR}")
    print(summary.sort_values("spearman_with_target", key=lambda s: s.abs(), ascending=False)
          [["feature", "missing_rate", "spearman_with_target"]].to_string(index=False))


if __name__ == "__main__":
    main()
