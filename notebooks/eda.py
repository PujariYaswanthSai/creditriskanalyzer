from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

from IPython.display import display

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists() and (PROJECT_ROOT.parent / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_PATH = PROJECT_ROOT / "data" / "application_train.csv"
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Could not find {DATA_PATH}. Run the notebook from the project root or ensure the data folder is populated.")

df = pd.read_csv(DATA_PATH)

def plot_category_distribution(frame: pd.DataFrame, column: str, ax: plt.Axes) -> None:
    order = frame[column].fillna("Missing").value_counts().index
    sns.countplot(data=frame.assign(**{column: frame[column].fillna("Missing")}), x=column, order=order, ax=ax, color="#4472C4")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)

def plot_default_rate_by_category(frame: pd.DataFrame, column: str, ax: plt.Axes) -> None:
    grouped = (
        frame.assign(**{column: frame[column].fillna("Missing")})
        .groupby(column, dropna=False)["TARGET"]
        .mean()
        .sort_values(ascending=False)
    )
    sns.barplot(x=grouped.index.astype(str), y=grouped.values, ax=ax, color="#2E8B57")
    ax.set_title(f"Default rate by {column}")
    ax.set_xlabel("")
    ax.set_ylabel("Default rate")
    ax.tick_params(axis="x", rotation=30)

def plot_default_rate_line(frame: pd.DataFrame, bucket_column: str, ax: plt.Axes, title: str) -> None:
    grouped = frame.groupby(bucket_column, dropna=False)["TARGET"].mean()
    sns.barplot(x=grouped.index.astype(str), y=grouped.values, ax=ax, color="#C55A11")
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Default rate")
    ax.tick_params(axis="x", rotation=30)

print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
display(df.dtypes.to_frame(name="dtype"))

sample_size = min(len(df), 2000)
msno.matrix(df.sample(sample_size, random_state=42) if sample_size < len(df) else df)
plt.title("Missing Value Matrix")
plt.tight_layout()
plt.show()

missing_pct = df.isna().mean().sort_values(ascending=False) * 100
ax = missing_pct.plot(kind="bar", figsize=(18, 6), color="#4C78A8")
ax.set_title("Percentage of Missing Values by Column")
ax.set_ylabel("Missing (%)")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

target_counts = df["TARGET"].value_counts().sort_index()
imbalance_ratio = target_counts.max() / target_counts.min() if target_counts.min() else np.nan

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=target_counts.index.astype(str), y=target_counts.values, ax=ax, color="#3B82F6")
ax.set_title("TARGET Distribution")
ax.set_xlabel("TARGET")
ax.set_ylabel("Count")
for index, value in enumerate(target_counts.values):
    ax.text(index, value, f"{value:,}", ha="center", va="bottom")
plt.tight_layout()
plt.show()

print(f"Class imbalance ratio (majority/minority): {imbalance_ratio:.2f}:1")
print(f"Default rate: {df['TARGET'].mean():.2%}")

demographic_columns = ["CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]
fig, axes = plt.subplots(len(demographic_columns), 1, figsize=(14, 12))
for axis, column in zip(axes, demographic_columns):
    plot_category_distribution(df, column, axis)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(len(demographic_columns), 1, figsize=(14, 12))
for axis, column in zip(axes, demographic_columns):
    plot_default_rate_by_category(df, column, axis)
plt.tight_layout()
plt.show()

financial_columns = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
fig, axes = plt.subplots(1, len(financial_columns), figsize=(18, 5))
for axis, column in zip(axes, financial_columns):
    sns.histplot(data=df, x=column, bins=50, kde=True, ax=axis, color="#7C3AED")
    axis.set_title(f"Distribution of {column}")
    axis.ticklabel_format(style="plain", axis="x")
plt.tight_layout()
plt.show()

numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
corr_with_target = df[numeric_columns].corr(numeric_only=True)["TARGET"].drop("TARGET").abs().sort_values(ascending=False)
top_features = corr_with_target.head(20).index.tolist()
corr_frame = df[top_features + ["TARGET"]].corr(numeric_only=True)[["TARGET"]].sort_values(by="TARGET", ascending=False)

fig, ax = plt.subplots(figsize=(8, 10))
sns.heatmap(corr_frame, annot=True, cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
ax.set_title("Top 20 Numeric Features vs TARGET")
plt.tight_layout()
plt.show()

employment_years = (-df["DAYS_EMPLOYED"].replace(365243, np.nan)) / 365.0
employment_bucket = pd.cut(
    employment_years,
    bins=[0, 1, 3, 5, 10, np.inf],
    labels=["0-1 years", "1-3 years", "3-5 years", "5-10 years", "10+ years"],
    include_lowest=True,
)

employment_frame = df.assign(DAYS_EMPLOYED_BUCKET=employment_bucket)

fig, ax = plt.subplots(figsize=(10, 5))
plot_default_rate_by_category(employment_frame, "DAYS_EMPLOYED_BUCKET", ax)
ax.set_title("Default Rate by DAYS_EMPLOYED Buckets")
plt.tight_layout()
plt.show()

ext_source_columns = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
fig, axes = plt.subplots(1, len(ext_source_columns), figsize=(18, 5))
for axis, column in zip(axes, ext_source_columns):
    source_frame = df[[column, "TARGET"]].dropna().copy()
    source_frame["quartile"] = pd.qcut(source_frame[column], 4, duplicates="drop")
    rates = source_frame.groupby("quartile", observed=False)["TARGET"].mean()
    sns.barplot(x=rates.index.astype(str), y=rates.values, ax=axis, color="#D97706")
    axis.set_title(f"Default Rate by {column} Quartiles")
    axis.set_xlabel("")
    axis.set_ylabel("Default rate")
    axis.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()

total_columns = df.shape[1]
numeric_cols = df.select_dtypes(include=[np.number]).shape[1]
categorical_cols = df.select_dtypes(exclude=[np.number]).shape[1]
columns_gt_50_missing = df.columns[df.isna().mean() > 0.5].tolist()
duplicate_rows = int(df.duplicated().sum())

quality_summary = pd.DataFrame([
    {
        "Metric": "Total columns",
        "Value": total_columns,
    },
    {
        "Metric": "Numeric cols",
        "Value": numeric_cols,
    },
    {
        "Metric": "Categorical cols",
        "Value": categorical_cols,
    },
    {
        "Metric": "Columns with >50% missing",
        "Value": len(columns_gt_50_missing),
    },
    {
        "Metric": "Duplicate rows",
        "Value": duplicate_rows,
    },
])

display(quality_summary)

if columns_gt_50_missing:
    display(pd.DataFrame({"Columns with >50% missing": columns_gt_50_missing}))
