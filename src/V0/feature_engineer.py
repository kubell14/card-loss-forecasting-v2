# src/feature_engineer.py

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

# ----------------------------------------
# Optimized Rolling Feature Creation
# ----------------------------------------
def rolling_features(df, group_key, cols, windows):
    """
    Generate rolling mean, std, and month-over-month deltas for select features.
    Optimized to avoid DataFrame fragmentation by concatenating all new columns once.
    """
    features_list = []

    for col in cols:
        print(f"Generating rolling features for {col}...")
        g = df.groupby(group_key)[col]
        for w in windows:
            features_list.append(
                g.transform(lambda x: x.rolling(w, min_periods=1).mean())
                  .rename(f"{col}_rollmean_{w}m")
            )
            features_list.append(
                g.transform(lambda x: x.rolling(w, min_periods=1).std())
                  .rename(f"{col}_rollstd_{w}m")
            )
        # MoM diff
        features_list.append(
            g.diff().rename(f"{col}_delta_1m")
        )

    # Concat all generated features at once
    feats_df = pd.concat(features_list, axis=1)
    return pd.concat([df.reset_index(drop=True), feats_df.reset_index(drop=True)], axis=1)


# ----------------------------------------
# Utilization Features
# ----------------------------------------
def utilization_features(df):
    """Compute utilization ratio and short/medium-term trends."""
    if "total_principal_balance" in df.columns and "credit_line_amount" in df.columns:
        df["utilization"] = df["total_principal_balance"] / (df["credit_line_amount"] + 1e-6)
        df["util_trend_3m"] = df.groupby("cc_account_id")["utilization"] \
                                .transform(lambda x: x.rolling(3, min_periods=1).mean())
        df["util_trend_6m"] = df.groupby("cc_account_id")["utilization"] \
                                .transform(lambda x: x.rolling(6, min_periods=1).mean())
    return df


# ----------------------------------------
# Account Aging Features
# ----------------------------------------
def account_age_features(df):
    """Compute account age features."""
    df["months_since_open"] = df["Month on Book"]
    if "delinquency_bucket" in df.columns:
        df["months_since_dq"] = df.groupby("cc_account_id")["delinquency_bucket"] \
                                  .transform(lambda x: (x != "1. Current").cumsum())
    return df


# ----------------------------------------
# Merge Macroeconomic Data
# ----------------------------------------
def merge_macro(df, macro_df):
    """Merge macro variables by month_date (if provided)."""
    if macro_df is not None and "month_date" in df.columns and "month_date" in macro_df.columns:
        df = df.merge(macro_df, on="month_date", how="left")
    return df


# ----------------------------------------
# Main Feature Engineering Pipeline
# ----------------------------------------
def engineer_features(df, macro_df=None, label_col="delinquency_bucket", top_k=None):
    """
    Industry-standard credit card loss forecasting feature engineering pipeline.
    - Auto-detects all numeric columns
    - Creates rolling stats, utilization, account aging features
    - Optionally merges macro data
    - Optionally selects top_k features based on mutual info
    - Returns processed DataFrame, selected features, and scaler
    """

    # Ensure sort order for time features
    df = df.sort_values(["cc_account_id", "Month on Book"])

    # Auto-detect numeric cols excluding IDs/labels
    base_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    remove_cols = ["cc_account_id", "Month on Book", "delinquency_bucket", "calendar_month"]
    if label_col in df.columns:
        remove_cols.append(label_col)
    base_numeric = [col for col in base_numeric if col not in remove_cols]

    # Rolling features (optimized to avoid fragmentation)
    # print("Generating rolling features...")
    # df = rolling_features(df, group_key="cc_account_id", cols=base_numeric, windows=[3, 6])
    # print("Rolling features generated")

    # Utilization
    df = utilization_features(df)
    print("Utilization features generated")

    # Account aging
    df = account_age_features(df)
    print("Account aging features generated")

    # Merge macroeconomic data if provided
    df = merge_macro(df, macro_df)

    # Encode labels if present
    if label_col in df.columns:
        df["delinquency_bucket"] = df[label_col].astype("category").cat.codes

    # Determine full numeric features list (excluding IDs and target)
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f not in ["cc_account_id", "Month on Book", "delinquency_bucket", "calendar_month"]]

    # Optional feature selection
    if top_k is not None and label_col in df.columns:
        X = df[numeric_features].fillna(0)
        y = df["delinquency_bucket"]
        mi_scores = mutual_info_classif(X, y, discrete_features=False)
        mi_df = pd.DataFrame({"feature": numeric_features, "score": mi_scores})
        mi_df = mi_df.sort_values("score", ascending=False)
        selected_features = mi_df.head(top_k)["feature"].tolist()
    else:
        selected_features = numeric_features

    # Fill NaNs + scale
    df[selected_features] = df[selected_features].fillna(0)
    scaler = StandardScaler()
    df[selected_features] = scaler.fit_transform(df[selected_features])
    print(f"Feature engineering complete.")

    return df, selected_features, scaler

