# src/validator.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.calibration import calibration_curve
import os

# --------------------------------------------
# Single-stage binary ROC metrics + plot
# --------------------------------------------
def binary_metrics(y_true, y_prob, plot_name):
    auc = roc_auc_score(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    os.makedirs("outputs/validation/", exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC={auc:.2f}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(f"outputs/validation/{plot_name}_roc.png")
    plt.close()

    print(f"[Binary ROC] AUC-ROC: {auc:.3f} (saved {plot_name}_roc.png)")

# --------------------------------------------
# Multiclass metrics + per-class ROC
# --------------------------------------------
def multiclass_metrics(y_true, y_pred, y_prob, n_classes, plot_name):
    os.makedirs("outputs/validation/", exist_ok=True)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"[Multiclass] Accuracy: {acc:.3f}; Precision: {prec:.3f}; Recall: {recall:.3f}; F1: {f1:.3f}")

    plt.figure(figsize=(6, 6))
    for c in range(n_classes):
        y_true_bin = (y_true == c).astype(int)
        try:
            auc = roc_auc_score(y_true_bin, y_prob[:, c])
            fpr, tpr, _ = roc_curve(y_true_bin, y_prob[:, c])
            plt.plot(fpr, tpr, label=f"Stage {c+1} (AUC={auc:.2f})")
        except:
            continue

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multiclass ROC Curves (One-vs-Rest)")
    plt.legend()
    plt.savefig(f"outputs/validation/{plot_name}_multiclass_roc.png")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.title("Confusion Matrix")
    plt.ylabel("Actual Stage")
    plt.xlabel("Predicted Stage")
    plt.savefig(f"outputs/validation/{plot_name}_cmatrix.png")
    plt.close()

# --------------------------------------------
# Calibration curve
# --------------------------------------------
def calibration_curve_plot(y_true, y_prob, plot_name):
    os.makedirs("outputs/validation/", exist_ok=True)

    frac_pos, mean_pred_val = calibration_curve(y_true, y_prob, n_bins=10)
    plt.figure(figsize=(6, 6))
    plt.plot(mean_pred_val, frac_pos, "s-", label="Model")
    plt.plot([0, 1], [0, 1], 'k:', label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Value")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.savefig(f"outputs/validation/{plot_name}_calibration.png")
    plt.close()

    print(f"[Calibration] Saved {plot_name}_calibration.png")

# --------------------------------------------
# Backtest: cumulative default rate over time
# --------------------------------------------
def backtest_cumulative_default(y_true, y_pred_prob, time_cols, output_name):
    os.makedirs("outputs/backtests/", exist_ok=True)

    df = pd.DataFrame({'true': y_true, 'pred': y_pred_prob, 'month': time_cols})
    actual = df.groupby('month')['true'].mean().cumsum()
    pred = df.groupby('month')['pred'].mean().cumsum()

    plt.figure(figsize=(8, 6))
    plt.plot(actual.index, actual.values, label="Actual", marker='o')
    plt.plot(pred.index, pred.values, label="Predicted", marker='x')
    plt.xlabel("Months on Book")
    plt.ylabel("Cumulative Rate")
    plt.title("Backtest: Actual vs Predicted Cumulative Rate")
    plt.legend()
    plt.savefig(f"outputs/backtests/{output_name}_backtest.png")
    plt.close()

    print(f"[Backtest] Saved outputs/backtests/{output_name}_backtest.png")

# --------------------------------------------
# Batch backtest for a single stage
# --------------------------------------------
def batch_backtest(actuals_df, preds_df, delinquency_bucket="Charged-off", acct_col="cc_account_id",
                   month_col="Month on Book", output_prefix="batch"):
    """
    Run a portfolio-wide backtest for a specific target stage.
    """
    if delinquency_bucket not in preds_df.columns:
        raise ValueError(f"Target stage '{delinquency_bucket}' not found in predictions DataFrame.")

    # Merge actuals and predictions
    merged_df = pd.merge(
        actuals_df[[acct_col, month_col, "delinquency_bucket"]],
        preds_df[[acct_col, month_col, delinquency_bucket]],
        on=[acct_col, month_col],
        how="inner"
    )

    merged_df["actual_binary"] = (merged_df["delinquency_bucket"] == delinquency_bucket).astype(int)
    merged_df.rename(columns={delinquency_bucket: "predicted_prob"}, inplace=True)

    print(f"[Batch Backtest] {merged_df[acct_col].nunique()} accounts, "
          f"{merged_df.shape[0]} account-months, target stage='{delinquency_bucket}'")

    backtest_cumulative_default(
        merged_df["actual_binary"],
        merged_df["predicted_prob"],
        merged_df[month_col],
        output_name=f"{output_prefix}_{delinquency_bucket.replace(' ', '_')}"
    )

# --------------------------------------------
# NEW: Multi-stage batch backtest
# --------------------------------------------
def multi_stage_batch_backtest(actuals_df, preds_df, acct_col="cc_account_id",
                               month_col="Month on Book", output_prefix="batch_all"):
    """
    Run cumulative backtests for ALL stages found in the predictions DataFrame.
    This assumes stage columns in preds_df are named exactly as in delinquency_bucket values.
    """
    stage_cols = [col for col in preds_df.columns if col not in [acct_col, month_col]]

    print(f"[Multi-Stage Backtest] Found {len(stage_cols)} predicted stages")

    for stage in stage_cols:
        try:
            batch_backtest(
                actuals_df,
                preds_df,
                delinquency_bucket=stage,
                acct_col=acct_col,
                month_col=month_col,
                output_prefix=output_prefix
            )
        except Exception as e:
            print(f"[WARN] Skipping stage '{stage}' due to error: {e}")


def calculate_psi(expected, actual, buckets=10):
    """Calculate the PSI between two distributions (expected: train, actual: val/test/prod)."""
    def get_bin_counts(data, bins):
        counts, _ = np.histogram(data, bins=bins)
        return counts

    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < buckets + 1:
        breakpoints = np.linspace(np.min(expected), np.max(expected), buckets + 1)

    expected_counts = get_bin_counts(expected, breakpoints)
    actual_counts = get_bin_counts(actual, breakpoints)
    expected_perc = expected_counts / max(np.sum(expected_counts), 1e-6)
    actual_perc = actual_counts / max(np.sum(actual_counts), 1e-6)
    expected_perc = np.where(expected_perc==0, 1e-6, expected_perc)
    actual_perc = np.where(actual_perc==0, 1e-6, actual_perc)
    psi = np.sum((expected_perc - actual_perc) * np.log(expected_perc / actual_perc))
    return psi

def save_psi_results(psi_dict, csv_path):
    """Save a dictionary of PSI results to CSV."""
    df_psi = pd.DataFrame(list(psi_dict.items()), columns=["Variable", "PSI"])
    df_psi.to_csv(csv_path, index=False)
    print(f"[✅] PSI results saved to {csv_path}")