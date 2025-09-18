# src/forecast.py

import torch
import pandas as pd
import numpy as np
import pickle
from config import *
from model import RNNLSTMHybrid
from feature_engineer import engineer_features
from sequence_generator_old import generate_sequences
import os

def forecast_batch(input_df, months_ahead=SEQ_LENGTH):
    """
    Forecast multiple accounts at once for months_ahead months into the future.
    Returns combined DataFrame of forecasts for all accounts.
    """

    # -----------------------------
    # 1. Load scaler & trained model
    # -----------------------------
    with open("outputs/scaler.pkl", "rb") as f:
        scaler, feature_cols = pickle.load(f)

    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    model.load_state_dict(torch.load("outputs/model.pth", map_location=DEVICE))
    model.eval()

    # -----------------------------
    # 2. Feature Engineering
    # -----------------------------
    df_eng, _, _ = engineer_features(input_df, macro_df=None, top_k=None)

    # Make sure all training features exist
    for col in feature_cols:
        if col not in df_eng.columns:
            df_eng[col] = 0

    df_eng = df_eng.sort_values(["cc_account_id", "Month on Book"])

    results_all = []

    # -----------------------------
    # 3. Process each account
    # -----------------------------
    accounts = df_eng["cc_account_id"].unique()
    for acct_id in accounts:
        acct_df = df_eng[df_eng["cc_account_id"] == acct_id].copy()

        last_month = int(acct_df["Month on Book"].max())

        # Create padded sequence for this account
        X_acct, _ = generate_sequences(acct_df, seq_length=months_ahead, feature_cols=feature_cols,
                                       label_col=None, n_stages=N_STAGES)

        # Inference
        with torch.no_grad():
            preds = model(torch.tensor(X_acct).to(DEVICE)).cpu().numpy()[0]  # shape: [T, N_STAGES]

        # Normalize to ensure sum-to-1 per month
        preds = preds / preds.sum(axis=1, keepdims=True)

        # Store each month’s probabilities
        for i in range(months_ahead):
            rec = {"cc_account_id": acct_id, "Month on Book": last_month + 1 + i}
            for stage_idx in range(N_STAGES):
                rec[f"Stage_{stage_idx+1}"] = round(float(preds[i, stage_idx]), 6)
            results_all.append(rec)

    return pd.DataFrame(results_all)


if __name__ == "__main__":
    # Example: forecast for all accounts in new issuance cohort
    new_df = pd.read_csv("data/new_accounts.csv")
    os.makedirs("outputs/forecasts/", exist_ok=True)

    forecast_df = forecast_batch(new_df, months_ahead=SEQ_LENGTH)
    forecast_path = "outputs/forecasts/batch_forecast.csv"
    forecast_df.to_csv(forecast_path, index=False)

    print(f"[✅] Forecasts for {forecast_df['cc_account_id'].nunique()} accounts saved to {forecast_path}")
    print(forecast_df.head(15))
