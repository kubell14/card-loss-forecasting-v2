# src/trainer.py

import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import pickle
from imblearn.over_sampling import ADASYN
from config import *
from model import RNNLSTMHybrid
from sequence_generator_old import generate_sequences
from feature_engineer import engineer_features
from validator import (
    multiclass_metrics,
    binary_metrics,
    calibration_curve_plot,
    backtest_cumulative_default
)

# --------------------------
# Focal Loss Implementation
# --------------------------
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = torch.nn.functional.cross_entropy(
            logits, targets, reduction='none', weight=self.alpha
        )
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# --------------------------
# Training + Validation
# --------------------------
def train_model():
    # 1. Load and feature engineer
    df = pd.read_csv(DATA_PATH)
    macro_df = None
    df, feature_cols, scaler = engineer_features(df, macro_df=macro_df, top_k=None)

    # Train/validation account split
    accounts = df["cc_account_id"].unique()
    np.random.seed(42)
    np.random.shuffle(accounts)
    split_idx = int(0.8 * len(accounts))
    train_accounts = accounts[:split_idx]
    val_accounts = accounts[split_idx:]

    df_train = df[df["cc_account_id"].isin(train_accounts)].copy()
    df_val = df[df["cc_account_id"].isin(val_accounts)].copy()

    # 2. ADASYN oversampling on flattened train data
    X_train_flat = df_train[feature_cols].values
    y_train_flat = df_train["delinquency_bucket"].values

    ada = ADASYN(random_state=42, n_neighbors=5)
    X_train_bal, y_train_bal = ada.fit_resample(X_train_flat, y_train_flat)
    print("[ADASYN] Training shape before:", X_train_flat.shape, "after:", X_train_bal.shape)

    # Rebuild balanced DataFrame with synthetic IDs for generate_sequences()
    df_train_bal = pd.DataFrame(X_train_bal, columns=feature_cols)
    df_train_bal["delinquency_bucket"] = y_train_bal
    df_train_bal["cc_account_id"] = range(len(df_train_bal))
    df_train_bal["Month on Book"] = [i % SEQ_LENGTH + 1 for i in range(len(df_train_bal))]

    # 3. Sequence generation
    X_train, y_train, _ = generate_sequences(
        df_train_bal, SEQ_LENGTH, feature_cols,
        label_col="delinquency_bucket", n_stages=N_STAGES
    )
    X_val, y_val, meta_val = generate_sequences(
        df_val, SEQ_LENGTH, feature_cols,
        label_col="delinquency_bucket", n_stages=N_STAGES
    )

    # 4. Class weights for Focal Loss
    class_counts = np.bincount(y_train_bal.astype(int), minlength=N_STAGES)
    weights = 1.0 / (class_counts + 1e-6)
    weights = weights / weights.sum()
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    # 5. DataLoader
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 6. Model, loss, optimizer
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = FocalLoss(alpha=weights_tensor, gamma=2.0, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 7. Training loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE)
            targets = batch_y.argmax(dim=-1).view(-1).to(DEVICE)
            output = model(batch_X)
            logits = output.view(-1, N_STAGES)
            optimizer.zero_grad()
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

    # 8. Save model + scaler
    torch.save(model.state_dict(), "outputs/model.pth")
    with open("outputs/scaler.pkl", "wb") as f:
        pickle.dump((scaler, feature_cols), f)

    # 9. Validation metrics
    print("\nRunning validation metrics...")
    model.eval()
    with torch.no_grad():
        preds_val = model(torch.tensor(X_val).to(DEVICE)).cpu().numpy()

    y_true = y_val.reshape(-1, N_STAGES).argmax(axis=1)
    y_prob = preds_val.reshape(-1, N_STAGES)
    y_pred = y_prob.argmax(axis=1)

    multiclass_metrics(y_true, y_pred, y_prob, n_classes=N_STAGES, plot_name="val")
    charge_off_idx = 8
    y_true_bin = (y_true == charge_off_idx).astype(int)
    y_prob_bin = y_prob[:, charge_off_idx]
    binary_metrics(y_true_bin, y_prob_bin, plot_name="val_chargeoff")
    calibration_curve_plot(y_true_bin, y_prob_bin, "val_calibration")
    backtest_cumulative_default(
        y_true_bin,
        y_prob_bin,
        meta_val["Month on Book"].values,
        output_name="val_backtest"
    )

    # 10. Generate Validation Forecast CSV
    print("\nGenerating validation_forecast.csv ...")
    n_accounts = preds_val.shape[0]
    rows = []
    for i in range(n_accounts):
        for t in range(SEQ_LENGTH):
            rec = {
                "cc_account_id": meta_val.iloc[i * SEQ_LENGTH + t]["cc_account_id"],
                "Month on Book": meta_val.iloc[i * SEQ_LENGTH + t]["Month on Book"]
            }
            for stage_idx in range(N_STAGES):
                rec[f"Stage_{stage_idx+1}"] = round(float(preds_val[i, t, stage_idx]), 6)
            rows.append(rec)
    df_forecast = pd.DataFrame(rows)
    forecast_path = "outputs/forecasts/validation_forecast.csv"
    os.makedirs(os.path.dirname(forecast_path), exist_ok=True)
    df_forecast.to_csv(forecast_path, index=False)
    print(f"[✅] Validation forecast output saved to {forecast_path}")

    print("\nValidation complete. Charts saved to /outputs/validation/ and /outputs/backtests/")

if __name__ == "__main__":
    train_model()
