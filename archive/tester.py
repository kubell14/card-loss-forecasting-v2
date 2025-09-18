import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import pickle
from config import *
from model import RNNLSTMHybrid
from sequence_generator_old import generate_sequences   # now returns X, y, meta_df
from feature_engineer import engineer_features
from validator import multiclass_metrics, binary_metrics, calibration_curve_plot, backtest_cumulative_default

def train_model():
    # -----------------------------
    # 1. Load and prepare data
    # -----------------------------
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH}")

    # Feature engineering
    macro_df = None  # Load macro here if available
    df, feature_cols, scaler = engineer_features(df, macro_df=macro_df, top_k=None)

    # Split accounts into train/validation (80/20 split)
    accounts = df["cc_account_id"].unique()
    np.random.seed(42)
    np.random.shuffle(accounts)
    split_idx = int(0.8 * len(accounts))
    train_accounts = accounts[:split_idx]
    val_accounts = accounts[split_idx:]

    df_train = df[df["cc_account_id"].isin(train_accounts)].copy()
    df_val = df[df["cc_account_id"].isin(val_accounts)].copy()

    print(f"Training on {len(train_accounts)} accounts, validation on {len(val_accounts)} accounts")

    # Generate sequences
    X_train, y_train, _ = generate_sequences(df_train, SEQ_LENGTH, feature_cols,
                                             label_col="delinquency_bucket", n_stages=N_STAGES)
    X_val, y_val, meta_val = generate_sequences(df_val, SEQ_LENGTH, feature_cols,
                                                label_col="delinquency_bucket", n_stages=N_STAGES)

    # Create Torch datasets
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    print(f"Successfully generated sequences for training and validation: ")

    # -----------------------------
    # 2. Initialize model
    # -----------------------------
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"Model initialized successfully")

    # -----------------------------
    # 3. Training loop
    # -----------------------------
    print("Starting training...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            output = model(batch_X)  # shape: [B, T, N_STAGES]

            # Flatten for loss calc
            loss = criterion(output.view(-1, N_STAGES), batch_y.view(-1, N_STAGES))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")
    print(f"Training complete")

    # -----------------------------
    # 4. Save model + scaler
    # -----------------------------
    torch.save(model.state_dict(), "outputs/model.pth")
    with open("outputs/scaler.pkl", "wb") as f:
        pickle.dump((scaler, feature_cols), f)

    # -----------------------------
    # 5. Validation
    # -----------------------------
    print("\nRunning validation metrics...")
    model.eval()
    with torch.no_grad():
        preds_val = model(torch.tensor(X_val).to(DEVICE)).cpu().numpy()

    # Flatten predictions and labels
    y_true = y_val.reshape(-1, N_STAGES).argmax(axis=1)
    y_prob = preds_val.reshape(-1, N_STAGES)
    y_pred = y_prob.argmax(axis=1)

    # Multiclass metrics
    multiclass_metrics(y_true, y_pred, y_prob, n_classes=N_STAGES, plot_name="val")

    # Binary classification for charge-off stage
    charge_off_idx = 8  # zero-based index for stage 9 ("Charged-off")
    y_true_bin = (y_true == charge_off_idx).astype(int)
    y_prob_bin = y_prob[:, charge_off_idx]
    binary_metrics(y_true_bin, y_prob_bin, plot_name="val_chargeoff")

    # Calibration curve
    calibration_curve_plot(y_true_bin, y_prob_bin, "val_calibration")

    # Backtesting with properly aligned months from meta_val
    backtest_cumulative_default(
        y_true_bin,
        y_prob_bin,
        meta_val["Month on Book"].values,
        output_name="val_backtest"
    )

    print("\nValidation complete. Charts saved to /outputs/validation/ and /outputs/backtests/")

    # Flatten and build output DataFrame
    n_accounts = preds_val.shape[0]
    rows = []
    for i in range(n_accounts):
        for t in range(SEQ_LENGTH):
            rec = {
                "cc_account_id": meta_val.iloc[i * SEQ_LENGTH + t]["cc_account_id"],
                "Month on Book": meta_val.iloc[i * SEQ_LENGTH + t]["Month on Book"]
            }
            for stage_idx in range(N_STAGES):
                rec[f"Stage_{stage_idx + 1}"] = round(float(preds_val[i, t, stage_idx]), 6)
            rows.append(rec)

    df_out = pd.DataFrame(rows)
    out_path = "outputs/validation/validation_forecast.csv"
    df_out.to_csv(out_path, index=False)
    print(f"[✅] Validation forecast output saved to {out_path}")

if __name__ == "__main__":
    train_model()
