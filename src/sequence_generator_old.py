import numpy as np
import torch
import pandas as pd

def generate_sequences(df, seq_length, feature_cols, label_col="risk_stage_num", n_stages=4):
    """
    Convert engineered DataFrame into fixed-length sequential tensors for model input.
    Tracks account id and month for every timestep, makes it easy to reconstruct a long-form DataFrame for analysis.
    """
    accounts = df['cc_account_id'].unique()
    sequences, labels = [], []
    meta_records = []

    for acct in accounts:
        acct_df = df[df['cc_account_id'] == acct].sort_values('Month on Book')
        features_seq = acct_df[feature_cols].values

        # One-hot encode labels (if in training mode)
        if label_col in acct_df.columns:
            label_seq = acct_df[label_col].values
            label_onehot = np.zeros((len(label_seq), n_stages))
            for i, stage in enumerate(label_seq):
                if stage >= 0 and stage < n_stages:
                    label_onehot[i, stage] = 1
        else:
            label_onehot = np.zeros((len(features_seq), n_stages))

        # Pad/truncate
        if len(features_seq) < seq_length:
            pad_len = seq_length - len(features_seq)
            features_seq = np.vstack([features_seq, np.zeros((pad_len, len(feature_cols)))])
            label_onehot = np.vstack([label_onehot, np.zeros((pad_len, n_stages))])
            # For padded months, assign incremental "Month on Book" numbers (or NaN or last + i)
            pad_months = np.arange(acct_df['Month on Book'].max() + 1, acct_df['Month on Book'].max() + pad_len + 1)
            months = np.concatenate([acct_df['Month on Book'].values, pad_months])
        else:
            features_seq = features_seq[:seq_length]
            label_onehot = label_onehot[:seq_length]
            months = acct_df['Month on Book'].values[:seq_length]

        # Accumulate for all time steps
        for i in range(seq_length):
            meta_records.append({
                "cc_account_id": acct,
                "Month on Book": months[i] if i < len(months) else np.nan  # pad with proper month count
            })

        sequences.append(features_seq)
        labels.append(label_onehot)

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    meta_df = pd.DataFrame(meta_records)
    return X, y, meta_df
