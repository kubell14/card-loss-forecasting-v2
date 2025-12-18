import torch
import pandas as pd
import numpy as np
from torch.nn.utils.rnn import pad_sequence

def pad_sequences(sequences, maxlen, dtype=torch.float):
    padded = torch.zeros(len(sequences), maxlen, sequences[0].shape[-1], dtype=dtype)
    lengths = []
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        padded[i, :length, :] = torch.tensor(seq[:length])
        lengths.append(length)
    return padded, lengths

def read_data(file_path):
    """Load the input CSV data."""
    return pd.read_csv(file_path)

def load_and_prepare_data(data_df):
    """
    Clean the DataFrame:
    - Sort by account and date
    - Drops columns with too many missing values (threshold is settable)
    - Fills numeric columns' missing values (with zero by default)
    """
    df = data_df

    # Sort by account and date
    df = df.sort_values(['cc_account_id', 'Month on Book'])
    
    # Drop columns with >null_threshold proportion nulls
    null_threshold = 0.8  # Set threshold for dropping columns
    missing_fraction = df.isnull().mean()
    cols_to_drop = missing_fraction[missing_fraction > null_threshold].index
    df = df.drop(columns=cols_to_drop)

    # Fill numeric columns' NaNs with zero (refine if you prefer mean/median imputation)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # Remove rows where delinquency_bucket is Null or '10. Closed'
    df = df[df['delinquency_bucket'].notnull()]
    df = df[df['delinquency_bucket'] != '10. Closed']

    # Map delinquency_bucket to risk_stage_num
    bucket_to_stage_num = {
        "1. Current": 0,
        "2. 1-Cycle DQ": 1,
        "3. 2-Cycle DQ": 1,
        "4. 3-Cycle DQ": 2,
        "5. 4-Cycle DQ": 2,
        "6. 5-Cycle DQ": 2,
        "7. 6-Cycle DQ": 2,
        "8. 7+-Cycle DQ": 2,
        "9. Charged-off": 3
    }
    df['risk_stage_num'] = df['delinquency_bucket'].map(bucket_to_stage_num)

    bucket_to_stage = {
        "1. Current": "Current",
        "2. 1-Cycle DQ": "Early Delinquent",
        "3. 2-Cycle DQ": "Early Delinquent",
        "4. 3-Cycle DQ": "Delinquent",
        "5. 4-Cycle DQ": "Delinquent",
        "6. 5-Cycle DQ": "Delinquent",
        "7. 6-Cycle DQ": "Delinquent",
        "8. 7+-Cycle DQ": "Delinquent",
        "9. Charged-off": "Charged-off",
    }
    df["risk_stage"] = df['delinquency_bucket'].map(bucket_to_stage)

    # Create calendar_month for temporal forecasting (if measurement_date exists)
    if 'measurement_date' in df.columns:
        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(df['measurement_date']):
            df['measurement_date'] = pd.to_datetime(df['measurement_date'], errors='coerce')
        
        # Extract month (1-12) as a feature
        df['calendar_month'] = df['measurement_date'].dt.month
    
    return df

def samples_to_arrays(samples, feature_len, forecast_horizon, mask_value=99):
    X = np.stack([s['features'] for s in samples])
    Y = np.stack([s['targets'] for s in samples])
    mask = (Y != mask_value).astype(np.float32)
    metadata = pd.DataFrame([s['metadata'] for s in samples])
    return X, Y, mask, metadata

def collate_fn(batch):
    # batch: list of tuples, not dicts!
    features = [s[0] for s in batch]   # tensor already
    targets  = [s[1] for s in batch]
    masks    = [s[2] for s in batch]
    metadatas = [s[3] for s in batch]
    seq_lens = torch.tensor([f.shape[0] for f in features], dtype=torch.long)
    padded_histories = pad_sequence(features, batch_first=True)
    targets = torch.stack(targets)
    masks = torch.stack(masks)
    return padded_histories, targets, masks, seq_lens, metadatas