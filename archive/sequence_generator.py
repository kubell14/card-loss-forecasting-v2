import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Tuple, List, Optional

def generate_sequences(
    df: pd.DataFrame, 
    seq_length: int, 
    feature_cols: List[str],
    label_col: str = "risk_stage_num", 
    n_stages: int = 4,
    min_sequence_length: int = None,
    stride: int = 1,
    return_metadata: bool = True
) -> Tuple[np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    """
    Generate sequences for RNN training with optimizations.
    
    Args:
        df: DataFrame sorted by account_id and time
        seq_length: Length of sequences
        feature_cols: List of feature column names
        label_col: Name of target column
        n_stages: Number of target classes
        min_sequence_length: Minimum account history length (default: seq_length)
        stride: Step size between sequences (default: 1)
        return_metadata: Whether to return metadata DataFrame
    
    Returns:
        X: Features array (n_sequences, seq_length, n_features)
        y: Labels array (n_sequences, seq_length, n_stages) - one-hot encoded
        metadata: DataFrame with account_id and time info for each sequence
    """
    
    if min_sequence_length is None:
        min_sequence_length = seq_length
    
    # Ensure data is sorted
    df = df.sort_values(["cc_account_id", "Month on Book"])
    
    sequences_X = []
    sequences_y = []
    metadata_list = []
    
    print(f"Generating sequences with seq_length={seq_length}, stride={stride}")
    
    # Group by account for efficient processing
    account_groups = df.groupby("cc_account_id")
    
    for account_id, account_data in account_groups:
        account_length = len(account_data)
        
        if account_length < min_sequence_length:
            continue
        
        account_features = account_data[feature_cols].values
        account_labels = account_data[label_col].values
        
        for start_idx in range(0, account_length - seq_length + 1, stride):
            end_idx = start_idx + seq_length
            
            seq_X = account_features[start_idx:end_idx]
            seq_y = account_labels[start_idx:end_idx]
            seq_y_onehot = np.eye(n_stages)[seq_y.astype(int)]
            
            sequences_X.append(seq_X)
            sequences_y.append(seq_y_onehot)
            
            # Store metadata for EACH timestep in the sequence
            if return_metadata:
                for t in range(seq_length):
                    row_idx = start_idx + t
                    row_data = account_data.iloc[row_idx]
                    metadata_list.append({
                        "cc_account_id": account_id,
                        "Month on Book": row_data["Month on Book"],
                        "sequence_idx": len(sequences_X) - 1,  # Which sequence this belongs to
                        "timestep": t,  # Which timestep within the sequence
                        "row_idx": row_idx  # Original row index
                    })
    
    X = np.array(sequences_X, dtype=np.float32)
    y = np.array(sequences_y, dtype=np.float32)
    metadata_df = pd.DataFrame(metadata_list) if return_metadata else None
    
    print(f"Generated {len(sequences_X)} sequences")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    if metadata_df is not None:
        print(f"Metadata shape: {metadata_df.shape}")
    
    return X, y, metadata_df

class SequenceDataset(Dataset):
    """
    PyTorch Dataset for memory-efficient sequence loading.
    Use this for very large datasets that don't fit in memory.
    """
    
    def __init__(self, df: pd.DataFrame, seq_length: int, feature_cols: List[str], 
                 label_col: str = "risk_stage_num", n_stages: int = 4):
        self.df = df.sort_values(["cc_account_id", "Month on Book"])
        self.seq_length = seq_length
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.n_stages = n_stages
        
        # Pre-compute valid sequence indices
        self.valid_sequences = []
        account_groups = self.df.groupby("cc_account_id")
        
        for account_id, account_data in account_groups:
            account_length = len(account_data)
            if account_length >= seq_length:
                start_idx = account_data.index[0]
                for i in range(account_length - seq_length + 1):
                    self.valid_sequences.append((start_idx + i, start_idx + i + seq_length))
    
    def __len__(self):
        return len(self.valid_sequences)
    
    def __getitem__(self, idx):
        start_idx, end_idx = self.valid_sequences[idx]
        
        # Extract sequence data
        seq_data = self.df.iloc[start_idx:end_idx]
        
        # Features
        X = seq_data[self.feature_cols].values.astype(np.float32)
        
        # Labels (one-hot encoded)
        y_labels = seq_data[self.label_col].values.astype(int)
        y = np.eye(self.n_stages)[y_labels].astype(np.float32)
        
        return torch.tensor(X), torch.tensor(y)

def generate_sequences_efficient(
    df: pd.DataFrame, 
    seq_length: int, 
    feature_cols: List[str],
    label_col: str = "risk_stage_num", 
    n_stages: int = 4,
    batch_size: int = 32,
    shuffle: bool = True
) -> torch.utils.data.DataLoader:
    """
    Generate DataLoader for memory-efficient training on large datasets.
    """
    
    dataset = SequenceDataset(df, seq_length, feature_cols, label_col, n_stages)
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle,
        num_workers=2,  # Parallel loading
        pin_memory=True  # Faster GPU transfer
    )
    
    return dataloader

def validate_sequences(X: np.ndarray, y: np.ndarray, metadata: pd.DataFrame) -> None:
    """Validate sequence generation results"""
    
    print("\n=== SEQUENCE VALIDATION ===")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Metadata shape: {metadata.shape if metadata is not None else None}")
    
    # Check for NaN values
    nan_features = np.isnan(X).sum()
    nan_labels = np.isnan(y).sum()
    
    if nan_features > 0:
        print(f"⚠️  WARNING: {nan_features} NaN values in features")
    else:
        print("✅ No NaN values in features")
        
    if nan_labels > 0:
        print(f"⚠️  WARNING: {nan_labels} NaN values in labels")
    else:
        print("✅ No NaN values in labels")
    
    # Check label distribution
    y_flat = y.reshape(-1, y.shape[-1]).argmax(axis=1)
    unique, counts = np.unique(y_flat, return_counts=True)
    print("Label distribution:")
    for label, count in zip(unique, counts):
        print(f"  Class {label}: {count} ({count/len(y_flat)*100:.1f}%)")
    
    # Check feature ranges
    feature_mins = X.min(axis=(0, 1))
    feature_maxs = X.max(axis=(0, 1))
    feature_stds = X.std(axis=(0, 1))
    
    print("Feature statistics:")
    print(f"  Min values: [{feature_mins.min():.3f}, {feature_mins.max():.3f}]")
    print(f"  Max values: [{feature_maxs.min():.3f}, {feature_maxs.max():.3f}]")
    print(f"  Std values: [{feature_stds.min():.3f}, {feature_stds.max():.3f}]")
    
    print("=== END VALIDATION ===\n")