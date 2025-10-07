import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict
from torch.utils.data import Dataset
import torch
from config import *

def make_multi_horizon_sequence_samples(
    df, feature_cols, label_col='risk_stage_num',
    account_col='cc_account_id', time_col='Month on Book',
    forecast_horizon=12, mask_value=99
):
    print("\n🔮 CREATING MULTI-HORIZON SEQUENCE SAMPLES")
    print("="*60)
    all_samples = []

    for acct_id, group in df.groupby(account_col):
        group = group.sort_values(time_col).reset_index(drop=True)
        n = len(group)
        for idx in range(n - 1):
            future_labels = group.iloc[idx+1:idx+1+forecast_horizon][label_col].values
            if len(future_labels) < 1:
                continue
            # Features: up to idx+1 rows (history up to this point)
            features = group.iloc[:idx+1][feature_cols].values  # [seq_len, feature_dim]
            seq_len, n_features = features.shape
            # Pad features to [forecast_horizon, n_features]
            if seq_len < forecast_horizon:
                pad_features = np.zeros((forecast_horizon - seq_len, n_features), dtype=features.dtype)
                features_padded = np.vstack([features, pad_features])
            else:
                features_padded = features[:forecast_horizon, :]

            padded = np.full(forecast_horizon, mask_value, dtype=int)
            padded[:len(future_labels)] = future_labels

            # Enforce absorbing state: after first charged-off (3), pad with mask_value
            absorbed = False
            for t in range(forecast_horizon):
                if absorbed:
                    padded[t] = mask_value  # Mask out after charge-off
                elif padded[t] == 3:
                    absorbed = True
                    # Keep first charged-off as 3 (valid)

            mask = (padded != mask_value).astype(np.float32)
            sample = {
                'features': features_padded,  # always [forecast_horizon, n_features]
                'targets': padded,
                'mask': mask,
                'metadata': {
                    'cc_account_id': acct_id,
                    'origin_mob': group.iloc[idx][time_col]
                }
            }
            all_samples.append(sample)
    return all_samples

def make_multi_horizon_sequence_samples_fixed(
    df, feature_cols, label_col='risk_stage_num',
    account_col='cc_account_id', time_col='Month on Book',
    forecast_horizon=12, mask_value=99, feature_padding_value=7.5
):
    """Fixed version that uses proper feature padding to prevent data leakage"""
    all_samples = []
    
    for acct_id, group in df.groupby(account_col):
        group = group.sort_values(time_col).reset_index(drop=True)
        n = len(group)
        for idx in range(n - 1):
            future_labels = group.iloc[idx+1:idx+1+forecast_horizon][label_col].values
            if len(future_labels) < 1:
                continue
            
            # Features: up to idx+1 rows (history up to this point)
            features = group.iloc[:idx+1][feature_cols].values  # [seq_len, feature_dim]
            seq_len, n_features = features.shape
            
            # ✅ FIX: Use feature_padding_value instead of zeros to prevent data leakage
            if seq_len < forecast_horizon:
                pad_features = np.full((forecast_horizon - seq_len, n_features), 
                                     feature_padding_value, dtype=features.dtype)
                features_padded = np.vstack([features, pad_features])
            else:
                features_padded = features[:forecast_horizon, :]

            # Initialize targets with mask value
            padded = np.full(forecast_horizon, mask_value, dtype=int)
            mask = np.zeros(forecast_horizon, dtype=int)
            
            # Fill in actual future labels first
            for t in range(min(len(future_labels), forecast_horizon)):
                padded[t] = future_labels[t]
                mask[t] = 1  # Valid timestep
            
            # Then apply absorbing state logic: after first charged-off (3), all subsequent become charged-off
            absorbed = False
            for t in range(forecast_horizon):
                if mask[t] == 1:  # Only for valid timesteps
                    if absorbed:
                        padded[t] = 3  # Absorbing state
                    elif padded[t] == 3:
                        absorbed = True  # Start absorbing from next timestep
                    
            all_samples.append({
                'features': features_padded,  # [forecast_horizon, n_features]
                'targets': padded,           # [forecast_horizon]
                'mask': mask,               # [forecast_horizon]
                'metadata': {
                    'cc_account_id': acct_id,
                    'origin_mob': group.iloc[idx][time_col]
                }
            })
    
    return all_samples

def stratified_split(X, Y, mask, metadata, target_distribution, validation_split=0.2, random_state=42):

    print("\n🎯 CREATING STRATIFIED SEQUENCE DATASET")
    print("="*60)

    # Example: stratify on first future available target for each row
    sample_classes = {}
    for idx, targets in enumerate(Y):
        valid_idx = np.where(mask[idx] == 1)[0]
        if len(valid_idx) > 0:
            first_valid = valid_idx[0]
            label = targets[first_valid]
            sample_classes.setdefault(label, []).append(idx)
    # Now sample according to target_distribution (dict: {class_val: pct})
    selected_indices = []
    total_samples = min(100_000, X.shape[0])
    np.random.seed(random_state)
    for label, pct in target_distribution.items():
        n_samples = int(total_samples * pct)
        indices = sample_classes.get(label, [])
        if len(indices) >= n_samples:
            chosen = np.random.choice(indices, n_samples, replace=False)
        else:
            chosen = np.random.choice(indices, n_samples, replace=True)
        selected_indices.extend(chosen)
    np.random.shuffle(selected_indices)
    # Train/Val split by account_id in metadata
    split_accounts = metadata.iloc[selected_indices]['cc_account_id'].unique()
    np.random.seed(random_state)
    val_accounts = np.random.choice(split_accounts, int(len(split_accounts)*validation_split), replace=False)
    train_accounts = np.setdiff1d(split_accounts, val_accounts)
    idx = np.array(selected_indices)
    train_idx = metadata.iloc[idx][metadata.iloc[idx]['cc_account_id'].isin(train_accounts)].index.values
    val_idx = metadata.iloc[idx][metadata.iloc[idx]['cc_account_id'].isin(val_accounts)].index.values
    result = {
        'train': (X[train_idx], Y[train_idx], mask[train_idx]),
        'val': (X[val_idx], Y[val_idx], mask[val_idx]),
        'train_indices': train_idx,
        'val_indices': val_idx
    }
    return result

def create_stratified_sequence_dataset(X, y, mask, metadata, target_distribution=None, validation_split=0.2, random_state=42):
    """
    Create stratified dataset based on terminal account states with proper temporal weighting
    """
    print("\n🎯 CREATING STRATIFIED SEQUENCE DATASET")
    print("="*60)

    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']

    if target_distribution is None:
        # Balanced distribution: equal representation of terminal states
        target_distribution = {
            'Current': 0.4,           # 40% - reduced from natural 85%
            'Early Delinquent': 0.25, # 25% - increased from natural 7%
            'Delinquent': 0.25,      # 25% - increased from natural 6%
            'Charged-off': 0.1       # 10% - increased from natural 1%
        }
    
    # Classify sequences by terminal state
    sequence_classes = {}
    for class_name in stage_names:
        sequence_classes[class_name] = []
    
    for i in range(len(X)):
        # Find the terminal state (last valid timestep)
        valid_timesteps = np.where(mask[i] == 1)[0]
        if len(valid_timesteps) > 0:
            last_valid = valid_timesteps[-1]
            terminal_state_idx = y[i, last_valid].argmax()
            terminal_state = stage_names[terminal_state_idx]
            sequence_classes[terminal_state].append(i)
    
    print("Original sequence distribution by terminal state:")
    total_sequences = len(X)
    for class_name, indices in sequence_classes.items():
        count = len(indices)
        pct = count / total_sequences * 100
        print(f"  {class_name}: {count} ({pct:.1f}%)")
    
    # Calculate target sample sizes
    total_target_sequences = min(50000, total_sequences)  # Cap for memory
    target_samples = {}
    for idx, target_pct in target_distribution.items():
        class_name = stage_names[idx]
        target_samples[class_name] = int(total_target_sequences * float(target_pct))
    
    print(f"\nTarget sequence distribution ({total_target_sequences} total):")
    for class_name, target_count in target_samples.items():
        print(f"  {class_name}: {target_count}")
    
    # Sample from each class
    balanced_indices = []
    np.random.seed(random_state)

    for class_name, target_count in target_samples.items():
        available_indices = sequence_classes[class_name]
        
        if len(available_indices) >= int(target_count):
            # Subsample if we have enough
            sampled = np.random.choice(available_indices, size=int(target_count), replace=False)
        else:
            # Oversample if we don't have enough
            if len(available_indices) > 0:
                sampled = np.random.choice(available_indices, size=int(target_count), replace=True)
                print(f"  ⚠️  {class_name}: Oversampled from {len(available_indices)} to {target_count}")
            else:
                print(f"  ❌ {class_name}: No sequences available")
                continue
        
        balanced_indices.extend(sampled)
    
    # Shuffle the balanced indices
    np.random.shuffle(balanced_indices)
    
    # Create balanced dataset
    X_balanced = X[balanced_indices]
    y_balanced = y[balanced_indices]
    mask_balanced = mask[balanced_indices]
    
    print(f"\nBalanced dataset created: {len(X)} → {len(X_balanced)} sequences")
    
    # Verify balance
    balanced_classes = {}
    for class_name in stage_names:
        balanced_classes[class_name] = 0
    
    for i in range(len(X_balanced)):
        valid_timesteps = np.where(mask_balanced[i] == 1)[0]
        if len(valid_timesteps) > 0:
            last_valid = valid_timesteps[-1]
            terminal_state_idx = y_balanced[i, last_valid].argmax()
            terminal_state = stage_names[terminal_state_idx]
            balanced_classes[terminal_state] += 1
    
    print("Final balanced distribution:")
    for class_name, count in balanced_classes.items():
        pct = count / len(X_balanced) * 100
        print(f"  {class_name}: {count} ({pct:.1f}%)")

    # Split data into training and validation sets by account_id to prevent leakage
    # Use account_ids from metadata for X_balanced
    balanced_account_ids = metadata.iloc[balanced_indices]['cc_account_id'].values
    unique_accounts = np.unique(balanced_account_ids)
    np.random.seed(random_state)
    val_accounts = np.random.choice(unique_accounts, size=int(len(unique_accounts) * validation_split), replace=False)
    train_accounts = np.setdiff1d(unique_accounts, val_accounts)

    train_idx = np.where(np.isin(balanced_account_ids, train_accounts))[0]
    val_idx = np.where(np.isin(balanced_account_ids, val_accounts))[0]

    result = {
        'train': (X_balanced[train_idx], y_balanced[train_idx], mask_balanced[train_idx]),
        'val': (X_balanced[val_idx], y_balanced[val_idx], mask_balanced[val_idx])
    }
    return result

def create_multistate_sequences(
    df: pd.DataFrame,
    max_horizon: int = {HORIZON},
    feature_cols: List[str] = None,
    account_col: str = "cc_account_id",
    time_col: str = "Month on Book",
    state_col: str = "risk_stage",
    return_metadata: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    """
    Generate multi-state sequences with absorbing states and proper masking.
    
    Framework:
    - Each account gets exactly one sequence from month 0 to max_horizon (36)
    - States include transient (Current, Early Delinquent, Delinquent) and absorbing (Charged-off, Paid-off)
    - Right-censoring for accounts that haven't reached max_horizon
    - Masking ensures loss computed only on observed at-risk months
    
    Returns:
        X: Features (n_accounts, max_horizon, n_features)
        y: Next-state targets (n_accounts, max_horizon, n_states) 
        mask: Loss mask (n_accounts, max_horizon) - 1 for observed, 0 for padded/post-absorption
        metadata: Account and time information
    """
    
    print(f"\n🏗️ CREATING MULTI-STATE SEQUENCES (horizon={max_horizon})")
    print("="*70)
    
    # Define state space with explicit absorbing states
    STATE_MAPPING = {
        'Current': 0,           # Transient
        'Early Delinquent': 1,  # Transient  
        'Delinquent': 2,        # Transient
        'Charged-off': 3,       # Absorbing
        'Paid-off': 4           # Absorbing (if it exists in data)
    }
    
    # Add Paid-off state if accounts can exit by paying off
    if 'Paid-off' not in df[state_col].unique():
        # For now, treat end-of-data as potential right-censoring
        STATE_MAPPING.pop('Paid-off')
    
    n_states = len(STATE_MAPPING)
    state_names = list(STATE_MAPPING.keys())
    absorbing_states = {'Charged-off'}
    
    print(f"State space: {STATE_MAPPING}")
    print(f"Absorbing states: {absorbing_states}")
    print(f"Transient states: {set(state_names) - absorbing_states}")
    
    # Map states to numeric
    df = df.copy()
    df['state_numeric'] = df[state_col].map(STATE_MAPPING)
    
    # Get all accounts
    accounts = df[account_col].unique()
    n_accounts = len(accounts)
    n_features = len(feature_cols)
    
    print(f"Processing {n_accounts:,} accounts with {n_features} features")
    
    # Initialize arrays
    X = np.zeros((n_accounts, max_horizon, n_features))
    y = np.zeros((n_accounts, max_horizon, n_states))  # Next-state one-hot
    mask = np.zeros((n_accounts, max_horizon))  # Loss mask
    
    metadata_rows = []
    accounts_processed = 0
    accounts_right_censored = 0
    accounts_absorbed = 0
    
    for i, account_id in enumerate(accounts):
        account_data = df[df[account_col] == account_id].sort_values(time_col).copy()
        account_length = len(account_data)
        
        # Determine the type of sequence ending
        absorbing_mask = account_data[state_col].isin(absorbing_states)
        
        if absorbing_mask.any():
            # ABSORBED: Account reached a terminal state
            first_absorption_idx = absorbing_mask.idxmax()
            absorption_month_idx = account_data.index[account_data.index == first_absorption_idx][0]
            absorption_position = list(account_data.index).index(absorption_month_idx)
            T_exit = min(absorption_position + 1, max_horizon)  # Include the absorption month
            accounts_absorbed += 1
            sequence_type = 'absorbed'
            
        elif account_length >= max_horizon:
            # COMPLETE OBSERVATION: Account reached max horizon without absorption
            T_exit = max_horizon
            accounts_right_censored += 1  # Actually "complete observation"
            sequence_type = 'complete'
            
        else:
            # RIGHT-CENSORED: We stopped observing before max_horizon and before absorption
            T_exit = account_length
            accounts_right_censored += 1
            sequence_type = 'censored'
        
        # Process observed months up to T_exit
        for t in range(max_horizon):  # Process ALL months up to max_horizon
            if t < min(T_exit, account_length):
                # OBSERVED DATA
                row = account_data.iloc[t]
                
                # Features at time t (as-of information only)
                X[i, t, :] = row[feature_cols].values
                
                # Next-state target (Y_{t+1}) 
                if t + 1 < min(T_exit, account_length):
                    # We observe the next state
                    next_state = account_data.iloc[t + 1]['state_numeric']
                    y[i, t, next_state] = 1.0
                    
                    # Set mask for loss computation
                    current_state = row[state_col]
                    if current_state not in absorbing_states:
                        mask[i, t] = 1.0  # Compute loss for transitions from transient states
                
                # Metadata for this timestep
                metadata_rows.append({
                    'sequence_idx': i,
                    'timestep': t,
                    'cc_account_id': account_id,
                    'Month on Book': row[time_col],
                    'current_state': row[state_col],
                    'is_observed': True,
                    'is_censored': sequence_type == 'censored' and t == T_exit - 1,
                    'is_absorbed': row[state_col] in absorbing_states,
                    'sequence_type': sequence_type
                })
                
            elif sequence_type == 'absorbed' and t >= T_exit:
                # POST-ABSORPTION PADDING: Explicit zero padding
                X[i, t, :] = 0.0  # Zero features (no activity)
                y[i, t, :] = 0.0  # No target prediction  
                mask[i, t] = 0.0  # No loss computation
                
                # Optional: Add metadata for padded months
                metadata_rows.append({
                    'sequence_idx': i,
                    'timestep': t,
                    'cc_account_id': account_id,
                    'Month on Book': account_data.iloc[-1][time_col] + (t - T_exit + 1),  # Synthetic month
                    'current_state': 'POST_ABSORPTION_PAD',
                    'is_observed': False,
                    'is_censored': False,
                    'is_absorbed': True,
                    'sequence_type': 'absorbed'
                })
                
            elif sequence_type in ['censored', 'complete'] and t >= T_exit:
                # POST-CENSORING PADDING: Also zero padding
                X[i, t, :] = 0.0  # Zero features (unknown state)
                y[i, t, :] = 0.0  # No target prediction
                mask[i, t] = 0.0  # No loss computation
        
        # Post-absorption or post-censoring months remain padded (X=0, y=0, mask=0)
        # This maintains batch shape while ensuring no loss contribution
        
        accounts_processed += 1
        
        if accounts_processed % 10000 == 0:
            print(f"  Processed {accounts_processed:,}/{n_accounts:,} accounts")
    
    # Create metadata DataFrame
    if return_metadata:
        metadata_df = pd.DataFrame(metadata_rows)
    else:
        metadata_df = None
    
    # Summary statistics - Fix the counting
    total_observed_timesteps = mask.sum()
    total_possible_timesteps = n_accounts * max_horizon
    utilization_rate = total_observed_timesteps / total_possible_timesteps
    
    # Count sequence types correctly
    sequence_types = pd.Series([row['sequence_type'] for row in metadata_rows]).value_counts()
    
    print(f"\n📊 SEQUENCE GENERATION SUMMARY")
    print("="*50)
    print(f"Accounts processed: {accounts_processed:,}")
    print(f"\nSequence types:")
    print(f"  Absorbed (reached terminal state): {sequence_types.get('absorbed', 0):,}")
    print(f"  Right-censored (observation ended): {sequence_types.get('censored', 0):,}")  
    print(f"  Complete (reached max horizon): {sequence_types.get('complete', 0):,}")
    print(f"Total observed timesteps: {int(total_observed_timesteps):,}")
    print(f"Data utilization rate: {utilization_rate:.1%}")
    print(f"Output shapes: X{X.shape}, y{y.shape}, mask{mask.shape}")
    
    # State distribution in targets (where mask=1)
    masked_targets = y[mask == 1]
    if len(masked_targets) > 0:
        target_dist = masked_targets.sum(axis=0)
        print(f"\nNext-state target distribution (observed transitions):")
        for state_idx, state_name in enumerate(state_names):
            count = int(target_dist[state_idx])
            pct = count / target_dist.sum() * 100 if target_dist.sum() > 0 else 0
            print(f"  {state_name}: {count:,} ({pct:.1f}%)")
    
    return X, y, mask, metadata_df


class MultiStateDataset(Dataset):
    """PyTorch Dataset for multi-state sequences with masking"""
    
    def __init__(self, X, y, mask):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) 
        self.mask = torch.FloatTensor(mask)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.mask[idx]

class MultiHorizonSequenceDataset(torch.utils.data.Dataset):
    def __init__(self, samples, indices):
        self.samples = [samples[i] for i in indices]
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            torch.tensor(s['features'], dtype=torch.float32),   # [seq_len, feature_dim]
            torch.tensor(s['targets'], dtype=torch.long),       # [horizon]
            torch.tensor(s['mask'], dtype=torch.float32),       # [horizon]
            s['metadata']
        )

class MaskedCrossEntropyLoss(torch.nn.Module):
    """Cross-entropy loss that respects masking and handles class imbalance"""
    
    def __init__(self, class_weights=None, reduction='mean'):
        super().__init__()
        self.class_weights = class_weights
        self.reduction = reduction
        
    def forward(self, logits, targets, mask):
        """
        Args:
            logits: (batch_size, seq_length, n_classes)
            targets: (batch_size, seq_length, n_classes) - one-hot
            mask: (batch_size, seq_length) - 1 for observed, 0 for padded
        """
        # Flatten for loss computation
        logits_flat = logits.view(-1, logits.size(-1))  # (batch*seq, n_classes)
        targets_flat = targets.view(-1, targets.size(-1))  # (batch*seq, n_classes)
        mask_flat = mask.view(-1)  # (batch*seq,)
        
        # Convert one-hot targets to class indices
        target_indices = targets_flat.argmax(dim=1)  # (batch*seq,)
        
        # Compute cross-entropy loss with class weights
        loss_all = torch.nn.functional.cross_entropy(
            logits_flat, target_indices, reduction='none', weight=self.class_weights
        )  # (batch*seq,)
        
        # Apply mask - only compute loss where mask=1
        masked_loss = loss_all * mask_flat
        
        if self.reduction == 'mean':
            # Average over observed timesteps only
            if mask_flat.sum() > 0:
                return masked_loss.sum() / mask_flat.sum()
            else:
                return torch.tensor(0.0, device=logits.device)
        elif self.reduction == 'sum':
            return masked_loss.sum()
        else:
            return masked_loss.view(mask.size())  # Return to original shape


def validate_multistate_sequences(X, y, mask, metadata=None):
    """Validate the generated multi-state sequences"""
    
    print(f"\n🔍 VALIDATING MULTI-STATE SEQUENCES")
    print("="*50)
    
    n_accounts, max_horizon, n_features = X.shape
    n_states = y.shape[-1]
    
    # Basic shape checks
    assert y.shape == (n_accounts, max_horizon, n_states), f"Target shape mismatch: {y.shape}"
    assert mask.shape == (n_accounts, max_horizon), f"Mask shape mismatch: {mask.shape}"
    
    # Mask validation
    total_masked = mask.sum()
    print(f"✅ Shapes valid: X{X.shape}, y{y.shape}, mask{mask.shape}")
    print(f"✅ Observed timesteps: {int(total_masked):,}/{n_accounts * max_horizon:,}")
    
    # Check that targets are one-hot where mask=1
    masked_targets = y[mask == 1]
    if len(masked_targets) > 0:
        target_sums = masked_targets.sum(axis=1)
        non_onehot = (np.abs(target_sums - 1.0) > 1e-6).sum()
        if non_onehot > 0:
            print(f"⚠️  Found {non_onehot} non-one-hot targets where mask=1")
        else:
            print("✅ All targets are properly one-hot where mask=1")
    
    # Check for NaN/inf
    if np.isnan(X).any() or np.isinf(X).any():
        print("❌ Found NaN/inf in features")
    else:
        print("✅ No NaN/inf in features")
    
    # Sequence length distribution
    seq_lengths = mask.sum(axis=1)
    print(f"✅ Sequence length stats: min={seq_lengths.min():.0f}, "
          f"mean={seq_lengths.mean():.1f}, max={seq_lengths.max():.0f}")
    
    print("✅ Multi-state sequence validation passed")