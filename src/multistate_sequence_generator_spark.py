# src/multistate_sequence_generator_spark.py
# PySpark version of multistate_sequence_generator.py for Databricks

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import *
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
import torch
from torch.utils.data import Dataset


def create_multistate_sequences_spark(
    df,
    max_horizon: int = 20,
    feature_cols: List[str] = None,
    account_col: str = "cc_account_id",
    time_col: str = "Month on Book",
    state_col: str = "risk_stage",
    batch_size: int = 10000,
    feature_padding_value: float = 7.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    """
    Generate multi-state sequences with absorbing states using PySpark
    
    This processes data in PySpark and returns numpy arrays for PyTorch training.
    Uses batched collection to manage memory efficiently.
    
    Args:
        df: PySpark DataFrame with account data
        max_horizon: Maximum sequence length (months)
        feature_cols: List of feature column names
        account_col: Account ID column
        time_col: Time column (Month on Book)
        state_col: Risk stage column
        batch_size: Number of accounts to process per batch
    
    Returns:
        X: Features (n_accounts, max_horizon, n_features)
        y: Next-state targets (n_accounts, max_horizon, n_states)
        mask: Loss mask (n_accounts, max_horizon)
        metadata: Account and time information (pandas DataFrame)
    """
    
    print(f"\n🏗️ CREATING MULTI-STATE SEQUENCES WITH PYSPARK (horizon={max_horizon})")
    print("="*70)
    
    # Define state space
    STATE_MAPPING = {
        'Current': 0,
        'Early Delinquent': 1,
        'Delinquent': 2,
        'Charged-off': 3,
        'Paid-off': 4
    }
    
    # Check if Paid-off exists
    unique_states = [row[state_col] for row in df.select(state_col).distinct().collect()]
    if 'Paid-off' not in unique_states:
        STATE_MAPPING.pop('Paid-off')
    
    n_states = len(STATE_MAPPING)
    state_names = list(STATE_MAPPING.keys())
    absorbing_states = {'Charged-off'}
    
    print(f"State space: {STATE_MAPPING}")
    print(f"Absorbing states: {absorbing_states}")
    
    # Add numeric state column
    state_mapping_expr = F.create_map([F.lit(x) for pair in STATE_MAPPING.items() for x in pair])
    df = df.withColumn('state_numeric', state_mapping_expr[F.col(state_col)])
    
    # Get total account count
    n_accounts = df.select(account_col).distinct().count()
    n_features = len(feature_cols)
    
    print(f"Processing {n_accounts:,} accounts with {n_features} features")
    print(f"Processing in batches of {batch_size:,} accounts for memory efficiency")
    
    # Get list of all accounts
    accounts_df = df.select(account_col).distinct()
    account_list = [row[account_col] for row in accounts_df.collect()]
    
    # Initialize result lists (we'll concatenate at the end)
    X_batches = []
    y_batches = []
    mask_batches = []
    metadata_batches = []
    
    accounts_processed = 0
    
    # Process accounts in batches
    for batch_start in range(0, len(account_list), batch_size):
        batch_end = min(batch_start + batch_size, len(account_list))
        batch_accounts = account_list[batch_start:batch_end]
        
        print(f"  Processing batch {batch_start//batch_size + 1}: accounts {batch_start:,} to {batch_end:,}")
        
        # Filter to current batch
        df_batch = df.filter(F.col(account_col).isin(batch_accounts))
        
        # Process this batch with pandas UDF or collect
        X_batch, y_batch, mask_batch, metadata_batch = _process_batch_pandas(
            df_batch, 
            max_horizon, 
            feature_cols, 
            account_col, 
            time_col, 
            state_col,
            n_states,
            absorbing_states,
            feature_padding_value
        )
        
        X_batches.append(X_batch)
        y_batches.append(y_batch)
        mask_batches.append(mask_batch)
        metadata_batches.append(metadata_batch)
        
        accounts_processed += len(batch_accounts)
        print(f"    Processed {accounts_processed:,}/{n_accounts:,} accounts")
    
    # Concatenate all batches
    print("📦 Concatenating batches...")
    X = np.concatenate(X_batches, axis=0)
    y = np.concatenate(y_batches, axis=0)
    mask = np.concatenate(mask_batches, axis=0)
    metadata_df = pd.concat(metadata_batches, ignore_index=True)
    
    # Summary statistics
    total_observed_timesteps = mask.sum()
    total_possible_timesteps = n_accounts * max_horizon
    utilization_rate = total_observed_timesteps / total_possible_timesteps
    
    print(f"\n📊 SEQUENCE GENERATION SUMMARY")
    print("="*50)
    print(f"Accounts processed: {accounts_processed:,}")
    print(f"Total observed timesteps: {int(total_observed_timesteps):,}")
    print(f"Data utilization rate: {utilization_rate:.1%}")
    print(f"Output shapes: X{X.shape}, y{y.shape}, mask{mask.shape}")
    
    # State distribution in targets
    masked_targets = y[mask == 1]
    if len(masked_targets) > 0:
        target_dist = masked_targets.sum(axis=0)
        print(f"\nNext-state target distribution (observed transitions):")
        for state_idx, state_name in enumerate(state_names):
            count = int(target_dist[state_idx])
            pct = count / target_dist.sum() * 100 if target_dist.sum() > 0 else 0
            print(f"  {state_name}: {count:,} ({pct:.1f}%)")
    
    return X, y, mask, metadata_df


def _process_batch_pandas(df_batch, max_horizon, feature_cols, account_col, time_col, state_col, n_states, absorbing_states, feature_padding_value=7.5):
    """
    Process a batch of accounts by collecting to pandas and using numpy operations
    This is the core logic that's memory-efficient per batch
    """
    
    # Collect batch to pandas — skip orderBy to avoid expensive distributed sort;
    # we sort per-account in pandas below anyway
    df_pandas = df_batch.select(account_col, time_col, state_col, 'state_numeric', *feature_cols) \
                       .toPandas()
    
    n_features = len(feature_cols)
    accounts = df_pandas[account_col].unique()
    n_accounts_batch = len(accounts)
    
    # Initialize arrays for this batch
    X = np.zeros((n_accounts_batch, max_horizon, n_features))
    y = np.zeros((n_accounts_batch, max_horizon, n_states))
    mask = np.zeros((n_accounts_batch, max_horizon))
    
    metadata_rows = []
    
    for i, account_id in enumerate(accounts):
        account_data = df_pandas[df_pandas[account_col] == account_id].sort_values(time_col).copy()
        account_length = len(account_data)
        
        # Determine sequence type
        absorbing_mask = account_data[state_col].isin(absorbing_states)
        
        if absorbing_mask.any():
            # ABSORBED
            first_absorption_idx = absorbing_mask.idxmax()
            absorption_position = account_data.index.get_loc(first_absorption_idx)
            T_exit = min(absorption_position + 1, max_horizon)
            sequence_type = 'absorbed'
        elif account_length >= max_horizon:
            # COMPLETE
            T_exit = max_horizon
            sequence_type = 'complete'
        else:
            # CENSORED
            T_exit = account_length
            sequence_type = 'censored'
        
        # Process observed months
        for t in range(max_horizon):
            if t < min(T_exit, account_length):
                # OBSERVED DATA
                row = account_data.iloc[t]
                
                # Features at time t
                X[i, t, :] = row[feature_cols].values
                
                # Next-state target
                if t + 1 < min(T_exit, account_length):
                    next_state = int(account_data.iloc[t + 1]['state_numeric'])
                    y[i, t, next_state] = 1.0
                    
                    # Set mask for loss computation
                    current_state = row[state_col]
                    if current_state not in absorbing_states:
                        mask[i, t] = 1.0
                
                # Metadata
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
                # POST-ABSORPTION PADDING — use midpoint of feature range, not 0.0
                X[i, t, :] = feature_padding_value
                y[i, t, :] = 0.0
                mask[i, t] = 0.0
                
                metadata_rows.append({
                    'sequence_idx': i,
                    'timestep': t,
                    'cc_account_id': account_id,
                    'Month on Book': account_data.iloc[-1][time_col] + (t - T_exit + 1),
                    'current_state': 'POST_ABSORPTION_PAD',
                    'is_observed': False,
                    'is_censored': False,
                    'is_absorbed': True,
                    'sequence_type': 'absorbed'
                })
            elif sequence_type in ['censored', 'complete'] and t >= T_exit:
                # POST-CENSORING PADDING — use midpoint of feature range, not 0.0
                X[i, t, :] = feature_padding_value
                y[i, t, :] = 0.0
                mask[i, t] = 0.0
                
                metadata_rows.append({
                    'sequence_idx': i,
                    'timestep': t,
                    'cc_account_id': account_id,
                    'Month on Book': account_data.iloc[-1][time_col] + (t - T_exit + 1),
                    'current_state': 'POST_CENSORING_PAD',
                    'is_observed': False,
                    'is_censored': True,
                    'is_absorbed': False,
                    'sequence_type': sequence_type
                })
    
    metadata_df = pd.DataFrame(metadata_rows)
    
    return X, y, mask, metadata_df


def stratified_split_spark(X, Y, mask, metadata, target_distribution, validation_split=0.2, random_state=42):
    """
    Create stratified sequence dataset based on terminal states
    
    This operates on numpy arrays (already collected from PySpark)
    """
    
    print("\n🎯 CREATING STRATIFIED SEQUENCE DATASET")
    print("="*60)
    
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    
    if target_distribution is None:
        target_distribution = {
            0: 0.4,   # Current - 40%
            1: 0.25,  # Early Delinquent - 25%
            2: 0.25,  # Delinquent - 25%
            3: 0.1    # Charged-off - 10%
        }
    
    # Classify sequences by terminal state
    sequence_classes = {name: [] for name in stage_names}
    
    for i in range(len(X)):
        valid_timesteps = np.where(mask[i] == 1)[0]
        if len(valid_timesteps) > 0:
            last_valid = valid_timesteps[-1]
            terminal_state_idx = Y[i, last_valid].argmax()
            terminal_state = stage_names[terminal_state_idx]
            sequence_classes[terminal_state].append(i)
    
    print("Original sequence distribution by terminal state:")
    total_sequences = len(X)
    for class_name, indices in sequence_classes.items():
        count = len(indices)
        pct = count / total_sequences * 100
        print(f"  {class_name}: {count} ({pct:.1f}%)")
    
    # Calculate target sample sizes
    total_target_sequences = min(50000, total_sequences)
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
            sampled = np.random.choice(available_indices, size=int(target_count), replace=False)
        else:
            if len(available_indices) > 0:
                sampled = np.random.choice(available_indices, size=int(target_count), replace=True)
                print(f"  ⚠️  {class_name}: Oversampled from {len(available_indices)} to {target_count}")
            else:
                print(f"  ❌ {class_name}: No sequences available")
                continue
        
        balanced_indices.extend(sampled)
    
    np.random.shuffle(balanced_indices)
    
    # Create balanced dataset
    X_balanced = X[balanced_indices]
    Y_balanced = Y[balanced_indices]
    mask_balanced = mask[balanced_indices]
    
    print(f"\nBalanced dataset created: {len(X)} → {len(X_balanced)} sequences")
    
    # Split by account to prevent leakage
    balanced_account_ids = metadata.iloc[balanced_indices]['cc_account_id'].values
    unique_accounts = np.unique(balanced_account_ids)
    np.random.seed(random_state)
    val_accounts = np.random.choice(unique_accounts, size=int(len(unique_accounts) * validation_split), replace=False)
    train_accounts = np.setdiff1d(unique_accounts, val_accounts)
    
    train_idx = np.where(np.isin(balanced_account_ids, train_accounts))[0]
    val_idx = np.where(np.isin(balanced_account_ids, val_accounts))[0]
    
    result = {
        'train': (X_balanced[train_idx], Y_balanced[train_idx], mask_balanced[train_idx]),
        'val': (X_balanced[val_idx], Y_balanced[val_idx], mask_balanced[val_idx]),
        'train_indices': [balanced_indices[i] for i in train_idx],
        'val_indices': [balanced_indices[i] for i in val_idx]
    }
    
    print(f"Training sequences: {len(train_idx)}")
    print(f"Validation sequences: {len(val_idx)}")
    
    return result


def make_multi_horizon_sequence_samples_fixed_spark(
    df,
    feature_cols: List[str],
    label_col: str = 'risk_stage_num',
    account_col: str = 'cc_account_id',
    time_col: str = 'Month on Book',
    forecast_horizon: int = 12,
    mask_value: int = 99,
    feature_padding_value: float = 7.5,
    batch_size: int = 1000,
    max_samples: int = 50000,
    origin_stride: int = 3,
    min_history: int = 6,
    output_dir: str = 'data/samples'
):
    """
    Create multi-horizon sequence samples using PySpark — memory-safe.
    
    Processes accounts in small batches. Within each batch, writes samples
    directly to pre-allocated numpy arrays (not Python dicts) and flushes
    to disk before processing the next batch. Peak driver memory is
    controlled by batch_size regardless of total dataset size.
    
    Memory budget per batch (batch_size=1000, 85 months, 300 features):
      toPandas:     ~0.5 GB
      numpy arrays: ~1.2 GB
      Total:        ~1.7 GB  (safe for 8 GB driver with ~3 GB Spark overhead)
    
    Args:
        df: PySpark DataFrame with engineered features
        feature_cols: Feature column names
        label_col: Target column
        account_col: Account ID column
        time_col: Time ordering column
        forecast_horizon: Months to predict (default 12)
        mask_value: Padding value for targets (default 99)
        feature_padding_value: Padding for short feature sequences (default 7.5)
        batch_size: Accounts per batch (default 1000)
        max_samples: Max total samples to return (default 50000)
        origin_stride: Sample every Nth origin month (default 3)
        min_history: Minimum months of history required (default 6).
                     Accounts with fewer months at an origin point are skipped.
                     Set to forecast_horizon (12) to eliminate all padding.
        output_dir: Directory for batch files on disk
    
    Returns:
        List of sample dicts, capped at max_samples
    """
    import os, gc
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n🔮 CREATING MULTI-HORIZON SEQUENCE SAMPLES (MEMORY-SAFE)")
    print("=" * 70)
    
    n_accounts = df.select(account_col).distinct().count()
    n_features = len(feature_cols)
    
    print(f"Accounts: {n_accounts:,} | Features: {n_features}")
    print(f"Horizon: {forecast_horizon} | Stride: {origin_stride} | Batch: {batch_size:,}")
    print(f"Min history: {min_history} months | Max samples: {max_samples:,}")
    
    # Estimate memory per batch
    avg_months = 85  # approximate
    est_samples = batch_size * (avg_months // origin_stride)
    est_mb = (est_samples * (forecast_horizon * n_features * 4 + 200)) / 1e6
    print(f"Est. per-batch: ~{est_samples:,} samples, ~{est_mb:.0f} MB numpy")
    
    account_list = [row[account_col] for row in df.select(account_col).distinct().collect()]
    n_batches = (len(account_list) + batch_size - 1) // batch_size
    
    batch_files = []
    total_generated = 0
    class_totals = {0: 0, 1: 0, 2: 0, 3: 0}
    
    select_cols = [account_col, time_col, label_col] + feature_cols
    
    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(account_list))
        batch_accounts = account_list[batch_start:batch_end]
        
        # --- Collect this batch to pandas ---
        df_batch = df.filter(F.col(account_col).isin(batch_accounts))
        df_pandas = df_batch.select(*select_cols).toPandas()
        
        # --- Generate samples directly into numpy arrays (not Python dicts) ---
        # First pass: count samples to pre-allocate
        # Extra origins are added near transition points, so estimate generously
        n_samples_est = 0
        for _, group in df_pandas.groupby(account_col):
            n = len(group)
            label_vals_count = group[label_col].values
            n_strided = len(range(max(0, min_history - 1), n - 1, origin_stride))
            # Count transition points and their neighborhoods
            n_transitions = 0
            for t in range(1, n):
                if label_vals_count[t] != label_vals_count[t - 1]:
                    n_transitions += 5  # window of 5 around each transition
            n_samples_est += n_strided + n_transitions  # may overcount due to overlap, that's fine
        
        if n_samples_est == 0:
            del df_pandas
            gc.collect()
            continue
        
        # Pre-allocate numpy arrays for this batch
        features_arr = np.empty((n_samples_est, forecast_horizon, n_features), dtype=np.float32)
        targets_arr = np.full((n_samples_est, forecast_horizon), mask_value, dtype=np.int32)
        masks_arr = np.zeros((n_samples_est, forecast_horizon), dtype=np.int32)
        seq_lens_arr = np.empty(n_samples_est, dtype=np.int32)
        initial_states_arr = np.empty(n_samples_est, dtype=np.int32)  # state at origin point
        origin_mobs = np.empty(n_samples_est, dtype=np.int32)
        acct_ids = []
        
        sample_idx = 0
        
        for acct_id, group in df_pandas.groupby(account_col):
            group = group.sort_values(time_col).reset_index(drop=True)
            n = len(group)
            feature_vals = group[feature_cols].values  # (n_months, n_features)
            label_vals = group[label_col].values        # (n_months,)
            mob_vals = group[time_col].values            # (n_months,)
            
            start_idx = max(0, min_history - 1)
            
            # Find all transition points in this account's history
            # A transition is where label_vals[t] != label_vals[t-1]
            transition_points = set()
            for t in range(1, n):
                if label_vals[t] != label_vals[t - 1]:
                    # Place origin points NEAR the transition so it falls in the target window
                    # Origin at t-1 means targets start at t, capturing the transition
                    for offset in range(-2, 3):  # window of 5 around transition
                        tp = t - 1 + offset
                        if start_idx <= tp < n - 1:
                            transition_points.add(tp)
            
            # Standard strided origins
            strided_origins = set(range(start_idx, n - 1, origin_stride))
            
            # Combine: strided + all transition-adjacent origins
            all_origins = sorted(strided_origins | transition_points)
            
            for idx in all_origins:
                # Future labels
                end_idx = min(idx + 1 + forecast_horizon, n)
                future_labels = label_vals[idx + 1:end_idx]
                if len(future_labels) < 1:
                    continue
                
                # Features: history up to idx+1
                seq_len = idx + 1
                actual_len = min(seq_len, forecast_horizon)  # how many real timesteps
                
                if seq_len < forecast_horizon:
                    features_arr[sample_idx, :seq_len, :] = feature_vals[:seq_len]
                    features_arr[sample_idx, seq_len:, :] = feature_padding_value
                else:
                    features_arr[sample_idx] = feature_vals[seq_len - forecast_horizon:seq_len]
                    actual_len = forecast_horizon
                
                # Store actual sequence length (for pack_padded_sequence)
                seq_lens_arr[sample_idx] = actual_len
                
                # Targets + mask
                n_future = len(future_labels)
                targets_arr[sample_idx, :n_future] = future_labels[:n_future]
                masks_arr[sample_idx, :n_future] = 1
                
                # Absorbing state
                absorbed = False
                for t in range(forecast_horizon):
                    if masks_arr[sample_idx, t] == 1:
                        if absorbed:
                            targets_arr[sample_idx, t] = 3
                        elif targets_arr[sample_idx, t] == 3:
                            absorbed = True
                
                origin_mobs[sample_idx] = mob_vals[idx]
                initial_states_arr[sample_idx] = label_vals[idx]  # current state at origin point
                acct_ids.append(acct_id)
                sample_idx += 1
        
        # Trim to actual count
        actual_count = sample_idx
        features_arr = features_arr[:actual_count]
        targets_arr = targets_arr[:actual_count]
        masks_arr = masks_arr[:actual_count]
        seq_lens_arr = seq_lens_arr[:actual_count]
        initial_states_arr = initial_states_arr[:actual_count]
        origin_mobs = origin_mobs[:actual_count]
        
        # Free pandas DataFrame BEFORE writing to disk
        del df_pandas
        gc.collect()
        
        # Track class distribution
        for i in range(actual_count):
            valid_idx = np.where(masks_arr[i] == 1)[0]
            if len(valid_idx) > 0:
                cls = int(targets_arr[i, valid_idx[0]])
                if cls in class_totals:
                    class_totals[cls] += 1
        
        # Write to disk
        batch_path = os.path.join(output_dir, f'batch_{batch_idx:04d}.npz')
        np.savez_compressed(batch_path,
                            features=features_arr, targets=targets_arr,
                            masks=masks_arr, seq_lens=seq_lens_arr,
                            initial_states=initial_states_arr,
                            origin_mobs=origin_mobs)
        acct_path = os.path.join(output_dir, f'batch_{batch_idx:04d}_accts.npy')
        np.save(acct_path, np.array(acct_ids, dtype=str))
        
        batch_files.append((batch_path, acct_path, actual_count))
        total_generated += actual_count
        
        # Free numpy arrays
        del features_arr, targets_arr, masks_arr, seq_lens_arr, initial_states_arr, origin_mobs, acct_ids
        gc.collect()
        
        if (batch_idx + 1) % 10 == 0 or batch_idx == n_batches - 1:
            print(f"  Batch {batch_idx+1}/{n_batches}: {actual_count:,} samples | "
                  f"Total: {total_generated:,} | "
                  f"Mem freed ✅")
    
    print(f"\n📊 Generation complete: {total_generated:,} samples in {len(batch_files)} files")
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    for cls, count in class_totals.items():
        pct = count / total_generated * 100 if total_generated > 0 else 0
        print(f"  {stage_names[cls]}: {count:,} ({pct:.1f}%)")
    
    # --- Load subsampled results from disk ---
    if total_generated <= max_samples:
        print(f"\n✅ Loading all {total_generated:,} samples from disk")
        sample_indices = None
    else:
        print(f"\n🎯 Subsampling {total_generated:,} → {max_samples:,}")
        # Random indices across all batches
        sample_indices = set(np.random.RandomState(42).choice(
            total_generated, size=max_samples, replace=False
        ))
    
    all_samples = []
    global_idx = 0
    
    for batch_path, acct_path, batch_count in batch_files:
        data = np.load(batch_path)
        acct_ids = np.load(acct_path, allow_pickle=True)
        
        for i in range(batch_count):
            if sample_indices is None or global_idx in sample_indices:
                all_samples.append({
                    'features': data['features'][i].copy(),
                    'targets': data['targets'][i].copy(),
                    'mask': data['masks'][i].copy(),
                    'seq_len': int(data['seq_lens'][i]),
                    'initial_state': int(data['initial_states'][i]),
                    'metadata': {
                        'cc_account_id': str(acct_ids[i]),
                        'origin_mob': int(data['origin_mobs'][i]),
                        'initial_state': int(data['initial_states'][i])
                    }
                })
            global_idx += 1
            
            if len(all_samples) >= max_samples:
                break
        
        del data, acct_ids
        gc.collect()
        
        if len(all_samples) >= max_samples:
            break
    
    # Final stats
    final_mb = len(all_samples) * (forecast_horizon * n_features * 4 + 200) / 1e6
    print(f"\n✅ Loaded {len(all_samples):,} samples (~{final_mb:.0f} MB)")
    
    return all_samples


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
        logits_flat = logits.view(-1, logits.size(-1))
        targets_flat = targets.view(-1, targets.size(-1))
        mask_flat = mask.view(-1)
        
        # Convert one-hot to class indices
        target_indices = targets_flat.argmax(dim=1)
        
        # Compute cross-entropy
        loss_all = torch.nn.functional.cross_entropy(
            logits_flat, target_indices, reduction='none', weight=self.class_weights
        )
        
        # Apply mask
        masked_loss = loss_all * mask_flat
        
        if self.reduction == 'mean':
            if mask_flat.sum() > 0:
                return masked_loss.sum() / mask_flat.sum()
            else:
                return torch.tensor(0.0, device=logits.device)
        elif self.reduction == 'sum':
            return masked_loss.sum()
        else:
            return masked_loss.view(mask.size())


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
    
    # Check one-hot encoding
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


class MultiHorizonSequenceDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for multi-horizon sequence samples (integer targets).
    
    Each sample returns:
      - features: [horizon, n_features] float tensor
      - targets: [horizon] long tensor (integer class indices 0-3)
      - mask: [horizon] float tensor (1=valid, 0=padded)
      - seq_len: int — actual number of real (non-padded) feature timesteps
      - initial_state: int — account's risk state at the origin point (before forecasting)
      - metadata: dict with cc_account_id, origin_mob, initial_state
    """
    def __init__(self, samples, indices):
        self.samples = [samples[i] for i in indices]
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            torch.tensor(s['features'], dtype=torch.float32),
            torch.tensor(s['targets'], dtype=torch.long),
            torch.tensor(s['mask'], dtype=torch.float32),
            s.get('seq_len', s['features'].shape[0]),
            s.get('initial_state', 0),
            s['metadata']
        )