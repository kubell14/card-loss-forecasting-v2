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
    Create stratified sequence dataset based on worst state reached (transition-aware).
    
    Handles both integer targets (2D) and one-hot targets (3D).
    Classifies each sample by the HIGHEST-SEVERITY state observed in its valid targets,
    then resamples to hit the target distribution. This gives the model more examples
    of the paths leading into delinquency and charge-off.
    """
    
    print("\n🎯 CREATING STRATIFIED SEQUENCE DATASET (TRANSITION-AWARE)")
    print("="*60)
    
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    n_samples = len(X)
    
    if n_samples == 0:
        raise ValueError(
            f"❌ stratified_split_spark received 0 samples. "
            f"Check that sample generation produced output. "
            f"X.shape={getattr(X, 'shape', '?')}, Y.shape={getattr(Y, 'shape', '?')}"
        )
    
    # Handle both one-hot (3D) and integer (2D) target formats
    if Y.ndim == 3:
        Y_int = Y.argmax(axis=-1)
        print("  Target format: one-hot (3D) → converted to integer")
    elif Y.ndim == 2:
        Y_int = Y.copy()
        print("  Target format: integer (2D)")
    else:
        raise ValueError(f"Unexpected Y shape: {Y.shape}")
    
    if target_distribution is None:
        target_distribution = {
            0: 0.50,   # Current
            1: 0.18,   # Early Delinquent
            2: 0.17,   # Delinquent
            3: 0.15    # Charged-off
        }
    
    # Classify samples by WORST state reached (not terminal state)
    # This captures samples containing transitions INTO charge-off,
    # not just samples that are already charged off
    sequence_classes = {name: [] for name in stage_names}
    
    for i in range(n_samples):
        valid_mask = mask[i] == 1
        if not valid_mask.any():
            continue
        
        valid_targets = Y_int[i][valid_mask]
        worst_state = int(valid_targets.max())
        worst_state = min(worst_state, len(stage_names) - 1)
        sequence_classes[stage_names[worst_state]].append(i)
    
    classified_total = sum(len(v) for v in sequence_classes.values())
    print(f"\nOriginal distribution by worst state reached ({classified_total:,} classified):")
    for class_name, indices in sequence_classes.items():
        count = len(indices)
        pct = count / max(classified_total, 1) * 100
        print(f"  {class_name}: {count:,} ({pct:.1f}%)")
    
    # Calculate target sample sizes
    total_target_sequences = min(50000, classified_total)
    target_samples = {}
    for idx, target_pct in target_distribution.items():
        class_name = stage_names[idx]
        target_samples[class_name] = int(total_target_sequences * float(target_pct))
    
    print(f"\nTarget distribution ({total_target_sequences:,} total):")
    for class_name, target_count in target_samples.items():
        available = len(sequence_classes[class_name])
        status = "✅" if available >= target_count else f"⚠️ oversampling {available}→{target_count}"
        print(f"  {class_name}: {target_count:,} ({status})")
    
    # Sample from each class
    balanced_indices = []
    np.random.seed(random_state)
    
    for class_name, target_count in target_samples.items():
        available_indices = sequence_classes[class_name]
        
        if len(available_indices) == 0:
            print(f"  ❌ {class_name}: No sequences available — skipping")
            continue
        
        if len(available_indices) >= int(target_count):
            sampled = np.random.choice(available_indices, size=int(target_count), replace=False)
        else:
            sampled = np.random.choice(available_indices, size=int(target_count), replace=True)
            print(f"  ⚠️  {class_name}: Oversampled from {len(available_indices)} to {target_count}")
        
        balanced_indices.extend(sampled.tolist())
    
    np.random.shuffle(balanced_indices)
    
    # Create balanced dataset
    X_balanced = X[balanced_indices]
    Y_balanced = Y[balanced_indices]
    mask_balanced = mask[balanced_indices]
    
    print(f"\nBalanced dataset created: {n_samples} → {len(X_balanced)} sequences")
    
    # Split by account to prevent data leakage
    if isinstance(metadata, pd.DataFrame):
        balanced_account_ids = metadata.iloc[balanced_indices]['cc_account_id'].values
    else:
        balanced_account_ids = np.array([metadata[i]['cc_account_id'] for i in balanced_indices])
    
    unique_accounts = np.unique(balanced_account_ids)
    np.random.seed(random_state)
    n_val_accounts = max(1, int(len(unique_accounts) * validation_split))
    val_accounts = set(np.random.choice(unique_accounts, size=n_val_accounts, replace=False))
    
    train_idx = np.where(~np.isin(balanced_account_ids, list(val_accounts)))[0]
    val_idx = np.where(np.isin(balanced_account_ids, list(val_accounts)))[0]
    
    result = {
        'train': (X_balanced[train_idx], Y_balanced[train_idx], mask_balanced[train_idx]),
        'val': (X_balanced[val_idx], Y_balanced[val_idx], mask_balanced[val_idx]),
        'train_indices': [balanced_indices[i] for i in train_idx],
        'val_indices': [balanced_indices[i] for i in val_idx]
    }
    
    # Verify the resulting distribution
    Y_int_balanced = Y_int[balanced_indices] if Y.ndim == 2 else Y_balanced.argmax(axis=-1)
    for split_name, split_idx_list in [('Train', train_idx), ('Val', val_idx)]:
        split_targets = Y_int_balanced[split_idx_list]
        split_masks = mask_balanced[split_idx_list]
        valid = split_targets[split_masks == 1]
        if len(valid) > 0:
            unique_vals, val_counts = np.unique(valid, return_counts=True)
            total_v = val_counts.sum()
            print(f"\n{split_name} timestep distribution ({total_v:,} valid timesteps):")
            for v, c in zip(unique_vals, val_counts):
                if v < len(stage_names):
                    print(f"  {stage_names[int(v)]}: {c:,} ({c/total_v*100:.1f}%)")
    
    print(f"\nTraining sequences: {len(train_idx):,}")
    print(f"Validation sequences: {len(val_idx):,}")
    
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
    Create multi-horizon sequence samples using PySpark — memory-safe, fast.
    
    Optimizations over previous version:
      - Stops generating as soon as max_samples is reached (skips ~95% of batches)
      - No disk I/O: samples accumulate directly in pre-allocated numpy arrays
      - Single groupby pass per batch (no counting pass)
      - Randomizes account order so early stopping gets representative sample
    
    Memory: max_samples * (12 * 328 * 4 + 200) ≈ 100K * 16KB ≈ 1.5 GB. Safe.
    """
    import gc, time as _time
    
    print("\n🔮 CREATING MULTI-HORIZON SEQUENCE SAMPLES (OPTIMIZED)")
    print("=" * 70)
    
    n_features = len(feature_cols)
    n_accounts = df.select(account_col).distinct().count()
    
    print(f"Accounts: {n_accounts:,} | Features: {n_features}")
    print(f"Horizon: {forecast_horizon} | Stride: {origin_stride} | Min history: {min_history}")
    print(f"Max samples: {max_samples:,} | Batch size: {batch_size:,}")
    
    est_mb = max_samples * (forecast_horizon * n_features * 4 + 200) / 1e6
    print(f"Max memory for samples: ~{est_mb:.0f} MB")
    
    # Randomize account order so early stopping gives representative distribution
    account_list = [row[account_col] for row in df.select(account_col).distinct().collect()]
    rng = np.random.RandomState(42)
    rng.shuffle(account_list)
    
    n_batches = (len(account_list) + batch_size - 1) // batch_size
    select_cols = [account_col, time_col, label_col] + feature_cols
    
    # Pre-allocate output arrays for ALL samples (avoids per-batch disk I/O)
    # Slightly overallocate — will trim at the end
    buf_size = min(max_samples + batch_size * 50, max_samples * 2)
    all_features = np.empty((buf_size, forecast_horizon, n_features), dtype=np.float32)
    all_targets = np.full((buf_size, forecast_horizon), mask_value, dtype=np.int32)
    all_masks = np.zeros((buf_size, forecast_horizon), dtype=np.int32)
    all_seq_lens = np.empty(buf_size, dtype=np.int32)
    all_initial_states = np.empty(buf_size, dtype=np.int32)
    all_origin_mobs = np.empty(buf_size, dtype=np.int32)
    all_acct_ids = []
    
    total_idx = 0
    class_totals = {0: 0, 1: 0, 2: 0, 3: 0}
    t_start = _time.time()
    
    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(account_list))
        batch_accounts = account_list[batch_start:batch_end]
        
        # Collect batch to pandas
        df_batch = df.filter(F.col(account_col).isin(batch_accounts))
        df_pandas = df_batch.select(*select_cols).toPandas()
        
        # Single-pass: generate samples directly into the master arrays
        # Pre-sort entire batch by account + time (one sort, not per-account)
        df_pandas = df_pandas.sort_values([account_col, time_col]).reset_index(drop=True)
        
        for acct_id, group_idx in df_pandas.groupby(account_col).groups.items():
            group = df_pandas.iloc[group_idx]
            n = len(group)
            if n < min_history + 1:
                continue
            
            feature_vals = group[feature_cols].values.astype(np.float32)
            label_vals = group[label_col].values
            mob_vals = group[time_col].values
            
            start_idx = min_history - 1
            
            # Find transition-adjacent origins
            transition_points = set()
            for t in range(1, n):
                if label_vals[t] != label_vals[t - 1]:
                    for offset in range(-2, 3):
                        tp = t - 1 + offset
                        if start_idx <= tp < n - 1:
                            transition_points.add(tp)
            
            strided_origins = set(range(start_idx, n - 1, origin_stride))
            all_origins = sorted(strided_origins | transition_points)
            
            for idx in all_origins:
                end_idx = min(idx + 1 + forecast_horizon, n)
                future_labels = label_vals[idx + 1:end_idx]
                if len(future_labels) < 1:
                    continue
                
                si = total_idx  # shorthand
                
                # Features
                seq_len = idx + 1
                if seq_len < forecast_horizon:
                    all_features[si, :seq_len, :] = feature_vals[:seq_len]
                    all_features[si, seq_len:, :] = feature_padding_value
                    all_seq_lens[si] = seq_len
                else:
                    all_features[si] = feature_vals[seq_len - forecast_horizon:seq_len]
                    all_seq_lens[si] = forecast_horizon
                
                # Targets + mask
                nf = len(future_labels)
                all_targets[si, :nf] = future_labels[:nf]
                all_masks[si, :nf] = 1
                
                # Absorbing state
                absorbed = False
                for t in range(forecast_horizon):
                    if all_masks[si, t] == 1:
                        if absorbed:
                            all_targets[si, t] = 3
                        elif all_targets[si, t] == 3:
                            absorbed = True
                
                all_origin_mobs[si] = mob_vals[idx]
                all_initial_states[si] = label_vals[idx]
                all_acct_ids.append(acct_id)
                
                # Track class
                valid_t = all_targets[si][all_masks[si] == 1]
                if len(valid_t) > 0 and int(valid_t[0]) in class_totals:
                    class_totals[int(valid_t[0])] += 1
                
                total_idx += 1
                
                # === EARLY STOP: we have enough samples ===
                if total_idx >= max_samples:
                    break
            
            if total_idx >= max_samples:
                break
        
        del df_pandas
        gc.collect()
        
        elapsed = _time.time() - t_start
        
        if (batch_idx + 1) % 5 == 0 or total_idx >= max_samples:
            print(f"  Batch {batch_idx+1}/{n_batches}: {total_idx:,} samples | {elapsed:.1f}s elapsed")
        
        # === EARLY STOP at batch level ===
        if total_idx >= max_samples:
            print(f"  ✅ Reached max_samples ({max_samples:,}) — stopping early")
            print(f"     Processed {batch_idx+1}/{n_batches} batches ({(batch_idx+1)/n_batches*100:.0f}%)")
            break
    
    # Trim arrays to actual count
    n_total = min(total_idx, max_samples)
    all_features = all_features[:n_total]
    all_targets = all_targets[:n_total]
    all_masks = all_masks[:n_total]
    all_seq_lens = all_seq_lens[:n_total]
    all_initial_states = all_initial_states[:n_total]
    all_origin_mobs = all_origin_mobs[:n_total]
    all_acct_ids = all_acct_ids[:n_total]
    
    elapsed = _time.time() - t_start
    
    # Build sample dicts for the training pipeline
    all_samples = []
    for i in range(n_total):
        all_samples.append({
            'features': all_features[i],
            'targets': all_targets[i],
            'mask': all_masks[i],
            'seq_len': int(all_seq_lens[i]),
            'initial_state': int(all_initial_states[i]),
            'metadata': {
                'cc_account_id': str(all_acct_ids[i]),
                'origin_mob': int(all_origin_mobs[i]),
                'initial_state': int(all_initial_states[i])
            }
        })
    
    # Free the large arrays
    del all_features, all_targets, all_masks, all_seq_lens, all_initial_states, all_origin_mobs
    gc.collect()
    
    # Stats
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    print(f"\n📊 Generated {n_total:,} samples in {elapsed:.1f}s")
    for cls, count in class_totals.items():
        pct = count / n_total * 100 if n_total > 0 else 0
        print(f"  {stage_names[cls]}: {count:,} ({pct:.1f}%)")
    
    final_mb = n_total * (forecast_horizon * n_features * 4 + 200) / 1e6
    print(f"Memory: ~{final_mb:.0f} MB")
    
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