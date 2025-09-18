import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from config import *
from model import RNNLSTMHybrid
from imblearn.over_sampling import SMOTE, ADASYN
from torch.utils.data import WeightedRandomSampler
from sequence_generator import generate_sequences, validate_sequences
from sklearn.metrics import classification_report
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve, f1_score
import seaborn as sns
from feature_engineer import engineer_features, remap_risk_stages, add_markov_features
from validator import (
    multiclass_metrics,
    binary_metrics,
    calibration_curve_plot,
    backtest_cumulative_default,
    calculate_psi,
    save_psi_results
)
from data_leakage_detector import run_leakage_detection
from multistate_sequence_generator import (
    create_multistate_sequences,
    create_stratified_sequence_dataset, 
    MultiStateDataset, 
    MaskedCrossEntropyLoss,
    validate_multistate_sequences
)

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

class OrdinalFocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0, ordinal_weight=0.3):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.ordinal_weight = ordinal_weight
        
    def forward(self, logits, targets):
        # Standard focal loss
        focal_loss = self.focal(logits, targets)
        
        # Ordinal loss - penalize distant predictions more
        pred_probs = torch.softmax(logits, dim=1)
        pred_classes = torch.argmax(pred_probs, dim=1)
        
        # Distance penalty: |predicted_class - true_class|
        distance_penalty = torch.abs(pred_classes.float() - targets.float())
        ordinal_loss = distance_penalty.mean()
        
        return focal_loss + self.ordinal_weight * ordinal_loss

class OrdinalMaskedLoss(torch.nn.Module):
    """Masked loss with ordinal awareness and class weights"""
    
    def __init__(self, class_weights=None, ordinal_weight=0.2, reduction='mean'):
        super().__init__()
        self.class_weights = class_weights
        self.ordinal_weight = ordinal_weight
        self.reduction = reduction
        
    def forward(self, logits, targets, mask):
        # Standard masked cross-entropy
        logits_flat = logits.view(-1, logits.size(-1))
        targets_flat = targets.view(-1, targets.size(-1))
        mask_flat = mask.view(-1)
        
        target_indices = targets_flat.argmax(dim=1)
        
        # Weighted cross-entropy
        ce_loss = torch.nn.functional.cross_entropy(
            logits_flat, target_indices, reduction='none', weight=self.class_weights
        )
        masked_ce = ce_loss * mask_flat
        
        # Ordinal penalty: penalize distant predictions more
        if self.ordinal_weight > 0:
            pred_indices = logits_flat.argmax(dim=1)
            
            # Distance penalty: |predicted_class - true_class|
            distance = torch.abs(pred_indices.float() - target_indices.float())
            ordinal_penalty = distance * mask_flat  # Only penalize valid timesteps
            
            # Combine losses
            total_loss = masked_ce + self.ordinal_weight * ordinal_penalty
        else:
            total_loss = masked_ce
        
        if self.reduction == 'mean':
            return total_loss.sum() / (mask_flat.sum() + 1e-8)
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss.view(mask.size())

class TransitionFocusedLoss(torch.nn.Module):
    """Loss function that focuses on critical transitions, not just terminal states"""
    
    def __init__(self, stage_names, class_weights=None, transition_weights=None):
        super().__init__()
        self.stage_names = stage_names
        self.class_weights = class_weights
        
        # Define critical transitions with higher weights
        if transition_weights is None:
            self.transition_weights = {
                ('Current', 'Early Delinquent'): 2.0,        # First sign of trouble
                ('Early Delinquent', 'Delinquent'): 2.5,     # Escalation
                ('Delinquent', 'Charged-off'): 3.0,          # Terminal event
                ('Current', 'Delinquent'): 3.5,              # Skip-level deterioration
                ('Early Delinquent', 'Current'): 1.5,        # Recovery
                ('Delinquent', 'Current'): 2.0,              # Strong recovery
                # Current → Current gets weight 1.0 (default)
            }
        else:
            self.transition_weights = transition_weights
    
    def forward(self, logits, targets, mask):
        logits_flat = logits.view(-1, logits.size(-1))  # (batch*seq, n_classes)
        targets_flat = targets.view(-1, targets.size(-1))  # (batch*seq, n_classes)
        mask_flat = mask.view(-1)  # (batch*seq,)
        
        target_indices = targets_flat.argmax(dim=1)
        
        # Standard cross-entropy with class weights
        ce_loss = torch.nn.functional.cross_entropy(
            logits_flat, target_indices, reduction='none', weight=self.class_weights
        )
        
        # Apply transition-specific weights
        transition_weights_tensor = torch.ones_like(ce_loss)
        
        # Get predicted classes for transition weight lookup
        pred_indices = logits_flat.argmax(dim=1)
        
        for i in range(len(logits_flat)):
            if mask_flat[i] == 1:  # Only for valid timesteps
                # Get predicted and true classes
                pred_class = pred_indices[i].item()
                true_class = target_indices[i].item()
                
                # Look up transition weight (from predicted to true)
                if pred_class < len(self.stage_names) and true_class < len(self.stage_names):
                    transition = (self.stage_names[pred_class], self.stage_names[true_class])
                    weight = self.transition_weights.get(transition, 1.0)
                    transition_weights_tensor[i] = weight
        
        # Apply all weights and mask
        weighted_loss = ce_loss * transition_weights_tensor * mask_flat
        
        return weighted_loss.sum() / (mask_flat.sum() + 1e-8)

def evaluate_business_performance(model, X_val, y_val, mask_val, stage_names):
        """Evaluate model performance from business perspective"""
        print("\n📊 BUSINESS PERFORMANCE EVALUATION")
        print("="*60)
        
        model.eval()
        with torch.no_grad():
            val_output = model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE))
            val_probs = torch.softmax(val_output, dim=-1).cpu().numpy()
        
        # Account-level terminal state predictions
        account_predictions = {}
        account_actuals = {}
        
        for i in range(len(X_val)):
            # Find the account's terminal state
            valid_timesteps = np.where(mask_val[i] == 1)[0]
            if len(valid_timesteps) > 0:
                last_valid = valid_timesteps[-1]
                
                # Actual terminal state
                actual_state = y_val[i, last_valid].argmax()
                
                # Predicted terminal state (from last timestep)
                predicted_probs = val_probs[i, last_valid]
                predicted_state = predicted_probs.argmax()
                
                account_predictions[i] = {
                    'predicted_state': predicted_state,
                    'predicted_probs': predicted_probs,
                    'actual_state': actual_state
                }
        
        # Calculate account-level metrics
        account_actual = [v['actual_state'] for v in account_predictions.values()]
        account_predicted = [v['predicted_state'] for v in account_predictions.values()]
        account_probs = np.array([v['predicted_probs'] for v in account_predictions.values()])
        
        print("Account-level terminal state performance:")
        from sklearn.metrics import classification_report, confusion_matrix
        print(classification_report(account_actual, account_predicted, target_names=stage_names))
        
        # Charge-off detection performance (most critical business metric)
        charged_off_idx = stage_names.index("Charged-off")
        account_charged_off_actual = (np.array(account_actual) == charged_off_idx).astype(int)
        account_charged_off_probs = account_probs[:, charged_off_idx]
        
        account_auc = roc_auc_score(account_charged_off_actual, account_charged_off_probs)
        account_ap = average_precision_score(account_charged_off_actual, account_charged_off_probs)
        
        print(f"\nAccount-level Charge-off Detection:")
        print(f"  AUC: {account_auc:.4f}")
        print(f"  Average Precision: {account_ap:.4f}")
        
        # Transition prediction accuracy
        transition_correct = 0
        transition_total = 0
        critical_transition_correct = 0
        critical_transition_total = 0
        
        critical_transitions = {
            (0, 1),  # Current → Early Delinquent
            (1, 2),  # Early Delinquent → Delinquent  
            (2, 3),  # Delinquent → Charged-off
            (1, 0),  # Recovery: Early Delinquent → Current
            (2, 0),  # Recovery: Delinquent → Current
        }
        
        for i in range(len(X_val)):
            valid_timesteps = np.where(mask_val[i] == 1)[0]
            for t in valid_timesteps:
                if t < len(valid_timesteps) - 1:  # Not the last timestep
                    current_state = y_val[i, t].argmax()
                    next_state = y_val[i, t + 1].argmax()
                    predicted_next = val_probs[i, t].argmax()
                    
                    transition_total += 1
                    if predicted_next == next_state:
                        transition_correct += 1
                    
                    if (current_state, next_state) in critical_transitions:
                        critical_transition_total += 1
                        if predicted_next == next_state:
                            critical_transition_correct += 1
        
        if transition_total > 0:
            transition_accuracy = transition_correct / transition_total
            print(f"\nTransition Prediction Accuracy: {transition_accuracy:.4f}")
        
        if critical_transition_total > 0:
            critical_accuracy = critical_transition_correct / critical_transition_total
            print(f"Critical Transition Accuracy: {critical_accuracy:.4f}")
            print(f"Critical Transitions Evaluated: {critical_transition_total}")
        
        return {
            'account_auc': account_auc,
            'account_ap': account_ap,
            'transition_accuracy': transition_accuracy if transition_total > 0 else 0,
            'critical_transition_accuracy': critical_accuracy if critical_transition_total > 0 else 0
        }


def train_model():
    # REVERT TO BASELINE: Your original model was better
    
    # 1. Load data & remap risk stages
    df = pd.read_csv(DATA_PATH)
    df, stage_names = remap_risk_stages(df, delinquency_bucket_col="delinquency_bucket")

    # 2. Train/validation account split
    accounts = df["cc_account_id"].unique()
    np.random.seed(42)
    np.random.shuffle(accounts)
    split_idx = int(0.8 * len(accounts))
    train_accounts = accounts[:split_idx]
    val_accounts = accounts[split_idx:]

    df_train = df[df["cc_account_id"].isin(train_accounts)].copy()
    df_val = df[df["cc_account_id"].isin(val_accounts)].copy()

    print("Train class counts:", df_train['risk_stage'].value_counts())
    print("Validation class counts:", df_val['risk_stage'].value_counts())

    # 3. Feature engineering with safe Markov features
    df_train, feature_cols, scaler, transition_matrix = engineer_features(
        df_train, macro_df=None, label_col="risk_stage_num", top_k=None, 
        include_markov=True, transition_matrix=None  # Compute new matrix
    )
    
    # Apply feature engineering to validation data using SAME transition matrix
    df_val, _, _, _ = engineer_features(
        df_val, macro_df=None, label_col="risk_stage_num", top_k=None, 
        include_markov=True, transition_matrix=transition_matrix  # Use training matrix
    )

    # Apply scaler fitted on training data to validation data
    print(f"Using scaler fitted on {len(feature_cols)} features")
    
    if hasattr(scaler, 'feature_range'):
        # MinMaxScaler case
        df_val[feature_cols] = scaler.transform(df_val[feature_cols])
    else:
        # StandardScaler with offset case
        scaled_val = scaler.transform(df_val[feature_cols])
        df_val[feature_cols] = scaled_val + 55  # Same offset as training

    N_STAGES = len(stage_names)

    # 4. Multi-state sequence generation - NO ACCOUNTS EXCLUDED
    print(f"\n🏗️ MULTI-STATE SEQUENCE GENERATION")
    print("="*60)
    
    # Account analysis before sequence generation
    train_account_lengths = df_train.groupby('cc_account_id').size()
    val_account_lengths = df_val.groupby('cc_account_id').size()

    print("Account length analysis:")
    print(f"  Training accounts: {len(train_account_lengths):,}")
    print(f"  Validation accounts: {len(val_account_lengths):,}")
    print(f"  Avg months per account (train): {train_account_lengths.mean():.1f}")
    print(f"  Accounts with <{HORIZON} months (train): {(train_account_lengths < HORIZON).sum():,}")
    print(f"  Accounts with ≥{HORIZON} months (train): {(train_account_lengths >= HORIZON).sum():,}")

    # Generate multi-state sequences with absorbing states and masking
    X_train, y_train, mask_train, meta_train = create_multistate_sequences(
        df_train, 
        max_horizon=HORIZON,
        feature_cols=feature_cols,
        account_col="cc_account_id",
        time_col="Month on Book", 
        state_col="risk_stage",
        return_metadata=True
    )
    
    X_val, y_val, mask_val, meta_val = create_multistate_sequences(
        df_val,
        max_horizon=HORIZON, 
        feature_cols=feature_cols,
        account_col="cc_account_id",
        time_col="Month on Book",
        state_col="risk_stage", 
        return_metadata=True
    )
    
    # Validate sequences
    validate_multistate_sequences(X_train, y_train, mask_train, meta_train)
    validate_multistate_sequences(X_val, y_val, mask_val, meta_val)

    # Update N_STAGES based on actual state space
    N_STAGES = y_train.shape[-1]
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    if N_STAGES > 4:
        stage_names.append('Paid-off')

    print(f"✅ ALL ACCOUNTS INCLUDED: {X_train.shape[0]} training, {X_val.shape[0]} validation")
    print(f"✅ State space: {N_STAGES} states")

    # 5. Apply stratified sampling to TRAINING data only (validation stays natural)
    X_train_balanced, y_train_balanced, mask_train_balanced = create_stratified_sequence_dataset(
        X_train, y_train, mask_train, stage_names
    )
    
    # Validation data stays unchanged (natural distribution for realistic evaluation)
    print(f"\n✅ STRATIFIED TRAINING DATA: {X_train.shape[0]} → {X_train_balanced.shape[0]} sequences")
    print(f"✅ VALIDATION DATA UNCHANGED: {X_val.shape[0]} sequences (natural distribution)")

    # 6. Calculate class weights on BALANCED training data
    print("\n🎯 CALCULATING CLASS WEIGHTS ON BALANCED DATA")
    print("="*60)
    
    # Get class distribution from balanced training data
    masked_targets_balanced = y_train_balanced[mask_train_balanced == 1]
    if len(masked_targets_balanced) > 0:
        target_classes_balanced = masked_targets_balanced.argmax(axis=1)
        class_counts_balanced = np.bincount(target_classes_balanced, minlength=N_STAGES)
        
        print("Class distribution in balanced training targets:")
        for i, (stage, count) in enumerate(zip(stage_names, class_counts_balanced)):
            pct = count / len(target_classes_balanced) * 100
            print(f"  {stage}: {count:,} ({pct:.1f}%)")
        
        # Much simpler weights since data is already balanced
        inverse_freq = len(target_classes_balanced) / (N_STAGES * class_counts_balanced + 1e-6)
        weights = np.sqrt(inverse_freq)  # Light moderation
        weights = weights / weights.sum() * N_STAGES  # Normalize
        
        # Cap to prevent extremes
        weights = np.clip(weights, 0.2, 5.0)  # Much tighter range
        
        class_weights_tensor = torch.FloatTensor(weights).to(DEVICE)
        
        print("Balanced class weights:")
        for i, (stage, weight) in enumerate(zip(stage_names, weights)):
            print(f"  {stage}: {weight:.3f}")
        print(f"Weight ratio (max/min): {weights.max()/weights.min():.1f}:1")
    else:
        print("⚠️  No valid training targets found!")
        class_weights_tensor = None
    
    # 7. DataLoader with BALANCED training data, NATURAL validation data
    train_dataset = MultiStateDataset(X_train_balanced, y_train_balanced, mask_train_balanced)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Validation uses original unbalanced data for realistic evaluation
    val_dataset = MultiStateDataset(X_val, y_val, mask_val)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    """
    # 7. Model and weighted masked loss
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = MaskedCrossEntropyLoss(class_weights=class_weights_tensor, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)  # Lower LR
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.8)
    print("✅ Using MaskedCrossEntropyLoss with class weights")
    """

    """
    # 7. Model with ordinal-aware loss
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = OrdinalMaskedLoss(class_weights=class_weights_tensor, ordinal_weight=0.3, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002, weight_decay=1e-5)  # Slightly higher LR
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.8)
    print("✅ Using OrdinalMaskedLoss with balanced class weights")
    """
    """
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = MaskedCrossEntropyLoss(class_weights=class_weights_tensor, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    """

    # Model with TransitionFocusedLoss for better critical transition accuracy
    model = RNNLSTMHybrid(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, N_STAGES).to(DEVICE)
    criterion = TransitionFocusedLoss(stage_names, class_weights=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    print("✅ Using TransitionFocusedLoss with sequence-level balance")

    # Enhanced training with progressive difficulty
    print(f"\n🚀 TRAINING WITH PROGRESSIVE DIFFICULTY")
    print("="*50)

    best_business_score = 0
    patience_counter = 0

    # Progressive training: start with easier examples, gradually add harder ones
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        total_valid_timesteps = 0
        
        # Progressive difficulty: gradually include more "Current" sequences
        if epoch < EPOCHS // 3:
            # Early epochs: Only minority-heavy sequences
            difficulty = "easy"
        elif epoch < 2 * EPOCHS // 3:
            # Middle epochs: Balanced mix
            difficulty = "medium"  
        else:
            # Late epochs: Include more majority class for calibration
            difficulty = "hard"
        
        for batch_X, batch_y, batch_mask in train_loader:
            batch_X = batch_X.to(DEVICE).float()
            batch_y = batch_y.to(DEVICE).float() 
            batch_mask = batch_mask.to(DEVICE).float()
            
            # Forward pass
            output = model(batch_X)
            
            # Compute loss with original MaskedCrossEntropyLoss
            loss = criterion(output, batch_y, batch_mask)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item() * batch_mask.sum().item()
            total_valid_timesteps += batch_mask.sum().item()
        
        avg_loss = total_loss / total_valid_timesteps if total_valid_timesteps > 0 else 0
        scheduler.step(avg_loss)
        
        # Monitor every 5 epochs with business metrics
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} ({difficulty}) - Loss: {avg_loss:.4f}")
            
            if (epoch + 1) % 10 == 0:
                # Quick business evaluation
                business_metrics = evaluate_business_performance(model, X_val[:100], y_val[:100], mask_val[:100], stage_names)
                business_score = (business_metrics['account_auc'] + business_metrics['critical_transition_accuracy']) / 2
                
                print(f"  Business Score: {business_score:.4f}")
                print(f"  Account AUC: {business_metrics['account_auc']:.4f}")
                print(f"  Critical Transition Acc: {business_metrics['critical_transition_accuracy']:.4f}")
                
                if business_score > best_business_score:
                    best_business_score = business_score
                    patience_counter = 0
                    torch.save(model.state_dict(), "outputs/best_business_model.pth")
                    print(f"  ✅ New best business model")
                else:
                    patience_counter += 1
                
                if patience_counter >= 8:
                    print(f"Early stopping: No improvement for 8 checks")
                    break

    if os.path.exists("outputs/best_business_model.pth"):
        model.load_state_dict(torch.load("outputs/best_business_model.pth"))
        print("✅ Loaded best business model")

    # 9. Save model + scaler
    torch.save(model.state_dict(), "outputs/model.pth")
    with open("outputs/scaler.pkl", "wb") as f:
        pickle.dump((scaler, feature_cols), f)

    # 10. Validation metrics
    print("\nRunning validation metrics...")
    model.eval()
    with torch.no_grad():
        # Get predictions on original training data (not resampled)
        preds_train_original = model(torch.tensor(X_train, dtype=torch.float32).to(DEVICE)).cpu().numpy()
        
        # Get predictions on validation data (this stays the same)
        preds_val = model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE)).cpu().numpy()

    # Use validation data for all metrics (this stays the same)
    y_true = y_val.reshape(-1, N_STAGES).argmax(axis=1)
    y_prob = preds_val.reshape(-1, N_STAGES)
    y_pred = y_prob.argmax(axis=1)

    charged_off_idx = stage_names.index("Charged-off")
    y_true_bin = (y_true == charged_off_idx).astype(int)
    y_prob_bin = y_prob[:, charged_off_idx]

    # Add this after getting y_prob in your validation section
    print("\n🔍 PROBABILITY DISTRIBUTION ANALYSIS")
    print("="*50)

    # Check probability distributions by true class
    for class_idx, class_name in enumerate(stage_names):
        class_mask = (y_true == class_idx)
        if class_mask.sum() > 0:
            class_probs = y_prob[class_mask, charged_off_idx]  # Charged-off probabilities for this class
            print(f"{class_name} (n={class_mask.sum()}):")
            print(f"  Charged-off prob: mean={class_probs.mean():.4f}, max={class_probs.max():.4f}")

    # Check overall prediction thresholds
    print(f"\nCharged-off probability distribution:")
    print(f"  Min: {y_prob[:, charged_off_idx].min():.4f}")
    print(f"  Max: {y_prob[:, charged_off_idx].max():.4f}")  
    print(f"  Mean: {y_prob[:, charged_off_idx].mean():.4f}")
    print(f"  >0.1: {(y_prob[:, charged_off_idx] > 0.1).sum()}")
    print(f"  >0.3: {(y_prob[:, charged_off_idx] > 0.3).sum()}")
    print(f"  >0.5: {(y_prob[:, charged_off_idx] > 0.5).sum()}")

    # Check what the model is actually predicting
    pred_distribution = np.bincount(y_pred, minlength=N_STAGES)
    print(f"\nActual predictions distribution:")
    for i, (stage, count) in enumerate(zip(stage_names, pred_distribution)):
        pct = count / len(y_pred) * 100
        print(f"  {stage}: {count} ({pct:.1f}%)")

    # Create properly aligned metadata for backtest
    meta_reshaped = []
    for i in range(preds_val.shape[0]):  # n_sequences
        for t in range(preds_val.shape[1]):  # seq_length
            if i * SEQ_LENGTH + t < len(meta_val):
                meta_reshaped.append(meta_val.iloc[i * SEQ_LENGTH + t])
    
    if len(meta_reshaped) == len(y_true):
        meta_aligned = pd.DataFrame(meta_reshaped)
        # Now backtest with aligned data
        backtest_cumulative_default(
            y_true_bin,
            y_prob_bin,
            meta_aligned["Month on Book"].values,
            output_name="val_backtest"
        )
    else:
        print(f"Warning: Metadata length mismatch. Meta: {len(meta_reshaped)}, Predictions: {len(y_true)}")
        print("Skipping backtest...")

    # Explicit AUC calculation with error handling
    try:
        auc_score = roc_auc_score(y_true_bin, y_prob_bin)
        print(f"Binary AUC (Charged-off vs Others): {auc_score:.4f}")
    except ValueError as e:
        print(f"AUC calculation failed: {e}")
        print(f"Unique classes in y_true_bin: {np.unique(y_true_bin)}")
        print(f"y_prob_bin range: [{y_prob_bin.min():.4f}, {y_prob_bin.max():.4f}]")

    # All validation metrics stay the same - they use validation data
    multiclass_metrics(y_true, y_pred, y_prob, n_classes=N_STAGES, plot_name="val")
    print(classification_report(y_true, y_pred, target_names=stage_names))
    binary_metrics(y_true_bin, y_prob_bin, plot_name="val_chargeoff")
    calibration_curve_plot(y_true_bin, y_prob_bin, "val_calibration")

    # Generating confusion matrix by risk stage
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=stage_names, yticklabels=stage_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Validation")
    plt.savefig(f"outputs/validation/confusion_matrix_by_stage.png")
    plt.close()

    print(f"[Confusion Matrix] Saved confusion_matrix_by_stage.png")

    # 11. PSI metrics and save CSV - Updated for SMOTE balanced data
    print("\n--- PSI (Population Stability Index) ---")
    
    # Get predictions on balanced training data
    model.eval()
    with torch.no_grad():
        preds_train_balanced = model(torch.tensor(X_train, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    
    train_probs_balanced = preds_train_balanced.reshape(-1, N_STAGES)
    
    psi_results = {}
    psi_results["predicted_chargeoff_probability"] = calculate_psi(
        train_probs_balanced[:, charged_off_idx], y_prob[:, charged_off_idx], buckets=10
    )
    
    # For feature PSI, use original unbalanced data
    key_features = ["utilization", "credit_line_amount", "total_principal_balance"]
    for f in key_features:
        if f in df_train.columns and f in df_val.columns:
            psi_feat = calculate_psi(df_train[f].values, df_val[f].values, buckets=10)
            psi_results[f"feature_{f}"] = psi_feat
        else:
            print(f"Warning: Feature '{f}' not found in train or validation data")
    
    print("\n".join([f"{k}: {v:.3f}" for k,v in psi_results.items()]))
    psi_csv_path = "outputs/validation/psi_results.csv"
    os.makedirs(os.path.dirname(psi_csv_path), exist_ok=True)
    save_psi_results(psi_results, psi_csv_path)
    print("--- End PSI ---\n")

    # 12. Forecast output
    print("\nGenerating validation_forecast.csv ...")
    
    # Use the metadata directly instead of complex reshaping
    n_predictions = min(len(meta_val), len(y_prob))
    rows = []
    
    for i in range(n_predictions):
        rec = {
            "cc_account_id": meta_val.iloc[i]["cc_account_id"],
            "Month on Book": meta_val.iloc[i]["Month on Book"]
        }
        for stage_idx, stage_name in enumerate(stage_names):
            rec[stage_name] = round(float(y_prob[i, stage_idx]), 6)
        rows.append(rec)
    
    df_forecast = pd.DataFrame(rows)
    forecast_path = "outputs/forecasts/validation_forecast.csv"
    os.makedirs(os.path.dirname(forecast_path), exist_ok=True)
    df_forecast.to_csv(forecast_path, index=False)
    print(f"[✅] Validation forecast output saved to {forecast_path} ({len(rows)} rows)")
    print("\nValidation complete. Charts saved to outputs/validation/ and outputs/backtests/")

if __name__ == "__main__":
    train_model()
