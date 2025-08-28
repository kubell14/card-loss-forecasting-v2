import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from config import *
from model import RNNLSTMHybrid
from torch.utils.data import WeightedRandomSampler
from sklearn.metrics import classification_report
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve, f1_score
import seaborn as sns
from feature_engineer import engineer_features, remap_risk_stages
from multistate_sequence_generator import create_multistate_sequences, validate_multistate_sequences, create_stratified_sequence_dataset
from validator import (
    multiclass_metrics,
    binary_charge_off_metrics,
    critical_transition_accuracy,
    plot_validation_results,
    plot_confusion_matrix,
    save_validation_results
)

class MaskedCrossEntropyLoss(torch.nn.Module):
    """Standard masked cross-entropy loss for sequence learning"""
    
    def __init__(self, class_weights=None, reduction='mean'):
        super().__init__()
        self.class_weights = class_weights
        self.reduction = reduction
    
    def forward(self, logits, targets, mask):
        batch_size, seq_length, n_classes = logits.shape
        
        # Flatten tensors
        logits_flat = logits.view(-1, n_classes)
        targets_flat = targets.view(-1, n_classes)
        mask_flat = mask.view(-1)
        
        # Convert one-hot targets to class indices
        target_indices = targets_flat.argmax(dim=1)
        
        # Calculate cross-entropy loss
        loss = torch.nn.functional.cross_entropy(
            logits_flat, target_indices, reduction='none', weight=self.class_weights
        )
        
        # Apply mask
        masked_loss = loss * mask_flat
        
        # Return loss based on reduction type
        if self.reduction == 'mean':
            return masked_loss.sum() / mask_flat.sum() if mask_flat.sum() > 0 else torch.tensor(0.0)
        elif self.reduction == 'sum':
            return masked_loss.sum()
        else:
            return masked_loss.view(mask.size())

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
    print(classification_report(account_actual, account_predicted, target_names=stage_names))
    
    # Account-level charge-off detection
    account_actual_binary = np.array(account_actual) == 3  # Charged-off
    account_predicted_binary = np.array(account_predicted) == 3
    account_chargeoff_probs = account_probs[:, 3]
    
    try:
        account_auc = roc_auc_score(account_actual_binary, account_chargeoff_probs)
        account_ap = average_precision_score(account_actual_binary, account_chargeoff_probs)
        binary_acc = (account_actual_binary == account_predicted_binary).mean()
        
        print(f"\nAccount-level Charge-off Detection:")
        print(f"  AUC: {account_auc:.4f}")
        print(f"  Average Precision: {account_ap:.4f}")
        
    except ValueError as e:
        print(f"Could not calculate account-level AUC: {e}")
        account_auc = 0.0
        account_ap = 0.0
        binary_acc = 0.0
    
    # Timestep-level metrics
    y_val_flat = y_val[mask_val == 1]
    val_probs_flat = val_probs[mask_val == 1]
    
    transition_acc = (val_probs_flat.argmax(axis=1) == y_val_flat.argmax(axis=1)).mean()
    
    # Critical transitions
    critical_acc, n_critical = critical_transition_accuracy(
        y_val_flat.argmax(axis=1), 
        val_probs_flat.argmax(axis=1)
    )
    
    print(f"Transition Prediction Accuracy: {transition_acc:.4f}")
    print(f"Critical Transition Accuracy: {critical_acc:.4f}")
    print(f"Critical Transitions Evaluated: {n_critical}")
    
    # Business score (weighted combination)
    business_score = (
        0.4 * account_auc +
        0.4 * transition_acc + 
        0.2 * critical_acc
    )
    
    print(f"  Business Score: {business_score:.4f}")
    print(f"  Account AUC: {account_auc:.4f}")
    print(f"  Critical Transition Acc: {critical_acc:.4f}")
    
    return {
        'business_score': business_score,
        'account_auc': account_auc,
        'account_ap': account_ap,
        'binary_accuracy': binary_acc,
        'transition_accuracy': transition_acc,
        'critical_accuracy': critical_acc,
        'n_critical': n_critical
    }

def train_model():
    """Main training function"""
    
    # Load and prepare data
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Remap risk stages
    df, stage_mapping = remap_risk_stages(df, delinquency_bucket_col='delinquency_bucket')
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    
    print("Train class counts:", df['risk_stage'].value_counts())
    
    # Split data
    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'validation'].copy()
    
    print("Train class counts:", train_df['risk_stage'].value_counts())
    print("Validation class counts:", val_df['risk_stage'].value_counts())
    
    # Feature engineering for training
    df_train_features, feature_cols, scaler, transition_matrix = engineer_features(
        train_df,
        label_col='risk_stage_num',
        include_markov=True
    )
    
    # Feature engineering for validation (using training scaler and transition matrix)
    df_val_features, _, _, _ = engineer_features(
        val_df,
        label_col='risk_stage_num',
        include_markov=True,
        transition_matrix=transition_matrix
    )
    
    # Apply training scaler to validation data
    print("Using scaler fitted on", len(feature_cols), "features")
    df_val_features[feature_cols] = scaler.transform(df_val_features[feature_cols])
    
    # Generate sequences
    print("\n🏗️ MULTI-STATE SEQUENCE GENERATION")
    print("="*60)
    
    # Account length analysis
    account_lengths_train = train_df.groupby('cc_account_id')['Month on Book'].nunique()
    account_lengths_val = val_df.groupby('cc_account_id')['Month on Book'].nunique()
    
    print("Account length analysis:")
    print(f"  Training accounts: {len(account_lengths_train):,}")
    print(f"  Validation accounts: {len(account_lengths_val):,}")
    print(f"  Avg months per account (train): {account_lengths_train.mean():.1f}")
    print(f"  Accounts with <20 months (train): {(account_lengths_train < 20).sum():,}")
    print(f"  Accounts with ≥20 months (train): {(account_lengths_train >= 20).sum():,}")
    
    # Create training sequences
    X_train, y_train, mask_train, metadata_train = create_multistate_sequences(
        df_train_features,
        max_horizon=HORIZON,
        feature_cols=feature_cols,
        account_col="cc_account_id",
        time_col="Month on Book",
        state_col="risk_stage",
        return_metadata=True
    )
    
    # Create validation sequences  
    X_val, y_val, mask_val, metadata_val = create_multistate_sequences(
        df_val_features,
        max_horizon=HORIZON,
        feature_cols=feature_cols,
        account_col="cc_account_id",
        time_col="Month on Book", 
        state_col="risk_stage",
        return_metadata=True
    )
    
    # Validate sequences
    validate_multistate_sequences(X_train, y_train, mask_train, metadata_train)
    validate_multistate_sequences(X_val, y_val, mask_val, metadata_val)
    
    print(f"✅ ALL ACCOUNTS INCLUDED: {len(X_train)} training, {len(X_val)} validation")
    print(f"✅ State space: {N_STAGES} states")
    
    # Create stratified training dataset
    print("\n🎯 CREATING STRATIFIED SEQUENCE DATASET")
    print("="*60)
    
    X_train_balanced, y_train_balanced, mask_train_balanced = create_stratified_sequence_dataset(
        X_train, y_train, mask_train, metadata_train,
        target_distribution=[0.40, 0.25, 0.25, 0.10]  # 40/25/25/10
    )
    
    print(f"✅ STRATIFIED TRAINING DATA: {len(X_train)} → {len(X_train_balanced)} sequences")
    print(f"✅ VALIDATION DATA UNCHANGED: {len(X_val)} sequences (natural distribution)")
    
    # Calculate class weights on balanced data
    print("\n🎯 CALCULATING CLASS WEIGHTS ON BALANCED DATA")
    print("="*60)
    
    y_balanced_flat = y_train_balanced[mask_train_balanced == 1]
    target_classes = y_balanced_flat.argmax(axis=1)
    class_counts = np.bincount(target_classes, minlength=N_STAGES)
    
    print("Class distribution in balanced training targets:")
    for i, (name, count) in enumerate(zip(stage_names, class_counts)):
        pct = count / len(target_classes) * 100
        print(f"  {name}: {count:,} ({pct:.1f}%)")
    
    # Balanced class weights (inverse frequency)
    total_samples = len(target_classes)
    class_weights = total_samples / (N_STAGES * class_counts)
    class_weights = class_weights / class_weights.min()  # Normalize to minimum = 1
    
    print("Balanced class weights:")
    for i, (name, weight) in enumerate(zip(stage_names, class_weights)):
        print(f"  {name}: {weight:.3f}")
    
    print(f"Weight ratio (max/min): {class_weights.max()/class_weights.min():.1f}:1")
    
    # Initialize model
    input_size = len(feature_cols)
    model = RNNLSTMHybrid(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        output_size=N_STAGES,
        num_layers=NUM_LAYERS
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Loss function - simple masked cross-entropy
    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    criterion = MaskedCrossEntropyLoss(class_weights=class_weights_tensor, reduction='mean')
    
    print(f"✅ Using baseline MaskedCrossEntropyLoss")
    
    # Progressive training with stratified data
    print(f"\n🚀 TRAINING WITH PROGRESSIVE DIFFICULTY")
    print("="*50)
    
    best_business_score = 0
    best_model_state = None
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        
        # Determine difficulty level
        if epoch <= 10:
            difficulty = "easy"
            train_X = X_train_balanced[:len(X_train_balanced)//3]  # 1/3 of data
            train_y = y_train_balanced[:len(y_train_balanced)//3]
            train_mask = mask_train_balanced[:len(mask_train_balanced)//3]
        elif epoch <= 20:
            difficulty = "medium" 
            train_X = X_train_balanced[:2*len(X_train_balanced)//3]  # 2/3 of data
            train_y = y_train_balanced[:2*len(y_train_balanced)//3]
            train_mask = mask_train_balanced[:2*len(mask_train_balanced)//3]
        else:
            difficulty = "hard"
            train_X = X_train_balanced  # Full data
            train_y = y_train_balanced
            train_mask = mask_train_balanced
        
        # Create data loader
        dataset = TensorDataset(
            torch.FloatTensor(train_X),
            torch.FloatTensor(train_y), 
            torch.FloatTensor(train_mask)
        )
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        for batch_X, batch_y, batch_mask in dataloader:
            batch_X, batch_y, batch_mask = batch_X.to(DEVICE), batch_y.to(DEVICE), batch_mask.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y, batch_mask)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        # Evaluation every 5 epochs
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{EPOCHS} ({difficulty}) - Loss: {avg_loss:.4f}")
            
            # Business performance evaluation
            sample_val = min(100, len(X_val))  # Use sample for speed
            business_metrics = evaluate_business_performance(
                model, X_val[:sample_val], y_val[:sample_val], mask_val[:sample_val], stage_names
            )
            
            # Save best business model
            if business_metrics['business_score'] > best_business_score:
                best_business_score = business_metrics['business_score']
                best_model_state = model.state_dict().copy()
                print("  ✅ New best business model")
    
    # Save best model
    if best_model_state is not None:
        torch.save(best_model_state, 'outputs/model.pth')
        torch.save(best_model_state, 'outputs/best_business_model.pth')
    
    # Save scaler
    with open('outputs/scaler.pkl', 'wb') as f:
        pickle.dump((scaler, feature_cols), f)
    
    print(f"\n✅ Training completed!")
    print(f"Best business score: {best_business_score:.4f}")
    print(f"Model saved to outputs/model.pth")
    print(f"Scaler saved to outputs/scaler.pkl")

if __name__ == "__main__":
    train_model()
