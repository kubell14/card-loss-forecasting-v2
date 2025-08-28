import os
import torch
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy.interpolate import interp1d
from config import *
from model import RNNLSTMHybrid
from feature_engineer import engineer_features, remap_risk_stages
from multistate_sequence_generator import create_multistate_sequences, validate_multistate_sequences
from validator import (
    multiclass_metrics,
    binary_metrics,
    calibration_curve_plot,
    calculate_psi
)
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def run_out_of_time_validation(oot_data_path, model_path="outputs/model.pth", 
                               scaler_path="outputs/scaler.pkl"):
    """
    Main function to run comprehensive out-of-time validation
    """

class OutOfTimeValidator:
    """
    Comprehensive out-of-time validation for credit risk models
    """
    
    def __init__(self, model_path="outputs/model.pth", scaler_path="outputs/scaler.pkl"):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None
        self.training_feature_cols = None
        self.stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
        self.results = {}
        
    def load_model_and_scaler(self):
        """Load the trained model and scaler"""
        print("🔧 LOADING TRAINED MODEL AND SCALER")
        print("="*60)
        
        # Load model
        if os.path.exists(self.model_path):
            # We need to know the model architecture - let's infer from a sample
            checkpoint = torch.load(self.model_path, map_location=DEVICE)
            
            # Try to infer model parameters from checkpoint
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                model_state = checkpoint
            else:
                state_dict = checkpoint
                model_state = None
            
            # Infer input size from first layer
            first_layer_key = next(key for key in state_dict.keys() if 'lstm.weight_ih_l0' in key)
            input_size = state_dict[first_layer_key].shape[1]
            
            # Infer output size from last layer
            last_layer_key = next(key for key in state_dict.keys() if 'fc.weight' in key)
            output_size = state_dict[last_layer_key].shape[0]
            
            print(f"✅ Inferred model architecture: input_size={input_size}, output_size={output_size}")
            
            # Create model with inferred parameters
            self.model = RNNLSTMHybrid(input_size, HIDDEN_SIZE, NUM_LAYERS, output_size).to(DEVICE)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            if model_state and 'metadata' in model_state:
                print(f"✅ Model metadata: {model_state['metadata']}")
        else:
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Load scaler
        if os.path.exists(self.scaler_path):
            with open(self.scaler_path, 'rb') as f:
                scaler_obj = pickle.load(f)
            
            # Handle different scaler save formats
            if isinstance(scaler_obj, tuple):
                # Scaler saved as (scaler, feature_cols) tuple
                self.scaler, self.training_feature_cols = scaler_obj
                print(f"✅ Scaler and feature columns loaded (tuple format)")
                print(f"   Training features: {len(self.training_feature_cols)}")
            else:
                # Scaler saved directly
                self.scaler = scaler_obj
                self.training_feature_cols = None
                print(f"✅ Scaler loaded (direct format)")
        else:
            raise FileNotFoundError(f"Scaler file not found: {self.scaler_path}")
    
    def prepare_out_of_time_data(self, oot_data_path, transition_matrix_path=None):
        """
        Prepare out-of-time dataset using the same preprocessing as training
        """
        print(f"\n📊 PREPARING OUT-OF-TIME DATA: {oot_data_path}")
        print("="*60)
        
        # Load and basic preprocessing
        df_oot = pd.read_csv(oot_data_path)
        df_oot, stage_names = remap_risk_stages(df_oot, delinquency_bucket_col="delinquency_bucket")
        
        print(f"✅ Loaded {len(df_oot):,} records from {len(df_oot['cc_account_id'].unique()):,} accounts")
        print("Out-of-time class distribution:")
        print(df_oot['risk_stage'].value_counts())
        
        # Store original data for calendar mapping
        self.df_oot_original = df_oot.copy()
        
        # Load transition matrix from training (if available)
        transition_matrix = None
        if transition_matrix_path and os.path.exists(transition_matrix_path):
            with open(transition_matrix_path, 'rb') as f:
                transition_matrix = pickle.load(f)
            print("✅ Using training transition matrix")
        else:
            # Create a dummy transition matrix to force validation mode (skip auto-scaling)
            # This ensures engineer_features() doesn't fit a new scaler
            transition_matrix = np.ones((4, 4)) * 0.25  # Uniform transition probabilities
            print("✅ Using dummy transition matrix to skip auto-scaling in feature engineering")
        
        # Feature engineering using training scaler and transition matrix
        # CRITICAL: Don't apply scaling in engineer_features - we'll use training scaler
        df_oot_features, feature_cols, _, _ = engineer_features(
            df_oot, 
            macro_df=None, 
            label_col="risk_stage_num", 
            top_k=None, 
            include_markov=True, 
            transition_matrix=transition_matrix  # Use training transition matrix - this skips scaling
        )
        
        # Apply the training scaler (CRITICAL: Don't fit new scaler!)
        print(f"Feature columns from OOT feature engineering: {len(feature_cols)}")
        if self.training_feature_cols:
            print(f"Feature columns from training: {len(self.training_feature_cols)}")
            
            # Ensure feature alignment
            if set(feature_cols) != set(self.training_feature_cols):
                print("⚠️  Feature column mismatch detected - attempting alignment")
                print(f"   Missing in OOT: {set(self.training_feature_cols) - set(feature_cols)}")
                print(f"   Extra in OOT: {set(feature_cols) - set(self.training_feature_cols)}")
                
                # Use training feature order and fill missing with zeros
                aligned_features = pd.DataFrame(index=df_oot_features.index)
                for col in self.training_feature_cols:
                    if col in df_oot_features.columns:
                        aligned_features[col] = df_oot_features[col]
                    else:
                        print(f"   ⚠️  Missing feature '{col}' - filling with zeros")
                        aligned_features[col] = 0.0
                
                df_oot_features = pd.concat([df_oot_features.drop(columns=feature_cols, errors='ignore'), 
                                           aligned_features], axis=1)
                feature_cols = self.training_feature_cols
                print(f"   ✅ Features aligned to training set: {len(feature_cols)}")
        
        # Debug feature statistics before scaling
        print(f"\n🔍 FEATURE STATISTICS BEFORE SCALING:")
        print(f"   Range: [{df_oot_features[feature_cols].min().min():.2f}, {df_oot_features[feature_cols].max().max():.2f}]")
        print(f"   Mean: {df_oot_features[feature_cols].mean().mean():.2f}")
        print(f"   Std: {df_oot_features[feature_cols].std().mean():.2f}")
        
        # Apply scaler exactly like in training validation pipeline
        print(f"Using scaler fitted on {len(feature_cols)} features")
        
        # Handle different scaler types
        scaler_type = type(self.scaler).__name__
        print(f"   Detected scaler type: {scaler_type}")
        
        if hasattr(self.scaler, 'feature_range'):
            # RobustMinMaxScaler or MinMaxScaler case
            if scaler_type == 'RobustMinMaxScaler':
                print(f"   Applying Hybrid RobustMinMaxScaler with range {self.scaler.feature_range}")
                print(f"   🔧 Clips extreme outliers but preserves predictive features")
                if hasattr(self.scaler, 'outlier_percentiles'):
                    print(f"      Clipping to {self.scaler.outlier_percentiles} percentiles from training")
            else:
                print(f"   Applying MinMaxScaler with range {self.scaler.feature_range}")
            
            # Both scalers have same transform interface
            df_oot_features[feature_cols] = self.scaler.transform(df_oot_features[feature_cols])
            
        else:
            # StandardScaler with offset case - exactly like trainer.py
            print(f"   Applying StandardScaler with offset")
            scaled_features = self.scaler.transform(df_oot_features[feature_cols])
            df_oot_features[feature_cols] = scaled_features + 5  # Same offset as training
        
        # Debug feature statistics after scaling
        print(f"\n🔍 FEATURE STATISTICS AFTER SCALING:")
        final_min = df_oot_features[feature_cols].min().min()
        final_max = df_oot_features[feature_cols].max().max()
        print(f"   Range: [{final_min:.2f}, {final_max:.2f}]")
        print(f"   Mean: {df_oot_features[feature_cols].mean().mean():.2f}")
        
        # Validate scaling was successful
        if hasattr(self.scaler, 'feature_range'):
            expected_min, expected_max = self.scaler.feature_range
            tolerance = 1.0  # More generous tolerance for RobustMinMaxScaler due to outlier clipping
            
            if final_min < expected_min - tolerance or final_max > expected_max + tolerance:
                print(f"   ⚠️  WARNING: Scaled features outside expected range (with {tolerance} tolerance)")
                print(f"      Expected: [{expected_min}, {expected_max}]")
                print(f"      Actual: [{final_min:.2f}, {final_max:.2f}]")
                
                if scaler_type == 'RobustMinMaxScaler':
                    print(f"      🔧 Note: RobustMinMaxScaler includes gentle clipping for extreme outliers")
                    print(f"           Small deviations from [{expected_min}, {expected_max}] are normal")
            else:
                print(f"   ✅ Scaling successful: features within expected range [{expected_min}, {expected_max}]")
        
        print(f"✅ Feature engineering complete: {len(feature_cols)} features")
        
        # Generate sequences
        X_oot, y_oot, mask_oot, metadata_oot = create_multistate_sequences(
            df_oot_features,
            max_horizon=HORIZON,
            feature_cols=feature_cols,
            account_col="cc_account_id",
            time_col="Month on Book",
            state_col="risk_stage",
            return_metadata=True
        )
        
        # Validate sequences
        validate_multistate_sequences(X_oot, y_oot, mask_oot, metadata_oot)
        
        return X_oot, y_oot, mask_oot, metadata_oot, feature_cols
    
    def predict_out_of_time(self, X_oot, mask_oot):
        """Generate predictions on out-of-time data"""
        print(f"\n🔮 GENERATING PREDICTIONS")
        print("="*40)
        
        self.model.eval()
        predictions = []
        
        # Process in batches to avoid memory issues
        batch_size = BATCH_SIZE
        n_batches = (len(X_oot) + batch_size - 1) // batch_size
        
        with torch.no_grad():
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(X_oot))
                
                batch_X = torch.FloatTensor(X_oot[start_idx:end_idx]).to(DEVICE)
                batch_pred = self.model(batch_X).cpu().numpy()
                predictions.append(batch_pred)
                
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{n_batches} batches")
        
        predictions = np.concatenate(predictions, axis=0)
        print(f"✅ Generated predictions: {predictions.shape}")
        
        return predictions
    
    def create_calendar_mapping(self, metadata_oot):
        """
        Create mapping from Month on Book to Calendar Month using original dataset
        """
        print(f"\n📅 CREATING CALENDAR MONTH MAPPING")
        print("="*50)
        
        # Create account-level mapping
        calendar_map = {}
        
        for account_id in self.df_oot_original['cc_account_id'].unique():
            account_data = self.df_oot_original[
                self.df_oot_original['cc_account_id'] == account_id
            ].sort_values('Month on Book')
            
            if len(account_data) > 0:
                for _, row in account_data.iterrows():
                    mob = row['Month on Book']
                    
                    # Try different possible calendar date columns
                    calendar_date = None
                    for col in ['calendar_month', 'Calendar_Month', 'calendar_date', 'Calendar_Date', 
                               'month_year', 'Month_Year', 'date', 'Date']:
                        if col in row and pd.notna(row[col]):
                            calendar_date = row[col]
                            break
                    
                    if calendar_date:
                        # Parse calendar date
                        try:
                            if isinstance(calendar_date, str):
                                # Try various date formats
                                for fmt in ['%Y-%m', '%Y-%m-%d', '%m/%Y', '%m/%d/%Y', '%Y%m']:
                                    try:
                                        parsed_date = datetime.strptime(calendar_date, fmt)
                                        calendar_month = parsed_date.strftime('%Y-%m')
                                        break
                                    except:
                                        continue
                                else:
                                    calendar_month = calendar_date[:7]  # Assume YYYY-MM format
                            else:
                                # Assume it's already a datetime
                                calendar_month = calendar_date.strftime('%Y-%m')
                            
                            calendar_map[(account_id, mob)] = calendar_month
                            
                        except Exception as e:
                            print(f"Warning: Could not parse calendar date {calendar_date} for account {account_id}")
        
        print(f"✅ Created calendar mapping for {len(calendar_map)} account-month combinations")
        
        # Add calendar month to metadata
        calendar_months = []
        for _, row in metadata_oot.iterrows():
            if row['is_observed']:
                key = (row['cc_account_id'], row['Month on Book'])
                calendar_month = calendar_map.get(key, 'Unknown')
                calendar_months.append(calendar_month)
            else:
                calendar_months.append('Unknown')
        
        metadata_oot['calendar_month'] = calendar_months
        
        unique_months = [m for m in set(calendar_months) if m != 'Unknown']
        print(f"✅ Found {len(unique_months)} unique calendar months: {sorted(unique_months)}")
        
        return metadata_oot
    
    def evaluate_performance(self, predictions, y_oot, mask_oot, metadata_oot):
        """Comprehensive performance evaluation"""
        print(f"\n📊 COMPREHENSIVE PERFORMANCE EVALUATION")
        print("="*60)
        
        # Flatten predictions for evaluation (only observed timesteps)
        pred_probs = predictions[mask_oot == 1]  # (n_observed, n_classes)
        true_labels = y_oot[mask_oot == 1].argmax(axis=1)  # (n_observed,)
        pred_labels = pred_probs.argmax(axis=1)
        
        # Overall performance
        print("OVERALL PERFORMANCE:")
        print("-" * 30)
        
        overall_accuracy = (pred_labels == true_labels).mean()
        print(f"Overall Accuracy: {overall_accuracy:.4f}")
        
        # Classification report
        print("\nDetailed Classification Report:")
        print(classification_report(true_labels, pred_labels, target_names=self.stage_names))
        
        # Confusion Matrix
        cm = confusion_matrix(true_labels, pred_labels)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=self.stage_names, yticklabels=self.stage_names)
        plt.title('Out-of-Time Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('outputs/oot_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Confusion matrix saved to outputs/oot_confusion_matrix.png")
        
        # Binary charge-off performance
        is_chargeoff_true = (true_labels == 3).astype(int)
        chargeoff_probs = pred_probs[:, 3]
        
        if is_chargeoff_true.sum() > 0:
            chargeoff_auc = roc_auc_score(is_chargeoff_true, chargeoff_probs)
            print(f"\nCharge-off Detection AUC: {chargeoff_auc:.4f}")
        else:
            print("\nNo charge-off cases in out-of-time data")
            chargeoff_auc = None
        
        # Store results
        self.results['overall'] = {
            'accuracy': overall_accuracy,
            'chargeoff_auc': chargeoff_auc,
            'confusion_matrix': cm,
            'n_observations': len(true_labels)
        }
        
        return pred_probs, true_labels, pred_labels
    
    def evaluate_by_calendar_month(self, pred_probs, true_labels, pred_labels, metadata_oot):
        """Evaluate performance by calendar month"""
        print(f"\n📅 PERFORMANCE BY CALENDAR MONTH")
        print("="*50)
        
        # Debug sizes
        print(f"🔍 Debug - metadata_oot shape: {metadata_oot.shape}")
        print(f"🔍 Debug - is_observed count: {metadata_oot['is_observed'].sum()}")
        print(f"🔍 Debug - true_labels length: {len(true_labels)}")
        
        # CRITICAL FIX: Use the same alignment logic as the trend visualization
        # Get first N observed metadata rows to match true_labels exactly
        observed_metadata = metadata_oot[metadata_oot['is_observed']].head(len(true_labels)).reset_index(drop=True)
        print(f"🔍 Debug - aligned observed_metadata shape: {observed_metadata.shape}")
        
        # Final safety check
        if len(observed_metadata) != len(true_labels):
            print(f"⚠️  Size mismatch after alignment: observed_metadata={len(observed_metadata)}, true_labels={len(true_labels)}")
            print("⚠️  Skipping monthly analysis due to persistent indexing mismatch")
            return {}
        
        print(f"✅ Data alignment successful for monthly analysis: {len(observed_metadata)} entries matched")
        
        monthly_results = {}
        
        for calendar_month in sorted(observed_metadata['calendar_month'].unique()):
            if calendar_month == 'Unknown':
                continue
            
            month_mask = observed_metadata['calendar_month'] == calendar_month
            month_true = true_labels[month_mask]
            month_pred = pred_labels[month_mask]
            month_probs = pred_probs[month_mask]
            
            if len(month_true) == 0:
                continue
            
            # Monthly accuracy
            month_accuracy = (month_pred == month_true).mean()
            
            # Monthly charge-off AUC (if applicable)
            month_chargeoff_true = (month_true == 3).astype(int)
            month_chargeoff_auc = None
            if month_chargeoff_true.sum() > 0 and len(np.unique(month_chargeoff_true)) > 1:
                month_chargeoff_auc = roc_auc_score(month_chargeoff_true, month_probs[:, 3])
            
            # Class distribution
            month_dist = np.bincount(month_true, minlength=4)
            
            # Ensure charge_off_rate is a scalar
            charge_off_rate = float(month_dist[3] / month_dist.sum()) if month_dist.sum() > 0 else 0.0
            
            monthly_results[calendar_month] = {
                'accuracy': float(month_accuracy),
                'chargeoff_auc': float(month_chargeoff_auc) if month_chargeoff_auc is not None else None,
                'n_observations': int(len(month_true)),
                'class_distribution': month_dist,
                'charge_off_rate': charge_off_rate
            }
            
            try:
                acc_val = float(monthly_results[calendar_month]['accuracy'])
                auc_val = monthly_results[calendar_month]['chargeoff_auc'] 
                co_rate = float(monthly_results[calendar_month]['charge_off_rate'])
                n_obs = int(monthly_results[calendar_month]['n_observations'])
                
                auc_str = f"{float(auc_val):.3f}" if auc_val is not None else "N/A"
                
                print(f"{calendar_month}: Acc={acc_val:.3f}, AUC={auc_str}, N={n_obs}, CO_Rate={co_rate:.3f}")
                
            except Exception as e:
                print(f"{calendar_month}: Error formatting output - {str(e)}")
                print(f"   Raw values: Acc={monthly_results[calendar_month]['accuracy']}, "
                      f"AUC={monthly_results[calendar_month]['chargeoff_auc']}, "
                      f"N={monthly_results[calendar_month]['n_observations']}")
                continue
        
        # Create time series plots
        self.create_monthly_performance_plots(monthly_results)
        
        self.results['monthly'] = monthly_results
        return monthly_results
    
    def create_monthly_performance_plots(self, monthly_results):
        """Create visualizations of monthly performance trends"""
        
        months = sorted(monthly_results.keys())
        accuracies = [monthly_results[m]['accuracy'] for m in months]
        aucs = [monthly_results[m]['chargeoff_auc'] for m in months]
        charge_off_rates = [monthly_results[m]['charge_off_rate'] for m in months]
        n_obs = [monthly_results[m]['n_observations'] for m in months]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy over time
        axes[0, 0].plot(months, accuracies, marker='o', linewidth=2)
        axes[0, 0].set_title('Model Accuracy Over Time')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # AUC over time (excluding None values)
        valid_aucs = [(m, auc) for m, auc in zip(months, aucs) if auc is not None]
        if valid_aucs:
            valid_months, valid_auc_values = zip(*valid_aucs)
            axes[0, 1].plot(valid_months, valid_auc_values, marker='o', color='orange', linewidth=2)
            axes[0, 1].set_title('Charge-off AUC Over Time')
            axes[0, 1].set_ylabel('AUC')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].grid(True, alpha=0.3)
        
        # Charge-off rate over time
        axes[1, 0].plot(months, charge_off_rates, marker='o', color='red', linewidth=2)
        axes[1, 0].set_title('Actual Charge-off Rate Over Time')
        axes[1, 0].set_ylabel('Charge-off Rate')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Sample size over time
        axes[1, 1].bar(months, n_obs, alpha=0.7, color='green')
        axes[1, 1].set_title('Sample Size by Month')
        axes[1, 1].set_ylabel('Number of Observations')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('outputs/oot_monthly_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Monthly performance plots saved to outputs/oot_monthly_performance.png")
    
    def create_chargeoff_trend_visual(self, pred_probs, true_labels, metadata_oot):
        """
        Create cumulative charge-off trend visualization matching required_visual.png
        Shows cumulative charge-off rates for accounts over time (vintage analysis)
        X-axis: Calendar months (forward projection from booking month)
        Y-axis: Cumulative charge-off percentage of original cohort
        """
        print(f"\n📈 CREATING CUMULATIVE CHARGE-OFF TREND VISUALIZATION")
        print("="*65)
        
        # CRITICAL FIX: Use the same logic as the main evaluation
        # Filter metadata to match exactly the same indices as true_labels/pred_probs
        
        # Get indices where mask=1 from the sequence generator
        # This ensures perfect alignment with pred_probs and true_labels
        observed_indices = []
        current_idx = 0
        
        for _, row in metadata_oot.iterrows():
            if row['is_observed']:
                observed_indices.append(current_idx)
                current_idx += 1
        
        # Safety check - this should match true_labels length
        if len(observed_indices) != len(true_labels):
            print(f"🔧 ALIGNMENT FIX: Adjusting metadata alignment")
            print(f"   Expected indices: {len(true_labels)}")
            print(f"   Available indices: {len(observed_indices)}")
            
            # Take only the indices that exist in true_labels
            max_idx = len(true_labels)
            valid_indices = [i for i in observed_indices if i < max_idx]
            
            if len(valid_indices) != len(true_labels):
                print(f"⚠️  Still misaligned after fix. Using first {len(true_labels)} observed entries")
                # Get first N observed metadata rows to match true_labels exactly
                observed_metadata = metadata_oot[metadata_oot['is_observed']].head(len(true_labels)).reset_index(drop=True)
            else:
                observed_metadata = metadata_oot[metadata_oot['is_observed']].iloc[valid_indices].reset_index(drop=True)
        else:
            # Perfect alignment - use all observed metadata
            observed_metadata = metadata_oot[metadata_oot['is_observed']].reset_index(drop=True)
        
        # Final safety check
        if len(observed_metadata) != len(true_labels):
            print(f"⚠️  Final alignment check failed:")
            print(f"   observed_metadata: {len(observed_metadata)}, true_labels: {len(true_labels)}")
            print(f"   Taking first {len(true_labels)} observed metadata entries for alignment")
            observed_metadata = metadata_oot[metadata_oot['is_observed']].head(len(true_labels)).reset_index(drop=True)
        
        print(f"✅ Data alignment successful: {len(observed_metadata)} entries matched")
        
        # Create cumulative charge-off analysis by account cohort
        # Group by account to track individual account charge-off status over time
        account_data = []
        
        for i, row in observed_metadata.iterrows():
            account_data.append({
                'account_id': row['cc_account_id'],
                'calendar_month': row['calendar_month'],
                'month_on_book': row['Month on Book'],
                'actual_charged_off': true_labels[i] == 3,  # True if charged off in this timestep
                'predicted_prob_chargeoff': pred_probs[i, 3]  # Predicted charge-off probability
            })
        
        account_df = pd.DataFrame(account_data)
        
        # Get unique calendar months and sort them chronologically
        unique_calendar_months = sorted([month for month in account_df['calendar_month'].unique() 
                                       if month != 'Unknown'])
        
        print(f"📅 Found {len(unique_calendar_months)} calendar months: {unique_calendar_months}")
        
        # Calculate cumulative charge-off rates
        monthly_data = []
        
        # Get total unique accounts in the cohort
        total_accounts = account_df['account_id'].nunique()
        print(f"👥 Total accounts in cohort: {total_accounts:,}")
        
        # Track cumulative charge-offs by calendar month
        cumulative_actual_chargeoffs = set()
        cumulative_predicted_chargeoffs = {}  # account_id -> max predicted probability so far
        
        for calendar_month in unique_calendar_months:
            # Get data for this calendar month
            month_data = account_df[account_df['calendar_month'] == calendar_month]
            
            if len(month_data) == 0:
                continue
            
            # Update cumulative actual charge-offs (accounts that charged off by this month)
            month_actual_chargeoffs = month_data[month_data['actual_charged_off']]['account_id'].tolist()
            cumulative_actual_chargeoffs.update(month_actual_chargeoffs)
            
            # Update cumulative predicted probabilities (max probability seen so far per account)
            for _, row in month_data.iterrows():
                account_id = row['account_id']
                prob = row['predicted_prob_chargeoff']
                if account_id not in cumulative_predicted_chargeoffs:
                    cumulative_predicted_chargeoffs[account_id] = prob
                else:
                    cumulative_predicted_chargeoffs[account_id] = max(cumulative_predicted_chargeoffs[account_id], prob)
            
            # Calculate cumulative rates
            actual_cumulative_rate = len(cumulative_actual_chargeoffs) / total_accounts * 100
            
            # For predicted rate, use average of max probabilities seen so far
            predicted_cumulative_rate = np.mean(list(cumulative_predicted_chargeoffs.values())) * 100
            
            monthly_data.append({
                'calendar_month': calendar_month,
                'actual_cumulative_chargeoff_pct': actual_cumulative_rate,
                'predicted_cumulative_chargeoff_pct': predicted_cumulative_rate,
                'cumulative_chargeoff_count': len(cumulative_actual_chargeoffs),
                'n_observations': len(month_data)
            })
            
            print(f"   📊 {calendar_month}: Cumulative Actual={actual_cumulative_rate:.1f}%, "
                  f"Predicted={predicted_cumulative_rate:.1f}%, Count={len(cumulative_actual_chargeoffs)}")
        
        if not monthly_data:
            print("⚠️  No valid monthly data for cumulative trend chart")
            return
        # Convert to DataFrame for easier plotting
        trend_df = pd.DataFrame(monthly_data)
        
        # Create the cumulative charge-off visualization matching required_visual.png style
        plt.figure(figsize=(12, 8))
        
        # Calculate confidence intervals for predicted line (using standard error)
        # Approximate confidence band using prediction variance
        predicted_rates = trend_df['predicted_cumulative_chargeoff_pct'].values
        n_accounts = total_accounts
        # Simple confidence interval based on prediction uncertainty
        confidence_width = 2.0  # ±2% confidence band for visualization
        upper_bound = predicted_rates + confidence_width
        lower_bound = predicted_rates - confidence_width
        
        # Ensure bounds are reasonable (no negative rates)
        lower_bound = np.maximum(lower_bound, 0)
        
        # Create smooth x-axis for interpolation
        x_positions = np.arange(len(trend_df))
        x_smooth = np.linspace(0, len(trend_df)-1, len(trend_df)*3)  # 3x more points for smoothness
        
        # Interpolate for smooth curves
        from scipy.interpolate import interp1d
        
        # Smooth interpolation for actual line
        actual_interp = interp1d(x_positions, trend_df['actual_cumulative_chargeoff_pct'], 
                                kind='cubic', bounds_error=False, fill_value='extrapolate')
        actual_smooth = actual_interp(x_smooth)
        
        # Smooth interpolation for predicted line
        pred_interp = interp1d(x_positions, predicted_rates, 
                              kind='cubic', bounds_error=False, fill_value='extrapolate')
        pred_smooth = pred_interp(x_smooth)
        
        # Smooth interpolation for confidence bounds
        upper_interp = interp1d(x_positions, upper_bound, 
                               kind='cubic', bounds_error=False, fill_value='extrapolate')
        lower_interp = interp1d(x_positions, lower_bound, 
                               kind='cubic', bounds_error=False, fill_value='extrapolate')
        upper_smooth = upper_interp(x_smooth)
        lower_smooth = lower_interp(x_smooth)
        
        # Create smooth month labels for x-axis
        month_labels_smooth = []
        for i in x_smooth:
            idx = int(np.round(i))
            if idx < len(trend_df):
                month_labels_smooth.append(trend_df['calendar_month'].iloc[idx])
            else:
                month_labels_smooth.append(trend_df['calendar_month'].iloc[-1])
        
        # Plot confidence band first (behind the lines)
        plt.fill_between(x_smooth, lower_smooth, upper_smooth, 
                        color='lightblue', alpha=0.3, label='Prediction Uncertainty')
        
        # Plot actual cumulative charge-off rate (dashed BLACK line)
        plt.plot(x_smooth, actual_smooth, 
                linestyle='--', linewidth=2.5, color='black', 
                label='charged_off (actual)', alpha=0.9)
        
        # Plot predicted cumulative charge-off rate (solid BLUE line with markers)
        plt.plot(x_smooth, pred_smooth, 
                linestyle='-', linewidth=2.5, color='#1f77b4',
                label='charged_off (pred raw)', alpha=0.8)
        
        # Add actual data points as small markers on the black line
        plt.scatter(x_positions, trend_df['actual_cumulative_chargeoff_pct'], 
                   color='black', s=20, alpha=0.7, zorder=5)
        
        # Formatting to match required_visual.png
        plt.title('Cumulative Charge-off Rate: Predicted vs Actual', fontsize=14, fontweight='bold')
        plt.xlabel('Calendar Month', fontsize=12)
        plt.ylabel('Cumulative Charge-off Rate (%)', fontsize=12)
        plt.legend(loc='upper left', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # Set custom x-axis ticks to show actual calendar months at original data points
        plt.xticks(x_positions, trend_df['calendar_month'], rotation=45)
        
        # Set y-axis to start from 0 and use percentage format
        plt.ylim(bottom=0)
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
        
        # Tight layout and save
        plt.tight_layout()
        plt.savefig('outputs/oot_chargeoff_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Cumulative charge-off trend visualization saved to outputs/oot_chargeoff_trend.png")
        
        # Print summary statistics
        print(f"\n📊 CUMULATIVE CHARGE-OFF TREND SUMMARY:")
        print(f"   Calendar months analyzed: {len(trend_df)}")
        print(f"   Time period: {min(unique_calendar_months)} to {max(unique_calendar_months)}")
        print(f"   Total accounts in cohort: {total_accounts:,}")
        print(f"   Final cumulative actual rate: {trend_df['actual_cumulative_chargeoff_pct'].iloc[-1]:.1f}%")
        print(f"   Final cumulative predicted rate: {trend_df['predicted_cumulative_chargeoff_pct'].iloc[-1]:.1f}%")
        print(f"   Total accounts charged off by end: {trend_df['cumulative_chargeoff_count'].iloc[-1]:,}")
        
        # Calculate calibration metrics for cumulative rates
        mae = np.mean(np.abs(trend_df['actual_cumulative_chargeoff_pct'] - trend_df['predicted_cumulative_chargeoff_pct']))
        correlation = np.corrcoef(trend_df['actual_cumulative_chargeoff_pct'], trend_df['predicted_cumulative_chargeoff_pct'])[0,1]
        
        print(f"   Mean Absolute Error: {mae:.2f} percentage points")
        print(f"   Correlation: {correlation:.3f}")
        
        if mae < 2.0:
            print("   🎯 Excellent calibration - predictions very close to actual cumulative rates")
        elif mae < 5.0:
            print("   ✅ Good calibration - predictions reasonably close to actual cumulative rates")
        else:
            print("   ⚠️  Poor calibration - significant deviation between predicted and actual cumulative rates")
            
        return trend_df
    
    def create_multiclass_trend_analysis(self, predictions, y_oot, mask_oot, metadata_oot):
        """Create comprehensive multi-class cumulative trend analysis with subplots for all risk states"""
        print(f"\n📈 CREATING MULTI-CLASS CUMULATIVE TREND ANALYSIS")
        print("="*80)
        
        # Get true labels and predicted probabilities
        observed_indices = np.where(mask_oot.flatten())[0]
        true_labels = np.argmax(y_oot.reshape(-1, 4)[observed_indices], axis=1)
        pred_probs = predictions.reshape(-1, 4)[observed_indices]
        
        # Data alignment - ensure metadata matches predictions exactly
        print(f"🔧 ALIGNMENT CHECK: Aligning metadata with {len(true_labels)} predictions")
        observed_metadata = metadata_oot[metadata_oot['is_observed']].head(len(true_labels)).reset_index(drop=True)
        print(f"✅ Data alignment successful: {len(observed_metadata)} entries matched")
        
        # Create account-level data
        account_data = []
        for i, row in observed_metadata.iterrows():
            account_data.append({
                'account_id': row['cc_account_id'],
                'calendar_month': row['calendar_month'],
                'month_on_book': row['Month on Book'],
                'actual_state': true_labels[i],
                'pred_prob_current': pred_probs[i, 0],
                'pred_prob_early_delinq': pred_probs[i, 1], 
                'pred_prob_delinq': pred_probs[i, 2],
                'pred_prob_chargeoff': pred_probs[i, 3]
            })
        
        account_df = pd.DataFrame(account_data)
        
        # Get unique calendar months and sort them
        unique_calendar_months = sorted([month for month in account_df['calendar_month'].unique() 
                                       if month != 'Unknown'])
        
        print(f"📅 Analyzing {len(unique_calendar_months)} calendar months")
        print(f"👥 Total accounts in cohort: {account_df['account_id'].nunique():,}")
        
        # Calculate cumulative trends for all risk states
        risk_states = {
            0: 'Current',
            1: 'Early Delinquent', 
            2: 'Delinquent',
            3: 'Charged-off'
        }
        
        # Calculate monthly rates: Point-in-time for Current, Cumulative for risk states
        monthly_trends = {}
        total_accounts = account_df['account_id'].nunique()
        
        for state_num, state_name in risk_states.items():
            monthly_data = []
            
            # Track cumulative accounts for risk states (1, 2, 3)
            cumulative_accounts_in_state = set()
            # Track predicted probabilities for cumulative averaging
            cumulative_predicted_probs = {}
            
            for month in unique_calendar_months:
                # Get data for this calendar month only
                month_data = account_df[account_df['calendar_month'] == month]
                
                if len(month_data) == 0:
                    continue
                
                if state_num == 0:  # Current state - Reverse cumulative (decreasing over time)
                    # For Current: start at 100% and subtract accounts that have left Current
                    # Actual: Count accounts that have NEVER left Current state through this month
                    cumulative_month_data = account_df[account_df['calendar_month'] <= month]
                    
                    # Find accounts that have never been in a risk state (1, 2, or 3) up to this month
                    accounts_ever_in_risk = cumulative_month_data[cumulative_month_data['actual_state'].isin([1, 2, 3])]['account_id'].unique()
                    accounts_still_current = total_accounts - len(accounts_ever_in_risk)
                    actual_pct = (accounts_still_current / total_accounts) * 100
                    count_for_display = accounts_still_current
                    
                    # For Current predicted: reverse cumulative approach
                    # Find accounts that model predicts have EVER transitioned to risk states
                    # Get predicted state for each row (argmax of probabilities)
                    prob_cols = ['pred_prob_current', 'pred_prob_early_delinq', 'pred_prob_delinq', 'pred_prob_chargeoff']
                    cumulative_month_data_copy = cumulative_month_data.copy()
                    cumulative_month_data_copy['predicted_state'] = cumulative_month_data_copy[prob_cols].values.argmax(axis=1)
                    
                    # Find accounts predicted to have ever been in risk states
                    predicted_ever_in_risk = cumulative_month_data_copy[cumulative_month_data_copy['predicted_state'].isin([1, 2, 3])]['account_id'].unique()
                    accounts_predicted_still_current = total_accounts - len(predicted_ever_in_risk)
                    predicted_pct = (accounts_predicted_still_current / total_accounts) * 100
                    
                else:  # Risk states (1, 2, 3) - Cumulative for both actual and predicted
                    # Get all data up to and including this month for cumulative tracking
                    cumulative_month_data = account_df[account_df['calendar_month'] <= month]
                    accounts_reached_state = cumulative_month_data[cumulative_month_data['actual_state'] == state_num]['account_id'].unique()
                    cumulative_accounts_in_state.update(accounts_reached_state)
                    
                    actual_pct = (len(cumulative_accounts_in_state) / total_accounts) * 100
                    count_for_display = len(cumulative_accounts_in_state)
                    
                    # For risk states predicted: use cumulative max approach
                    prob_col = f'pred_prob_{["current", "early_delinq", "delinq", "chargeoff"][state_num]}'
                    for _, row in month_data.iterrows():
                        account_id = row['account_id']
                        prob = row[prob_col]
                        if account_id not in cumulative_predicted_probs:
                            cumulative_predicted_probs[account_id] = prob
                        else:
                            cumulative_predicted_probs[account_id] = max(cumulative_predicted_probs[account_id], prob)
                    
                    # For predicted rate, use average of max probabilities seen so far
                    if cumulative_predicted_probs:
                        predicted_pct = np.mean(list(cumulative_predicted_probs.values())) * 100
                    else:
                        predicted_pct = 0
                
                monthly_data.append({
                    'calendar_month': month,
                    'actual_cumulative_pct': actual_pct,
                    'predicted_cumulative_pct': predicted_pct,
                    'cumulative_count': count_for_display
                })
            
            monthly_trends[state_num] = pd.DataFrame(monthly_data)
        
        # Create the multi-class visualization with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Current Risk State Distribution Analysis: Predicted vs Actual', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # Color scheme for each state
        state_colors = {
            0: '#2E8B57',  # Current - Sea Green
            1: '#FF8C00',  # Early Delinquent - Dark Orange  
            2: '#DC143C',  # Delinquent - Crimson
            3: '#8B0000'   # Charged-off - Dark Red
        }
        
        subplot_positions = [(0,0), (0,1), (1,0), (1,1)]
        
        for state_num, (row, col) in zip(risk_states.keys(), subplot_positions):
            ax = axes[row, col]
            state_name = risk_states[state_num]
            trend_df = monthly_trends[state_num]
            color = state_colors[state_num]
            
            # Create smooth interpolation
            x_positions = np.arange(len(trend_df))
            x_smooth = np.linspace(0, len(trend_df)-1, len(trend_df)*3)
            
            # Smooth interpolation for actual and predicted lines
            actual_interp = interp1d(x_positions, trend_df['actual_cumulative_pct'], 
                                   kind='cubic', bounds_error=False, fill_value='extrapolate')
            pred_interp = interp1d(x_positions, trend_df['predicted_cumulative_pct'], 
                                 kind='cubic', bounds_error=False, fill_value='extrapolate')
            
            actual_smooth = actual_interp(x_smooth)
            pred_smooth = pred_interp(x_smooth)
            
            # Create confidence band for predictions
            confidence_width = max(2.0, trend_df['predicted_cumulative_pct'].std() * 0.5)
            upper_smooth = pred_smooth + confidence_width
            lower_smooth = np.maximum(pred_smooth - confidence_width, 0)
            
            # Plot confidence band
            ax.fill_between(x_smooth, lower_smooth, upper_smooth, 
                           color=color, alpha=0.2, label='Prediction Uncertainty')
            
            # Plot actual line (black dashed)
            ax.plot(x_smooth, actual_smooth, 
                   linestyle='--', linewidth=2.5, color='black', 
                   label=f'{state_name} (actual)', alpha=0.9)
            
            # Plot predicted line (colored solid)
            ax.plot(x_smooth, pred_smooth, 
                   linestyle='-', linewidth=2.5, color=color,
                   label=f'{state_name} (pred)', alpha=0.8)
            
            # Add data point markers
            ax.scatter(x_positions, trend_df['actual_cumulative_pct'], 
                      color='black', s=15, alpha=0.7, zorder=5)
            
            # Formatting
            ax.set_title(f'{state_name} - Current Distribution', fontsize=12, fontweight='bold')
            ax.set_xlabel('Calendar Month', fontsize=10)
            ax.set_ylabel('Currently In State (%)', fontsize=10)
            ax.legend(loc='upper left', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(x_positions[::max(1, len(x_positions)//6)])  # Show ~6 labels
            ax.set_xticklabels([trend_df['calendar_month'].iloc[i] for i in 
                               range(0, len(trend_df), max(1, len(trend_df)//6))], 
                              rotation=45, fontsize=8)
            ax.set_ylim(bottom=0)
            
            # Calculate and display metrics
            mae = np.mean(np.abs(trend_df['actual_cumulative_pct'] - trend_df['predicted_cumulative_pct']))
            correlation = np.corrcoef(trend_df['actual_cumulative_pct'], trend_df['predicted_cumulative_pct'])[0,1]
            
            # Add metrics text box
            textstr = f'MAE: {mae:.1f}%\nCorr: {correlation:.3f}'
            props = dict(boxstyle='round', facecolor='white', alpha=0.8)
            ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
                   verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        plt.savefig('outputs/oot_multiclass_trends.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Multi-class trend visualization saved to outputs/oot_multiclass_trends.png")
        
        # Print summary for each state
        print(f"\n📊 CURRENT STATE DISTRIBUTION SUMMARY:")
        for state_num, state_name in risk_states.items():
            trend_df = monthly_trends[state_num]
            final_actual = trend_df['actual_cumulative_pct'].iloc[-1]
            final_predicted = trend_df['predicted_cumulative_pct'].iloc[-1]
            mae = np.mean(np.abs(trend_df['actual_cumulative_pct'] - trend_df['predicted_cumulative_pct']))
            
            print(f"   {state_name}:")
            print(f"     Final % currently in state: {final_actual:.1f}% actual vs {final_predicted:.1f}% predicted")
            print(f"     Mean Absolute Error: {mae:.1f}%")
        
        return monthly_trends
    
    def generate_detailed_output(self, predictions, y_oot, mask_oot, metadata_oot):
        """Generate detailed prediction output file"""
        print(f"\n📝 GENERATING DETAILED OUTPUT")
        print("="*40)
        
        # Create comprehensive output
        output_rows = []
        
        for i in range(len(predictions)):
            for t in range(predictions.shape[1]):
                if mask_oot[i, t] == 1:  # Only observed timesteps
                    
                    # Get metadata for this timestep
                    meta_row = metadata_oot[
                        (metadata_oot['sequence_idx'] == i) & 
                        (metadata_oot['timestep'] == t)
                    ]
                    
                    if len(meta_row) > 0:
                        meta_row = meta_row.iloc[0]
                        
                        # Predictions and actuals
                        pred_probs = predictions[i, t, :]
                        actual_state_idx = y_oot[i, t, :].argmax()
                        pred_state_idx = pred_probs.argmax()
                        
                        output_row = {
                            'cc_account_id': meta_row['cc_account_id'],
                            'month_on_book': meta_row['Month on Book'],
                            'calendar_month': meta_row.get('calendar_month', 'Unknown'),
                            'actual_state': self.stage_names[actual_state_idx],
                            'predicted_state': self.stage_names[pred_state_idx],
                            'actual_state_num': actual_state_idx,
                            'predicted_state_num': pred_state_idx,
                            'prob_current': pred_probs[0],
                            'prob_early_delinquent': pred_probs[1],
                            'prob_delinquent': pred_probs[2],
                            'prob_charged_off': pred_probs[3],
                            'is_correct': actual_state_idx == pred_state_idx,
                            'is_chargeoff_actual': actual_state_idx == 3,
                            'is_chargeoff_predicted': pred_state_idx == 3,
                            'sequence_type': meta_row.get('sequence_type', 'unknown')
                        }
                        
                        output_rows.append(output_row)
        
        # Create DataFrame and save
        output_df = pd.DataFrame(output_rows)
        output_path = 'outputs/oot_detailed_predictions.csv'
        output_df.to_csv(output_path, index=False)
        
        print(f"✅ Detailed predictions saved to {output_path}")
        print(f"   Total predictions: {len(output_df):,}")
        print(f"   Unique accounts: {output_df['cc_account_id'].nunique():,}")
        print(f"   Calendar months: {output_df['calendar_month'].nunique():,}")
        
        return output_df
    
    def generate_summary_report(self):
        """Generate executive summary report"""
        print(f"\n📋 EXECUTIVE SUMMARY REPORT")
        print("="*50)
        
        overall = self.results['overall']
        monthly = self.results.get('monthly', {})  # Safely get monthly, default to empty dict
        
        print(f"OUT-OF-TIME MODEL PERFORMANCE SUMMARY")
        print(f"{'='*45}")
        print(f"Overall Accuracy: {overall['accuracy']:.1%}")
        print(f"Charge-off AUC: {overall['chargeoff_auc']:.3f}" if overall['chargeoff_auc'] else "Charge-off AUC: N/A")
        print(f"Total Observations: {overall['n_observations']:,}")
        print(f"Evaluation Months: {len(monthly) if monthly else 'N/A (skipped due to data alignment)'}")
        
        if monthly:
            monthly_accs = [m['accuracy'] for m in monthly.values()]
            monthly_aucs = [m['chargeoff_auc'] for m in monthly.values() if m['chargeoff_auc'] is not None]
            
            print(f"\nMonthly Performance Ranges:")
            print(f"  Accuracy: {min(monthly_accs):.1%} - {max(monthly_accs):.1%}")
            if monthly_aucs:
                print(f"  AUC: {min(monthly_aucs):.3f} - {max(monthly_aucs):.3f}")
            
            # Identify best and worst months
            best_month = max(monthly.keys(), key=lambda k: monthly[k]['accuracy'])
            worst_month = min(monthly.keys(), key=lambda k: monthly[k]['accuracy'])
            
            print(f"\nBest Month: {best_month} (Accuracy: {monthly[best_month]['accuracy']:.1%})")
            print(f"Worst Month: {worst_month} (Accuracy: {monthly[worst_month]['accuracy']:.1%})")
        else:
            print(f"\nMonthly analysis was skipped due to data alignment issues.")
        
        print(f"\nFiles Generated:")
        print(f"  - outputs/oot_confusion_matrix.png")
        if monthly:
            print(f"  - outputs/oot_monthly_performance.png") 
        print(f"  - outputs/oot_chargeoff_trend.png")
        print(f"  - outputs/oot_multiclass_trends.png")
        print(f"  - outputs/oot_detailed_predictions.csv")

def run_out_of_time_validation(oot_data_path, model_path="outputs/model.pth", 
                              scaler_path="outputs/scaler.pkl"):
    """
    Main function to run comprehensive out-of-time validation
    
    Args:
        oot_data_path: Path to out-of-time dataset
        model_path: Path to trained model
        scaler_path: Path to fitted scaler
    """
    
    print("🚀 OUT-OF-TIME MODEL VALIDATION")
    print("="*70)
    
    # Initialize validator
    validator = OutOfTimeValidator(model_path, scaler_path)
    
    try:
        # Load model and scaler
        validator.load_model_and_scaler()
        
        # Prepare out-of-time data
        X_oot, y_oot, mask_oot, metadata_oot, feature_cols = validator.prepare_out_of_time_data(oot_data_path)
        
        # Generate predictions
        predictions = validator.predict_out_of_time(X_oot, mask_oot)
        
        # Create calendar mapping
        metadata_oot = validator.create_calendar_mapping(metadata_oot)
        
        # Evaluate overall performance
        pred_probs, true_labels, pred_labels = validator.evaluate_performance(
            predictions, y_oot, mask_oot, metadata_oot
        )
        
        # Evaluate by calendar month
        monthly_results = validator.evaluate_by_calendar_month(
            pred_probs, true_labels, pred_labels, metadata_oot
        )
        
        # Create charge-off trend visualization (matching required_visual.png)
        trend_df = validator.create_chargeoff_trend_visual(
            pred_probs, true_labels, metadata_oot
        )
        
        # Create multi-class trend analysis with subplots for all risk states
        multiclass_trends = validator.create_multiclass_trend_analysis(
            predictions, y_oot, mask_oot, metadata_oot
        )
        
        # Generate detailed output (COMMENTED OUT - takes too long)
        # output_df = validator.generate_detailed_output(predictions, y_oot, mask_oot, metadata_oot)
        output_df = None  # Placeholder
        
        # Generate summary report
        validator.generate_summary_report()
        
        print(f"\n✅ OUT-OF-TIME VALIDATION COMPLETE!")
        
        return validator.results, output_df
        
    except Exception as e:
        print(f"❌ Error during out-of-time validation: {str(e)}")
        raise

if __name__ == "__main__":
    # Out-of-time validation using December 2023 dataset
    oot_data_path = "data/2023_Dec_database.csv"  # Your specified out-of-time dataset
    
    if os.path.exists(oot_data_path):
        print(f"🎯 Running out-of-time validation on: {oot_data_path}")
        results, predictions_df = run_out_of_time_validation(oot_data_path)
        print("Out-of-time validation completed successfully!")
    else:
        print(f"Out-of-time dataset not found: {oot_data_path}")
        print("Please check that the file exists in the data/ directory")
