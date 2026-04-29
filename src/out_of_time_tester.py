"""
out_of_time_tester.py - Fixed version with all critical bugs resolved.

Changes from original:
  BUG-1: RNNLSTMHybrid constructor now receives all required params (horizon, output_size, dropout)
         from the saved checkpoint rather than hardcoded config values.
  BUG-2: predict_out_of_time() now computes and passes seq_lens to model.forward().
  BUG-3: Config mismatch resolved — model architecture loaded entirely from checkpoint.
  BUG-4: validator.py now exists as a proper module.
  MINOR: create_multistate_sequences default param fixed (was {HORIZON} set literal).
"""

import os
import torch
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy.interpolate import interp1d
from config import DEVICE, HORIZON, BATCH_SIZE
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


class OutOfTimeValidator:
    """
    Comprehensive out-of-time validation for credit risk models.
    
    Loads model architecture from checkpoint to avoid config mismatches.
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
        """Load the trained model and scaler — architecture from checkpoint, not config."""
        print("🔧 LOADING TRAINED MODEL AND SCALER")
        print("=" * 60)
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # --- Load checkpoint and extract full config ---
        checkpoint = torch.load(self.model_path, map_location=DEVICE)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            model_config = checkpoint.get('model_config', {})
        else:
            state_dict = checkpoint
            model_config = {}
        
        # --- Determine model architecture ---
        # Prefer explicit config from checkpoint; fall back to inference from weights
        if model_config:
            input_size = model_config['input_size']
            hidden_size = model_config['hidden_size']
            num_layers = model_config['num_layers']
            horizon = model_config.get('horizon', HORIZON)
            output_size = model_config.get('output_size', 4)
            dropout = model_config.get('dropout', 0.2)
            print(f"✅ Model config loaded from checkpoint")
        else:
            # Infer from weight shapes
            ih_key = next(k for k in state_dict if 'lstm.weight_ih_l0' in k)
            fc_key = next(k for k in state_dict if 'fc' in k and 'weight' in k)
            input_size = state_dict[ih_key].shape[1]
            hidden_size = state_dict[ih_key].shape[0] // 4  # LSTM gate expansion
            num_layers = sum(1 for k in state_dict if 'lstm.weight_ih_l' in k)
            fc_out = state_dict[fc_key].shape[0]
            output_size = 4
            horizon = fc_out // output_size
            dropout = 0.2
            print(f"✅ Model architecture inferred from weights")
        
        print(f"   input_size={input_size}, hidden_size={hidden_size}, "
              f"num_layers={num_layers}, horizon={horizon}, output_size={output_size}")
        
        # --- FIX BUG-1: Pass ALL required params including horizon ---
        self.model = RNNLSTMHybrid(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=dropout
        ).to(DEVICE)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model_horizon = horizon
        
        print(f"✅ Model loaded: {sum(p.numel() for p in self.model.parameters()):,} parameters")
        
        if isinstance(checkpoint, dict) and 'performance' in checkpoint:
            perf = checkpoint['performance']
            print(f"   Training accuracy: {perf.get('validation_accuracy', 'N/A')}")
            print(f"   Charge-off AUC: {perf.get('chargeoff_auc', 'N/A')}")
        
        # --- Load scaler ---
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {self.scaler_path}")
        
        with open(self.scaler_path, 'rb') as f:
            scaler_obj = pickle.load(f)
        
        if isinstance(scaler_obj, tuple):
            self.scaler, self.training_feature_cols = scaler_obj
            print(f"✅ Scaler loaded with {len(self.training_feature_cols)} feature columns")
        else:
            self.scaler = scaler_obj
            self.training_feature_cols = None
            print(f"✅ Scaler loaded (direct format)")
    
    def prepare_out_of_time_data(self, oot_data_path, transition_matrix_path=None):
        """
        Prepare out-of-time dataset using the same preprocessing as training.
        """
        print(f"\n📊 PREPARING OUT-OF-TIME DATA: {oot_data_path}")
        print("=" * 60)
        
        # Load and basic preprocessing
        df_oot = pd.read_csv(oot_data_path)
        df_oot, stage_names = remap_risk_stages(df_oot, delinquency_bucket_col="delinquency_bucket")
        
        print(f"✅ Loaded {len(df_oot):,} records from {len(df_oot['cc_account_id'].unique()):,} accounts")
        print("Out-of-time class distribution:")
        print(df_oot['risk_stage'].value_counts())
        
        # Store for calendar mapping
        self.df_oot_original = df_oot.copy()
        
        # Load or create transition matrix
        transition_matrix = None
        if transition_matrix_path and os.path.exists(transition_matrix_path):
            with open(transition_matrix_path, 'rb') as f:
                transition_matrix = pickle.load(f)
            print("✅ Using training transition matrix")
        else:
            transition_matrix = np.ones((4, 4)) * 0.25
            print("✅ Using uniform transition matrix (validation mode)")
        
        # Feature engineering — don't fit new scaler
        df_oot_features, feature_cols, _, _ = engineer_features(
            df_oot,
            macro_df=None,
            label_col="risk_stage_num",
            top_k=None,
            include_markov=True,
            transition_matrix=transition_matrix
        )
        
        # Align features to training set
        if self.training_feature_cols:
            print(f"Feature columns from OOT: {len(feature_cols)}")
            print(f"Feature columns from training: {len(self.training_feature_cols)}")
            
            if set(feature_cols) != set(self.training_feature_cols):
                missing = set(self.training_feature_cols) - set(feature_cols)
                extra = set(feature_cols) - set(self.training_feature_cols)
                if missing:
                    print(f"   Missing in OOT: {missing}")
                if extra:
                    print(f"   Extra in OOT (will be dropped): {extra}")
                
                for col in missing:
                    df_oot_features[col] = 0.0
                
                feature_cols = self.training_feature_cols
                print(f"   ✅ Features aligned to training set: {len(feature_cols)}")
        
        # Apply training scaler
        print(f"\n🔍 Feature stats before scaling:")
        print(f"   Range: [{df_oot_features[feature_cols].min().min():.2f}, "
              f"{df_oot_features[feature_cols].max().max():.2f}]")
        
        scaler_type = type(self.scaler).__name__
        print(f"   Scaler type: {scaler_type}")
        
        if hasattr(self.scaler, 'feature_range'):
            df_oot_features[feature_cols] = self.scaler.transform(
                df_oot_features[feature_cols].values
            )
        else:
            scaled = self.scaler.transform(df_oot_features[feature_cols].values)
            df_oot_features[feature_cols] = scaled + 5
        
        print(f"🔍 Feature stats after scaling:")
        print(f"   Range: [{df_oot_features[feature_cols].min().min():.2f}, "
              f"{df_oot_features[feature_cols].max().max():.2f}]")
        
        # Generate sequences using the corrected horizon
        X_oot, y_oot, mask_oot, metadata_oot = create_multistate_sequences(
            df_oot_features,
            max_horizon=self.model_horizon,
            feature_cols=feature_cols,
            account_col="cc_account_id",
            time_col="Month on Book",
            state_col="risk_stage",
            return_metadata=True
        )
        
        validate_multistate_sequences(X_oot, y_oot, mask_oot, metadata_oot)
        
        return X_oot, y_oot, mask_oot, metadata_oot, feature_cols
    
    def predict_out_of_time(self, X_oot, mask_oot):
        """
        Generate predictions on out-of-time data.
        
        FIX BUG-2: Computes seq_lens from mask and passes to model.forward().
        """
        print(f"\n🔮 GENERATING PREDICTIONS")
        print("=" * 40)
        
        self.model.eval()
        predictions = []
        
        batch_size = BATCH_SIZE
        n_batches = (len(X_oot) + batch_size - 1) // batch_size
        
        with torch.no_grad():
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(X_oot))
                
                batch_X = torch.FloatTensor(X_oot[start_idx:end_idx]).to(DEVICE)
                batch_mask = torch.FloatTensor(mask_oot[start_idx:end_idx])
                
                # FIX BUG-2: Compute sequence lengths from mask
                # Each row's seq_len = number of observed timesteps (mask == 1)
                batch_seq_lens = batch_mask.sum(dim=1).long().clamp(min=1)
                
                batch_pred = self.model(batch_X, batch_seq_lens).cpu().numpy()
                predictions.append(batch_pred)
                
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{n_batches} batches")
        
        predictions = np.concatenate(predictions, axis=0)
        print(f"✅ Generated predictions: {predictions.shape}")
        
        return predictions
    
    def create_calendar_mapping(self, metadata_oot):
        """Create mapping from Month on Book to Calendar Month using original dataset."""
        print(f"\n📅 CREATING CALENDAR MONTH MAPPING")
        print("=" * 50)
        
        calendar_map = {}
        
        for account_id in self.df_oot_original['cc_account_id'].unique():
            account_data = self.df_oot_original[
                self.df_oot_original['cc_account_id'] == account_id
            ].sort_values('Month on Book')
            
            if len(account_data) == 0:
                continue
                
            for _, row in account_data.iterrows():
                mob = row['Month on Book']
                calendar_date = None
                
                for col in ['calendar_month', 'Calendar_Month', 'calendar_date',
                           'Calendar_Date', 'month_year', 'Month_Year',
                           'measurement_date', 'date', 'Date']:
                    if col in row and pd.notna(row[col]):
                        calendar_date = row[col]
                        break
                
                if calendar_date:
                    try:
                        if isinstance(calendar_date, str):
                            for fmt in ['%Y-%m', '%Y-%m-%d', '%m/%Y', '%m/%d/%Y', '%Y%m']:
                                try:
                                    parsed = datetime.strptime(calendar_date, fmt)
                                    calendar_month = parsed.strftime('%Y-%m')
                                    break
                                except ValueError:
                                    continue
                            else:
                                calendar_month = str(calendar_date)[:7]
                        elif hasattr(calendar_date, 'strftime'):
                            calendar_month = calendar_date.strftime('%Y-%m')
                        else:
                            calendar_month = str(calendar_date)[:7]
                        
                        calendar_map[(account_id, mob)] = calendar_month
                    except Exception:
                        pass
        
        print(f"✅ Calendar mapping for {len(calendar_map)} account-month pairs")
        
        # Add to metadata
        calendar_months = []
        for _, row in metadata_oot.iterrows():
            if row['is_observed']:
                key = (row['cc_account_id'], row['Month on Book'])
                calendar_months.append(calendar_map.get(key, 'Unknown'))
            else:
                calendar_months.append('Unknown')
        
        metadata_oot['calendar_month'] = calendar_months
        
        unique_months = sorted(set(m for m in calendar_months if m != 'Unknown'))
        print(f"✅ Found {len(unique_months)} unique calendar months: {unique_months}")
        
        return metadata_oot
    
    def evaluate_performance(self, predictions, y_oot, mask_oot, metadata_oot):
        """Comprehensive performance evaluation using validator utilities."""
        print(f"\n📊 COMPREHENSIVE PERFORMANCE EVALUATION")
        print("=" * 60)
        
        # Flatten to observed timesteps only
        # predictions shape: (n_accounts, horizon, n_classes)
        # y_oot shape: (n_accounts, horizon, n_classes) — one-hot
        pred_probs = predictions[mask_oot == 1]          # (n_observed, n_classes)
        true_labels = y_oot[mask_oot == 1].argmax(axis=1)  # (n_observed,)
        pred_labels = pred_probs.argmax(axis=1)
        
        # --- Multi-class metrics ---
        mc_results = multiclass_metrics(true_labels, pred_labels, pred_probs, self.stage_names)
        
        print("OVERALL PERFORMANCE:")
        print("-" * 30)
        print(f"Overall Accuracy: {mc_results['accuracy']:.4f}")
        print(f"Macro F1: {mc_results['macro_f1']:.4f}")
        print(f"Weighted F1: {mc_results['weighted_f1']:.4f}")
        
        print("\nDetailed Classification Report:")
        print(classification_report(true_labels, pred_labels, target_names=self.stage_names))
        
        # Confusion matrix plot
        cm = mc_results['confusion_matrix']
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d',
                    xticklabels=self.stage_names, yticklabels=self.stage_names,
                    cmap='Blues')
        plt.title('Out-of-Time Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        os.makedirs('outputs', exist_ok=True)
        plt.savefig('outputs/oot_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Confusion matrix saved to outputs/oot_confusion_matrix.png")
        
        # --- Binary charge-off metrics ---
        is_chargeoff = (true_labels == 3).astype(int)
        chargeoff_probs = pred_probs[:, 3]
        
        if is_chargeoff.sum() > 0 and len(np.unique(is_chargeoff)) > 1:
            bin_results = binary_metrics(is_chargeoff, chargeoff_probs)
            chargeoff_auc = bin_results['auc']
            print(f"\nCharge-off Detection:")
            print(f"  AUC: {chargeoff_auc:.4f}" if chargeoff_auc else "  AUC: N/A")
            print(f"  Average Precision: {bin_results['average_precision']:.4f}" 
                  if bin_results['average_precision'] else "  Average Precision: N/A")
            print(f"  Prevalence: {bin_results['prevalence']:.4f}")
            
            # Calibration plot
            cal_results = calibration_curve_plot(
                true_labels, pred_probs, n_bins=10, class_idx=3,
                class_name='Charged-off', save_path='outputs/oot_calibration.png'
            )
            print(f"  ECE: {cal_results['ece']:.4f}")
        else:
            chargeoff_auc = None
            print("\nNo charge-off cases in out-of-time data")
        
        # Store results
        self.results['overall'] = {
            'accuracy': mc_results['accuracy'],
            'macro_f1': mc_results['macro_f1'],
            'weighted_f1': mc_results['weighted_f1'],
            'chargeoff_auc': chargeoff_auc,
            'confusion_matrix': cm,
            'n_observations': len(true_labels),
            'per_class': mc_results['per_class']
        }
        
        return pred_probs, true_labels, pred_labels
    
    def evaluate_by_calendar_month(self, pred_probs, true_labels, pred_labels, metadata_oot):
        """Evaluate performance by calendar month."""
        print(f"\n📅 PERFORMANCE BY CALENDAR MONTH")
        print("=" * 50)
        
        # Align metadata with flattened predictions
        observed_metadata = metadata_oot[metadata_oot['is_observed']].head(
            len(true_labels)
        ).reset_index(drop=True)
        
        if len(observed_metadata) != len(true_labels):
            print(f"⚠️  Alignment issue: metadata={len(observed_metadata)}, labels={len(true_labels)}")
            print("   Skipping monthly analysis")
            return {}
        
        monthly_results = {}
        
        for calendar_month in sorted(observed_metadata['calendar_month'].unique()):
            if calendar_month == 'Unknown':
                continue
            
            mask = observed_metadata['calendar_month'] == calendar_month
            month_true = true_labels[mask]
            month_pred = pred_labels[mask]
            month_probs = pred_probs[mask]
            
            if len(month_true) == 0:
                continue
            
            accuracy = float((month_pred == month_true).mean())
            
            # Charge-off AUC
            chargeoff_binary = (month_true == 3).astype(int)
            chargeoff_auc = None
            if chargeoff_binary.sum() > 0 and len(np.unique(chargeoff_binary)) > 1:
                chargeoff_auc = float(roc_auc_score(chargeoff_binary, month_probs[:, 3]))
            
            dist = np.bincount(month_true, minlength=4)
            co_rate = float(dist[3] / dist.sum()) if dist.sum() > 0 else 0.0
            
            monthly_results[calendar_month] = {
                'accuracy': accuracy,
                'chargeoff_auc': chargeoff_auc,
                'n_observations': int(len(month_true)),
                'class_distribution': dist,
                'charge_off_rate': co_rate
            }
            
            auc_str = f"{chargeoff_auc:.3f}" if chargeoff_auc is not None else "N/A"
            print(f"  {calendar_month}: Acc={accuracy:.3f}, AUC={auc_str}, "
                  f"N={len(month_true)}, CO_Rate={co_rate:.3f}")
        
        if monthly_results:
            self.create_monthly_performance_plots(monthly_results)
        
        self.results['monthly'] = monthly_results
        return monthly_results
    
    def create_monthly_performance_plots(self, monthly_results):
        """Create visualizations of monthly performance trends."""
        months = sorted(monthly_results.keys())
        accuracies = [monthly_results[m]['accuracy'] for m in months]
        aucs = [monthly_results[m]['chargeoff_auc'] for m in months]
        charge_off_rates = [monthly_results[m]['charge_off_rate'] for m in months]
        n_obs = [monthly_results[m]['n_observations'] for m in months]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        axes[0, 0].plot(months, accuracies, marker='o', linewidth=2)
        axes[0, 0].set_title('Model Accuracy Over Time')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        valid_aucs = [(m, a) for m, a in zip(months, aucs) if a is not None]
        if valid_aucs:
            vm, va = zip(*valid_aucs)
            axes[0, 1].plot(vm, va, marker='o', color='orange', linewidth=2)
        axes[0, 1].set_title('Charge-off AUC Over Time')
        axes[0, 1].set_ylabel('AUC')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(months, charge_off_rates, marker='o', color='red', linewidth=2)
        axes[1, 0].set_title('Actual Charge-off Rate Over Time')
        axes[1, 0].set_ylabel('Charge-off Rate')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].bar(months, n_obs, alpha=0.7, color='green')
        axes[1, 1].set_title('Sample Size by Month')
        axes[1, 1].set_ylabel('Number of Observations')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('outputs/oot_monthly_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Monthly performance plots saved")
    
    def create_chargeoff_trend_visual(self, pred_probs, true_labels, metadata_oot):
        """Create cumulative charge-off trend visualization."""
        print(f"\n📈 CREATING CUMULATIVE CHARGE-OFF TREND VISUALIZATION")
        print("=" * 65)
        
        observed_metadata = metadata_oot[metadata_oot['is_observed']].head(
            len(true_labels)
        ).reset_index(drop=True)
        
        if len(observed_metadata) != len(true_labels):
            print(f"⚠️  Alignment failed — skipping charge-off trend")
            return None
        
        account_data = pd.DataFrame({
            'account_id': observed_metadata['cc_account_id'].values,
            'calendar_month': observed_metadata['calendar_month'].values,
            'month_on_book': observed_metadata['Month on Book'].values,
            'actual_charged_off': true_labels == 3,
            'predicted_prob_chargeoff': pred_probs[:, 3]
        })
        
        unique_months = sorted(m for m in account_data['calendar_month'].unique() if m != 'Unknown')
        total_accounts = account_data['account_id'].nunique()
        
        print(f"📅 {len(unique_months)} calendar months, {total_accounts:,} accounts")
        
        monthly_data = []
        cum_actual = set()
        cum_pred_probs = {}
        
        for month in unique_months:
            mdata = account_data[account_data['calendar_month'] == month]
            if len(mdata) == 0:
                continue
            
            cum_actual.update(mdata[mdata['actual_charged_off']]['account_id'].tolist())
            
            for _, row in mdata.iterrows():
                aid = row['account_id']
                prob = row['predicted_prob_chargeoff']
                cum_pred_probs[aid] = max(cum_pred_probs.get(aid, 0), prob)
            
            actual_rate = len(cum_actual) / total_accounts * 100
            pred_rate = np.mean(list(cum_pred_probs.values())) * 100
            
            monthly_data.append({
                'calendar_month': month,
                'actual_cumulative_chargeoff_pct': actual_rate,
                'predicted_cumulative_chargeoff_pct': pred_rate,
                'cumulative_chargeoff_count': len(cum_actual)
            })
        
        if not monthly_data:
            print("⚠️  No valid monthly data")
            return None
        
        trend_df = pd.DataFrame(monthly_data)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))
        x = np.arange(len(trend_df))
        
        ax.plot(x, trend_df['actual_cumulative_chargeoff_pct'],
                'k--', linewidth=2.5, label='Actual', alpha=0.9)
        ax.plot(x, trend_df['predicted_cumulative_chargeoff_pct'],
                '-', linewidth=2.5, color='#1f77b4', label='Predicted', alpha=0.8)
        ax.scatter(x, trend_df['actual_cumulative_chargeoff_pct'],
                   color='black', s=20, zorder=5)
        
        # Confidence band
        pred_vals = trend_df['predicted_cumulative_chargeoff_pct'].values
        ax.fill_between(x, np.maximum(pred_vals - 2, 0), pred_vals + 2,
                        color='lightblue', alpha=0.3, label='±2% band')
        
        ax.set_title('Cumulative Charge-off Rate: Predicted vs Actual',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Calendar Month')
        ax.set_ylabel('Cumulative Charge-off Rate (%)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(trend_df['calendar_month'], rotation=45)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
        
        plt.tight_layout()
        plt.savefig('outputs/oot_chargeoff_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Charge-off trend saved to outputs/oot_chargeoff_trend.png")
        
        # Summary
        mae = np.mean(np.abs(
            trend_df['actual_cumulative_chargeoff_pct'] -
            trend_df['predicted_cumulative_chargeoff_pct']
        ))
        corr = np.corrcoef(
            trend_df['actual_cumulative_chargeoff_pct'],
            trend_df['predicted_cumulative_chargeoff_pct']
        )[0, 1]
        print(f"   MAE: {mae:.2f}pp, Correlation: {corr:.3f}")
        
        return trend_df
    
    def create_multiclass_trend_analysis(self, predictions, y_oot, mask_oot, metadata_oot):
        """Multi-class cumulative trend analysis with subplots for all risk states."""
        print(f"\n📈 CREATING MULTI-CLASS CUMULATIVE TREND ANALYSIS")
        print("=" * 80)
        
        observed_idx = np.where(mask_oot.flatten())[0]
        true_labels = np.argmax(y_oot.reshape(-1, 4)[observed_idx], axis=1)
        pred_probs = predictions.reshape(-1, 4)[observed_idx]
        
        observed_metadata = metadata_oot[metadata_oot['is_observed']].head(
            len(true_labels)
        ).reset_index(drop=True)
        
        account_data = pd.DataFrame({
            'account_id': observed_metadata['cc_account_id'].values,
            'calendar_month': observed_metadata['calendar_month'].values,
            'actual_state': true_labels,
            'pred_prob_current': pred_probs[:, 0],
            'pred_prob_early_delinq': pred_probs[:, 1],
            'pred_prob_delinq': pred_probs[:, 2],
            'pred_prob_chargeoff': pred_probs[:, 3]
        })
        
        unique_months = sorted(m for m in account_data['calendar_month'].unique() if m != 'Unknown')
        total_accounts = account_data['account_id'].nunique()
        
        risk_states = {0: 'Current', 1: 'Early Delinquent', 2: 'Delinquent', 3: 'Charged-off'}
        colors = {0: '#2E8B57', 1: '#FF8C00', 2: '#DC143C', 3: '#8B0000'}
        
        monthly_trends = {}
        
        for state_num, state_name in risk_states.items():
            monthly_data = []
            cum_accounts = set()
            cum_pred_probs = {}
            
            for month in unique_months:
                mdata = account_data[account_data['calendar_month'] == month]
                if len(mdata) == 0:
                    continue
                
                cum_month = account_data[account_data['calendar_month'] <= month]
                
                if state_num == 0:
                    ever_in_risk = cum_month[cum_month['actual_state'].isin([1, 2, 3])]['account_id'].unique()
                    actual_pct = (total_accounts - len(ever_in_risk)) / total_accounts * 100
                    
                    prob_cols = ['pred_prob_current', 'pred_prob_early_delinq',
                                 'pred_prob_delinq', 'pred_prob_chargeoff']
                    cum_copy = cum_month.copy()
                    cum_copy['predicted_state'] = cum_copy[prob_cols].values.argmax(axis=1)
                    pred_ever_risk = cum_copy[cum_copy['predicted_state'].isin([1, 2, 3])]['account_id'].unique()
                    predicted_pct = (total_accounts - len(pred_ever_risk)) / total_accounts * 100
                else:
                    reached = cum_month[cum_month['actual_state'] == state_num]['account_id'].unique()
                    cum_accounts.update(reached)
                    actual_pct = len(cum_accounts) / total_accounts * 100
                    
                    prob_col = ['pred_prob_current', 'pred_prob_early_delinq',
                                'pred_prob_delinq', 'pred_prob_chargeoff'][state_num]
                    for _, row in mdata.iterrows():
                        aid = row['account_id']
                        cum_pred_probs[aid] = max(cum_pred_probs.get(aid, 0), row[prob_col])
                    
                    predicted_pct = np.mean(list(cum_pred_probs.values())) * 100 if cum_pred_probs else 0
                
                monthly_data.append({
                    'calendar_month': month,
                    'actual_cumulative_pct': actual_pct,
                    'predicted_cumulative_pct': predicted_pct
                })
            
            monthly_trends[state_num] = pd.DataFrame(monthly_data)
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Risk State Distribution: Predicted vs Actual',
                      fontsize=16, fontweight='bold', y=0.95)
        
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        
        for state_num, (r, c) in zip(risk_states.keys(), positions):
            ax = axes[r, c]
            df = monthly_trends[state_num]
            color = colors[state_num]
            x = np.arange(len(df))
            
            ax.plot(x, df['actual_cumulative_pct'], 'k--', linewidth=2, label='Actual')
            ax.plot(x, df['predicted_cumulative_pct'], '-', linewidth=2,
                    color=color, label='Predicted')
            ax.scatter(x, df['actual_cumulative_pct'], color='black', s=15, zorder=5)
            
            ax.set_title(f'{risk_states[state_num]}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Calendar Month', fontsize=10)
            ax.set_ylabel('%', fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            
            step = max(1, len(df) // 6)
            ax.set_xticks(x[::step])
            ax.set_xticklabels(df['calendar_month'].iloc[::step], rotation=45, fontsize=8)
            ax.set_ylim(bottom=0)
            
            mae = np.mean(np.abs(df['actual_cumulative_pct'] - df['predicted_cumulative_pct']))
            ax.text(0.02, 0.98, f'MAE: {mae:.1f}%', transform=ax.transAxes,
                    fontsize=8, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('outputs/oot_multiclass_trends.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Multi-class trends saved to outputs/oot_multiclass_trends.png")
        
        return monthly_trends
    
    def generate_detailed_output(self, predictions, y_oot, mask_oot, metadata_oot):
        """Generate detailed prediction output CSV."""
        print(f"\n📝 GENERATING DETAILED OUTPUT")
        print("=" * 40)
        
        output_rows = []
        
        for i in range(len(predictions)):
            for t in range(predictions.shape[1]):
                if mask_oot[i, t] == 1:
                    meta_row = metadata_oot[
                        (metadata_oot['sequence_idx'] == i) &
                        (metadata_oot['timestep'] == t)
                    ]
                    
                    if len(meta_row) > 0:
                        meta_row = meta_row.iloc[0]
                        pred_probs = predictions[i, t, :]
                        actual_idx = int(y_oot[i, t, :].argmax())
                        pred_idx = int(pred_probs.argmax())
                        
                        output_rows.append({
                            'cc_account_id': meta_row['cc_account_id'],
                            'month_on_book': meta_row['Month on Book'],
                            'calendar_month': meta_row.get('calendar_month', 'Unknown'),
                            'actual_state': self.stage_names[actual_idx],
                            'predicted_state': self.stage_names[pred_idx],
                            'actual_state_num': actual_idx,
                            'predicted_state_num': pred_idx,
                            'prob_current': float(pred_probs[0]),
                            'prob_early_delinquent': float(pred_probs[1]),
                            'prob_delinquent': float(pred_probs[2]),
                            'prob_charged_off': float(pred_probs[3]),
                            'is_correct': actual_idx == pred_idx,
                            'is_chargeoff_actual': actual_idx == 3,
                            'is_chargeoff_predicted': pred_idx == 3
                        })
        
        output_df = pd.DataFrame(output_rows)
        output_path = 'outputs/oot_detailed_predictions.csv'
        output_df.to_csv(output_path, index=False)
        
        print(f"✅ Saved {len(output_df):,} predictions to {output_path}")
        print(f"   Unique accounts: {output_df['cc_account_id'].nunique():,}")
        
        return output_df
    
    def generate_summary_report(self):
        """Generate executive summary report."""
        print(f"\n📋 EXECUTIVE SUMMARY REPORT")
        print("=" * 50)
        
        overall = self.results.get('overall', {})
        monthly = self.results.get('monthly', {})
        
        print(f"OUT-OF-TIME MODEL PERFORMANCE SUMMARY")
        print(f"{'=' * 45}")
        print(f"Overall Accuracy: {overall.get('accuracy', 'N/A'):.1%}" 
              if isinstance(overall.get('accuracy'), float) else "Overall Accuracy: N/A")
        print(f"Macro F1: {overall.get('macro_f1', 'N/A'):.4f}"
              if isinstance(overall.get('macro_f1'), float) else "Macro F1: N/A")
        print(f"Weighted F1: {overall.get('weighted_f1', 'N/A'):.4f}"
              if isinstance(overall.get('weighted_f1'), float) else "Weighted F1: N/A")
        
        auc = overall.get('chargeoff_auc')
        print(f"Charge-off AUC: {auc:.3f}" if auc else "Charge-off AUC: N/A")
        print(f"Total Observations: {overall.get('n_observations', 'N/A'):,}"
              if isinstance(overall.get('n_observations'), int) else "Total Observations: N/A")
        
        if monthly:
            accs = [m['accuracy'] for m in monthly.values()]
            aucs = [m['chargeoff_auc'] for m in monthly.values() if m['chargeoff_auc'] is not None]
            
            print(f"\nMonthly Performance:")
            print(f"  Accuracy range: {min(accs):.1%} — {max(accs):.1%}")
            if aucs:
                print(f"  AUC range: {min(aucs):.3f} — {max(aucs):.3f}")
            
            best = max(monthly.keys(), key=lambda k: monthly[k]['accuracy'])
            worst = min(monthly.keys(), key=lambda k: monthly[k]['accuracy'])
            print(f"  Best month: {best} ({monthly[best]['accuracy']:.1%})")
            print(f"  Worst month: {worst} ({monthly[worst]['accuracy']:.1%})")
        
        # Per-class breakdown
        per_class = overall.get('per_class', {})
        if per_class:
            print(f"\nPer-Class Performance:")
            for name, metrics in per_class.items():
                auc_str = f"{metrics['auc']:.3f}" if metrics['auc'] else "N/A"
                print(f"  {name}: F1={metrics['f1']:.3f}, AUC={auc_str}, N={metrics['support']:,}")
        
        print(f"\nFiles Generated:")
        for f in ['oot_confusion_matrix.png', 'oot_monthly_performance.png',
                   'oot_chargeoff_trend.png', 'oot_multiclass_trends.png',
                   'oot_calibration.png', 'oot_detailed_predictions.csv']:
            path = f'outputs/{f}'
            status = "✅" if os.path.exists(path) else "—"
            print(f"  {status} {path}")


def run_out_of_time_validation(oot_data_path, model_path="outputs/model.pth",
                                scaler_path="outputs/scaler.pkl"):
    """
    Main entry point for out-of-time validation.
    """
    print("🚀 OUT-OF-TIME MODEL VALIDATION")
    print("=" * 70)
    
    validator = OutOfTimeValidator(model_path, scaler_path)
    
    try:
        validator.load_model_and_scaler()
        
        X_oot, y_oot, mask_oot, metadata_oot, feature_cols = \
            validator.prepare_out_of_time_data(oot_data_path)
        
        predictions = validator.predict_out_of_time(X_oot, mask_oot)
        
        metadata_oot = validator.create_calendar_mapping(metadata_oot)
        
        pred_probs, true_labels, pred_labels = validator.evaluate_performance(
            predictions, y_oot, mask_oot, metadata_oot
        )
        
        validator.evaluate_by_calendar_month(
            pred_probs, true_labels, pred_labels, metadata_oot
        )
        
        validator.create_chargeoff_trend_visual(pred_probs, true_labels, metadata_oot)
        
        validator.create_multiclass_trend_analysis(
            predictions, y_oot, mask_oot, metadata_oot
        )
        
        validator.generate_summary_report()
        
        print(f"\n✅ OUT-OF-TIME VALIDATION COMPLETE!")
        return validator.results, None
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise


if __name__ == "__main__":
    oot_data_path = "data/2023_Dec_database.csv"
    
    if os.path.exists(oot_data_path):
        print(f"🎯 Running OOT validation on: {oot_data_path}")
        results, _ = run_out_of_time_validation(oot_data_path)
    else:
        print(f"Dataset not found: {oot_data_path}")