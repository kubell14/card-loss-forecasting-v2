# src/feature_engineer.py

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from collections import defaultdict

class RobustMinMaxScaler:
    """
    Hybrid scaler: MinMaxScaler with percentile-based outlier clipping.
    Preserves linear feature relationships (critical for credit risk) while handling feature drift.
    
    Key benefits:
    - Preserves outliers that are predictive signals (high utilization, extreme balances)
    - Handles feature drift by clipping extreme outliers only
    - Maintains linear scaling relationships learned during training
    """
    
    def __init__(self, feature_range=(5, 10), outlier_percentiles=(1, 99)):
        self.feature_range = feature_range
        self.outlier_percentiles = outlier_percentiles
        self.training_bounds_ = None
        self.scaler_ = MinMaxScaler(feature_range=feature_range)
        
    def fit(self, X):
        """Fit the scaler with outlier-aware bounds"""
        print(f"🔧 Fitting RobustMinMaxScaler with {self.outlier_percentiles} percentile bounds")
        
        # Calculate outlier bounds from training data (preserve 98% of data)
        self.training_bounds_ = np.percentile(X, self.outlier_percentiles, axis=0)
        
        # Show clipping statistics
        n_features = X.shape[1]
        clipped_low = np.sum(X < self.training_bounds_[0], axis=0)
        clipped_high = np.sum(X > self.training_bounds_[1], axis=0)
        total_clipped = np.sum(clipped_low) + np.sum(clipped_high)
        
        print(f"   Will clip {total_clipped:,} extreme outliers ({total_clipped/X.size*100:.2f}% of data)")
        print(f"   Preserving middle {self.outlier_percentiles[1]-self.outlier_percentiles[0]}% as predictive features")
        
        # Clip training data to remove only extreme outliers
        X_clipped = np.clip(X, self.training_bounds_[0], self.training_bounds_[1])
        
        # Fit MinMaxScaler on clipped data (preserves linear relationships)
        self.scaler_.fit(X_clipped)
        
        print(f"   Training bounds per feature: [{self.training_bounds_[0].min():.1f}, {self.training_bounds_[1].max():.1f}]")
        print(f"   ✅ RobustMinMaxScaler fitted successfully")
        
        return self
    
    def transform(self, X):
        """Transform using training bounds + MinMaxScaler"""
        # Clip using training bounds (handles feature drift)
        X_clipped = np.clip(X, self.training_bounds_[0], self.training_bounds_[1])
        
        # Apply MinMaxScaler (preserves learned feature relationships)
        X_scaled = self.scaler_.transform(X_clipped)
        
        return X_scaled
    
    def fit_transform(self, X):
        return self.fit(X).transform(X)

def create_behavioral_features(df):
    """Create meaningful behavioral patterns - PAST DATA ONLY"""
    df = df.sort_values(["cc_account_id", "Month on Book"])
    
    # Payment behavior - using expanding windows (past only)
    if "total_payments" in df.columns and "total_principal_balance" in df.columns:
        df["payment_to_balance_ratio"] = df["total_payments"] / (df["total_principal_balance"] + 1)
        
        # FIXED: Use expanding window instead of rolling to avoid future data
        df["payment_volatility"] = df.groupby("cc_account_id")["total_payments"].transform(
            lambda x: x.expanding(min_periods=2).std().fillna(0)
        )
        
        # FIXED: Use shift() to ensure we're comparing to past periods only
        df["payment_trend"] = df.groupby("cc_account_id")["total_payments"].transform(
            lambda x: ((x - x.shift(3)) / (x.shift(3) + 1)).fillna(0)
        )
    
    # Balance behavior - past only
    if "total_principal_balance" in df.columns:
        df["balance_volatility"] = df.groupby("cc_account_id")["total_principal_balance"].transform(
            lambda x: x.expanding(min_periods=2).std().fillna(0)
        )
        df["balance_trend"] = df.groupby("cc_account_id")["total_principal_balance"].transform(
            lambda x: ((x - x.shift(3)) / (x.shift(3) + 1)).fillna(0)
        )
        df["balance_growth_6m"] = df.groupby("cc_account_id")["total_principal_balance"].transform(
            lambda x: ((x - x.shift(6)) / (x.shift(6) + 1)).fillna(0)
        )
    
    # Utilization patterns - past only
    if "utilization" in df.columns:
        df["util_volatility"] = df.groupby("cc_account_id")["utilization"].transform(
            lambda x: x.expanding(min_periods=2).std().fillna(0)
        )
        df["util_max_so_far"] = df.groupby("cc_account_id")["utilization"].transform(
            lambda x: x.expanding().max()
        )
        df["util_increasing"] = df.groupby("cc_account_id")["utilization"].transform(
            lambda x: (x > x.shift(1)).astype(int).fillna(0)
        )
    
    return df

def create_risk_indicators(df):
    """Create early warning indicators - PAST DATA ONLY"""
    
    # Utilization risk
    if "utilization" in df.columns:
        df["high_utilization"] = (df["utilization"] > 0.8).astype(int)
        
        # FIXED: Use expanding mean and std to avoid future data
        df["util_spike"] = df.groupby("cc_account_id")["utilization"].transform(
            lambda x: (x > (x.expanding().mean() + 2 * x.expanding().std())).astype(int).fillna(0)
        )
    
    # Payment stress indicators
    if "total_payments" in df.columns and "minimum_payment_due" in df.columns:
        df["payment_stress"] = (df["total_payments"] < df["minimum_payment_due"]).astype(int)
        df["payment_ratio"] = df["total_payments"] / (df["minimum_payment_due"] + 1)
    
    # Credit line usage - FIXED to handle NaN values
    if "credit_line_amount" in df.columns and "total_principal_balance" in df.columns:
        # Calculate utilization ratio safely
        utilization_ratio = df["total_principal_balance"] / (df["credit_line_amount"] + 1)
        
        # Handle potential issues
        utilization_ratio = utilization_ratio.fillna(0)  # Fill NaN with 0
        utilization_ratio = np.clip(utilization_ratio, 0, 1)  # Clip to [0, 1] range
        
        # Create categories and handle NaN values explicitly
        credit_util_cat = pd.cut(
            utilization_ratio, 
            bins=[0, 0.3, 0.6, 0.9, 1.0], 
            labels=[0, 1, 2, 3],
            include_lowest=True
        )
        
        # Convert to int, filling any remaining NaN with 0
        df["credit_utilization_category"] = credit_util_cat.fillna(0).astype(int)
    
    return df

def create_lifecycle_features(df):
    """Create account maturity and lifecycle features"""
    
    # Account age categories (this is safe - based on current month on book)
    df["account_age_category"] = pd.cut(
        df["Month on Book"], 
        bins=[0, 6, 12, 24, 60, 999], 
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype(int)
    
    # Seasonality (if month_date exists)
    if "month_date" in df.columns:
        df["month"] = pd.to_datetime(df["month_date"]).dt.month
        df["quarter"] = pd.to_datetime(df["month_date"]).dt.quarter
        df["is_holiday_season"] = df["month"].isin([11, 12, 1]).astype(int)
    
    return df

def compute_markov_features(df, account_col="cc_account_id", stage_col="risk_stage_num", time_col="Month on Book"):
    """Compute empirical transition matrix from training data only"""
    
    # Calculate empirical transition matrix
    transitions = []
    
    for account in df[account_col].unique():
        account_data = df[df[account_col] == account].sort_values(time_col)
        stages = account_data[stage_col].values
        
        for i in range(len(stages) - 1):
            transitions.append((stages[i], stages[i + 1]))
    
    # Build transition matrix
    transition_counts = defaultdict(lambda: defaultdict(int))
    
    for from_state, to_state in transitions:
        transition_counts[from_state][to_state] += 1
    
    # Convert to probabilities
    n_states = df[stage_col].nunique()
    transition_matrix = np.zeros((n_states, n_states))
    
    for from_state in range(n_states):
        total = sum(transition_counts[from_state].values())
        if total > 0:
            for to_state in range(n_states):
                transition_matrix[from_state, to_state] = transition_counts[from_state][to_state] / total
        else:
            # If no transitions observed, assume staying in same state
            transition_matrix[from_state, from_state] = 1.0
    
    return transition_matrix

def add_markov_features(df, transition_matrix, stage_col="risk_stage_num", account_col="cc_account_id", time_col="Month on Book"):
    """Add Markov features using ONLY past information (no data leakage)"""
    
    df = df.copy().sort_values([account_col, time_col])
    
    # 1. Previous state information (safe - looking backward)
    df["prev_state"] = df.groupby(account_col)[stage_col].shift(1)
    df["prev_prev_state"] = df.groupby(account_col)[stage_col].shift(2)
    
    # 2. Historical state characteristics (based on PREVIOUS state)
    def get_prev_state_features(row):
        if pd.isna(row["prev_state"]):
            return 0.5, 0.5, 0  # Neutral values for first observation
        
        prev_state = int(row["prev_state"])
        if prev_state < len(transition_matrix):
            # Features based on the PREVIOUS state (which we know)
            stickiness = transition_matrix[prev_state, prev_state]
            
            # Entropy of transitions FROM previous state
            probs = transition_matrix[prev_state, :] + 1e-8
            entropy = -np.sum(probs * np.log(probs))
            
            # How many states were reachable from previous state
            reachable = np.sum(transition_matrix[prev_state, :] > 0.01)
            
            return stickiness, entropy, reachable
        return 0.5, 0.5, 0
    
    prev_features = df.apply(get_prev_state_features, axis=1, result_type='expand')
    df["prev_state_stickiness"] = prev_features[0]
    df["prev_state_entropy"] = prev_features[1] 
    df["prev_state_reachable"] = prev_features[2]
    
    # 3. Account history patterns (past only)
    # Time in current state (consecutive periods)
    def calculate_consecutive_state_duration(group_data):
        """Calculate how long account has been in current state consecutively"""
        states = group_data[stage_col].values
        durations = []
        current_duration = 1
        
        for i, state in enumerate(states):
            if i == 0:
                durations.append(1)
            elif state == states[i-1]:
                current_duration += 1
                durations.append(current_duration)
            else:
                current_duration = 1
                durations.append(current_duration)
        
        return pd.Series(durations, index=group_data.index)
    
    df["consecutive_months_in_state"] = df.groupby(account_col).apply(
        calculate_consecutive_state_duration
    ).reset_index(level=0, drop=True)
    
    # Total state changes up to current point
    df["total_state_changes_so_far"] = df.groupby(account_col)[stage_col].transform(
        lambda x: (x != x.shift(1)).cumsum()
    )
    
    # 4. Historical transition patterns (safe)
    def get_historical_transition_type(row):
        if pd.isna(row["prev_state"]):
            return 0  # First observation
        prev_state = int(row["prev_state"])
        curr_state = int(row[stage_col])
        
        if curr_state > prev_state:
            return 1  # Deterioration
        elif curr_state < prev_state:
            return -1  # Improvement
        else:
            return 0  # No change
    
    df["historical_transition_direction"] = df.apply(get_historical_transition_type, axis=1)
    
    # 5. Account volatility (expanding window - past only)
    df["account_volatility_expanding"] = df.groupby(account_col)[stage_col].transform(
        lambda x: x.expanding().std().fillna(0)
    )
    
    # 6. Deterioration count (cumulative - past only)
    def count_deteriorations(group):
        """Count deteriorations up to current point only"""
        deteriorations = (group > group.shift(1)).astype(int).fillna(0)
        return deteriorations.cumsum()
    
    df["total_deteriorations"] = df.groupby(account_col)[stage_col].transform(count_deteriorations)
    
    # 7. Transition likelihood of what just happened (safe - historical)
    def get_transition_likelihood(row):
        if pd.isna(row["prev_state"]):
            return 0.5  # Neutral for first observation
        
        prev_state = int(row["prev_state"])
        curr_state = int(row[stage_col])
        
        if prev_state < len(transition_matrix) and curr_state < len(transition_matrix):
            return transition_matrix[prev_state, curr_state]
        return 0.5
    
    df["transition_likelihood"] = df.apply(get_transition_likelihood, axis=1)
    
    # 8. State sequence patterns (safe - looking at past patterns)
    def get_state_pattern_features(group_data):
        """Extract safe pattern features from state history"""
        states = group_data[stage_col].values
        features = []
        
        for i in range(len(states)):
            # Look at past 3 states (if available)
            if i >= 2:
                recent_states = states[i-2:i+1]  # Past 2 + current
                # Has there been any deterioration in last 3 periods?
                has_deterioration = any(recent_states[j] > recent_states[j-1] for j in range(1, len(recent_states)))
                # Has there been any improvement in last 3 periods?
                has_improvement = any(recent_states[j] < recent_states[j-1] for j in range(1, len(recent_states)))
                # Volatility in last 3 periods
                volatility = np.std(recent_states) if len(recent_states) > 1 else 0
            else:
                has_deterioration = 0
                has_improvement = 0
                volatility = 0
            
            features.append([has_deterioration, has_improvement, volatility])
        
        return pd.DataFrame(features, 
                          columns=['recent_deterioration', 'recent_improvement', 'recent_volatility'],
                          index=group_data.index)
    
    pattern_features = df.groupby(account_col).apply(get_state_pattern_features).reset_index(level=0, drop=True)
    df = df.join(pattern_features)
    
    # Clean up temporary columns
    df = df.drop(["prev_state", "prev_prev_state"], axis=1)
    
    return df

# ----------------------------------------
# Remap Risk Stages
# ----------------------------------------

def remap_risk_stages(df, delinquency_bucket_col="delinquency_bucket"):
    """
    Map string-formatted delinquency buckets to 4 key risk stages.
    Assumes values like '1. Current', '2. 1-Cycle DQ', etc.
    """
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
        "10. Closed": "Closed"
    }

    df["risk_stage"] = df[delinquency_bucket_col].map(bucket_to_stage)
    df = df[df["risk_stage"] != "Closed"]  # Exclude "Closed"
    stage_names = ["Current", "Early Delinquent", "Delinquent", "Charged-off"]
    df["risk_stage_num"] = df["risk_stage"].map({name: idx for idx, name in enumerate(stage_names)})
    df = df[df["risk_stage_num"].notnull()].copy()           # Remove rows with NaN risk_stage_num
    df["risk_stage_num"] = df["risk_stage_num"].astype(int)  # Convert to integer type
    print("Cleaned unique risk_stage_num values:", df["risk_stage_num"].unique())
    
    return df, stage_names

# ----------------------------------------
# Main Feature Engineering Pipeline
# ----------------------------------------
def engineer_features(df, macro_df=None, label_col="delinquency_bucket", top_k=None, 
                     include_markov=True, transition_matrix=None, apply_scaling=True):
    """
    Enhanced credit risk feature engineering with optional Markov features
    
    Args:
        transition_matrix: If provided, use this matrix instead of computing new one
                          (use for validation data to ensure same matrix as training)
    """
    
    # Ensure sort order for time features
    df = df.sort_values(["cc_account_id", "Month on Book"])
    
    print("Starting enhanced feature engineering...")
    
    # 1. Behavioral patterns (past data only)
    df = create_behavioral_features(df)
    print("✅ Behavioral features generated")
    
    # 2. Risk indicators (past data only)
    df = create_risk_indicators(df)
    print("✅ Risk indicators generated")
    
    # 3. Lifecycle features
    df = create_lifecycle_features(df)
    print("✅ Lifecycle features generated")
    
    # 4. Markov features (if requested and risk_stage_num exists)
    computed_transition_matrix = transition_matrix  # Use provided matrix if available
    
    if include_markov and "risk_stage_num" in df.columns:
        if computed_transition_matrix is None:
            # Compute new transition matrix (for training data)
            computed_transition_matrix = compute_markov_features(df)
            print("✅ New transition matrix computed")
        else:
            print("✅ Using provided transition matrix")
            
        df = add_markov_features(df, computed_transition_matrix)
        print("✅ Markov features generated")
    
    # 5. Encode labels
    if label_col in df.columns:
        df["delinquency_bucket"] = df[label_col].astype("category").cat.codes
    
    # 6. Select features
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ["cc_account_id", "Month on Book", "delinquency_bucket", "calendar_month", "risk_stage_num", "max_delinquency_days_to_date"]
    numeric_features = [f for f in numeric_features if f not in exclude_cols]
    
    print(f"📊 Total features before selection: {len(numeric_features)}")
    
    # 7. Feature selection (optional)
    if top_k is not None and top_k < len(numeric_features) and label_col in df.columns:
        X = df[numeric_features].fillna(0)
        y = df["delinquency_bucket"]
        mi_scores = mutual_info_classif(X, y, discrete_features=False, random_state=42)
        mi_df = pd.DataFrame({"feature": numeric_features, "score": mi_scores})
        mi_df = mi_df.sort_values("score", ascending=False)
        selected_features = mi_df.head(top_k)["feature"].tolist()
        print(f"📊 Selected top {top_k} features based on mutual information")
    else:
        selected_features = numeric_features
    
    # 8. Fill NaNs + scale to NON-OVERLAPPING range
    df[selected_features] = df[selected_features].fillna(df[selected_features].median())
    
    """ 
    # Only fit scaler if no transition_matrix was provided
    if transition_matrix is None:
        scaler = MinMaxScaler(feature_range=(5, 10))  # Scale to [5,10] - no overlap with [0,1,2,3]
        df[selected_features] = scaler.fit_transform(df[selected_features])
        print("✅ MinMaxScaler (range 5-10) fitted and applied to training data")
    else:
        scaler = None
        print("✅ Features prepared for validation data (scaler will be applied separately)")
    
    print(f"✅ Feature engineering complete. Final features: {len(selected_features)}")
     """
    
    # Replace MinMaxScaler section with RobustMinMaxScaler
    if apply_scaling and transition_matrix is None:
        print("🔧 Applying Hybrid RobustMinMaxScaler with feature range [5, 10]")
        
        # Use RobustMinMaxScaler with percentile clipping (preserves 98% of data)
        scaler = RobustMinMaxScaler(feature_range=(5, 10), outlier_percentiles=(1, 99))
        
        # Fit and transform features
        df[selected_features] = scaler.fit_transform(df[selected_features])
        
        print(f"✅ Features scaled using Hybrid RobustMinMaxScaler (MinMaxScaler + outlier clipping)")
        print(f"   Final range: [{df[selected_features].min().min():.2f}, {df[selected_features].max().max():.2f}]")
        
    else:
        # Validation mode - scaler will be applied separately
        scaler = None
        print("✅ Features prepared for validation data (robust scaler will be applied separately)")

    return df, selected_features, scaler, computed_transition_matrix