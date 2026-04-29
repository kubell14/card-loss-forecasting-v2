# src/feature_engineer_spark.py
# src/feature_engineer_spark.py
# PySpark version of feature_engineer.py for Databricks

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, ArrayType, MapType, StructType, StructField
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class RobustMinMaxScalerSpark:
    """
    PySpark implementation of RobustMinMaxScaler
    Hybrid scaler: MinMaxScaler with percentile-based outlier clipping.
    """
    
    def __init__(self, feature_range=(5, 10), outlier_percentiles=(1, 99)):
        self.feature_range = feature_range
        self.outlier_percentiles = outlier_percentiles
        self.training_bounds_ = None
        self.feature_columns = None
        
    def fit(self, df, feature_columns):
        """Fit the scaler with outlier-aware bounds — batched for performance"""
        print(f"🔧 Fitting RobustMinMaxScaler with {self.outlier_percentiles} percentile bounds")
        
        self.feature_columns = feature_columns
        n_features = len(feature_columns)
        
        # ONE Spark job: compute quantiles for ALL features at once
        quantile_probs = [self.outlier_percentiles[0]/100, self.outlier_percentiles[1]/100]
        all_quantiles = df.approxQuantile(feature_columns, quantile_probs, 0.01)
        
        bounds_lower = {}
        bounds_upper = {}
        for i, col in enumerate(feature_columns):
            bounds_lower[col] = all_quantiles[i][0]
            bounds_upper[col] = all_quantiles[i][1]
        
        self.training_bounds_ = (bounds_lower, bounds_upper)
        
        print(f"   Preserving middle {self.outlier_percentiles[1]-self.outlier_percentiles[0]}% as predictive features")
        
        # ONE Spark job: compute min/max on clipped data for ALL features
        agg_exprs = []
        for col in feature_columns:
            clipped_expr = (
                F.when(F.col(col) < bounds_lower[col], bounds_lower[col])
                .when(F.col(col) > bounds_upper[col], bounds_upper[col])
                .otherwise(F.col(col))
            )
            agg_exprs.append(F.min(clipped_expr).alias(f"{col}__min"))
            agg_exprs.append(F.max(clipped_expr).alias(f"{col}__max"))
        
        stats = df.agg(*agg_exprs).collect()[0]
        
        self.feature_min_ = {}
        self.feature_max_ = {}
        for col in feature_columns:
            self.feature_min_[col] = stats[f"{col}__min"]
            self.feature_max_[col] = stats[f"{col}__max"]
        
        print(f"   Training bounds per feature: [{min(bounds_lower.values()):.1f}, {max(bounds_upper.values()):.1f}]")
        print(f"   ✅ RobustMinMaxScaler fitted successfully ({n_features} features, 2 Spark jobs)")
        
        return self
    
    def transform(self, df):
        """Transform using training bounds + MinMaxScaler"""
        if self.training_bounds_ is None:
            raise ValueError("Scaler must be fitted before transform")
        
        bounds_lower, bounds_upper = self.training_bounds_
        min_range, max_range = self.feature_range
        
        # Collect temporary column names for batch deletion
        temp_columns = []
        
        # Apply clipping and scaling for each feature
        for col in self.feature_columns:
            # Clip to training bounds
            clipped_col = f"{col}_clipped"
            temp_columns.append(clipped_col)
            
            df = df.withColumn(
                clipped_col,
                F.when(F.col(col) < bounds_lower[col], bounds_lower[col])
                .when(F.col(col) > bounds_upper[col], bounds_upper[col])
                .otherwise(F.col(col))
            )
            
            # Apply MinMax scaling: (x - min) / (max - min) * (max_range - min_range) + min_range
            feature_min = self.feature_min_[col]
            feature_max = self.feature_max_[col]
            
            if feature_max > feature_min:
                df = df.withColumn(
                    col,
                    ((F.col(clipped_col) - feature_min) / (feature_max - feature_min)) * (max_range - min_range) + min_range
                )
            else:
                # If min == max, set to middle of range
                df = df.withColumn(col, F.lit((min_range + max_range) / 2))
        
        # ✅ FIX: Drop all temporary columns in ONE operation to avoid StackOverflowError
        # This prevents deeply nested logical plans from 328 individual drop() calls
        df = df.drop(*temp_columns)
        
        return df
    
    def fit_transform(self, df, feature_columns):
        return self.fit(df, feature_columns).transform(df)


def create_behavioral_features_spark(df):
    """Create meaningful behavioral patterns using PySpark - PAST DATA ONLY"""
    
    print("🔧 Creating behavioral features with PySpark...")
    
    # Define window for account-level operations (ordered by Month on Book)
    window_account = Window.partitionBy("cc_account_id").orderBy("Month on Book")
    window_account_unbounded = Window.partitionBy("cc_account_id").orderBy("Month on Book").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    
    # Payment behavior - using expanding windows (past only)
    if "total_payments" in df.columns and "total_principal_balance" in df.columns:
        df = df.withColumn(
            "payment_to_balance_ratio",
            F.col("total_payments") / (F.col("total_principal_balance") + 1)
        )
        
        # Payment volatility: expanding std
        df = df.withColumn(
            "payment_volatility",
            F.stddev("total_payments").over(window_account_unbounded)
        ).fillna(0, subset=["payment_volatility"])
        
        # Payment trend: compare to 3 months ago (shift = lag)
        df = df.withColumn("total_payments_lag3", F.lag("total_payments", 3).over(window_account))
        df = df.withColumn(
            "payment_trend",
            (F.col("total_payments") - F.col("total_payments_lag3")) / (F.col("total_payments_lag3") + 1)
        ).fillna(0, subset=["payment_trend"])
        df = df.drop("total_payments_lag3")
    
    # Balance behavior - past only
    if "total_principal_balance" in df.columns:
        # Balance volatility: expanding std
        df = df.withColumn(
            "balance_volatility",
            F.stddev("total_principal_balance").over(window_account_unbounded)
        ).fillna(0, subset=["balance_volatility"])
        
        # Balance trend: compare to 3 months ago
        df = df.withColumn("balance_lag3", F.lag("total_principal_balance", 3).over(window_account))
        df = df.withColumn(
            "balance_trend",
            (F.col("total_principal_balance") - F.col("balance_lag3")) / (F.col("balance_lag3") + 1)
        ).fillna(0, subset=["balance_trend"])
        df = df.drop("balance_lag3")
        
        # Balance growth over 6 months
        df = df.withColumn("balance_lag6", F.lag("total_principal_balance", 6).over(window_account))
        df = df.withColumn(
            "balance_growth_6m",
            (F.col("total_principal_balance") - F.col("balance_lag6")) / (F.col("balance_lag6") + 1)
        ).fillna(0, subset=["balance_growth_6m"])
        df = df.drop("balance_lag6")
    
    # Utilization patterns - past only
    if "utilization" in df.columns:
        # Utilization volatility: expanding std
        df = df.withColumn(
            "util_volatility",
            F.stddev("utilization").over(window_account_unbounded)
        ).fillna(0, subset=["util_volatility"])
        
        # Max utilization so far
        df = df.withColumn(
            "util_max_so_far",
            F.max("utilization").over(window_account_unbounded)
        )
        
        # Utilization increasing indicator
        df = df.withColumn("util_lag1", F.lag("utilization", 1).over(window_account))
        df = df.withColumn(
            "util_increasing",
            F.when(F.col("utilization") > F.col("util_lag1"), 1).otherwise(0)
        ).fillna(0, subset=["util_increasing"])
        df = df.drop("util_lag1")
    
    print("✅ Behavioral features created")
    return df


def create_risk_indicators_spark(df):
    """Create early warning indicators using PySpark - PAST DATA ONLY"""
    
    print("🔧 Creating risk indicators with PySpark...")
    
    window_account_unbounded = Window.partitionBy("cc_account_id").orderBy("Month on Book").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    
    # Utilization risk
    if "utilization" in df.columns:
        df = df.withColumn(
            "high_utilization",
            F.when(F.col("utilization") > 0.8, 1).otherwise(0)
        )
        
        # Utilization spike: compare to expanding mean + 2*std
        df = df.withColumn("util_expanding_mean", F.mean("utilization").over(window_account_unbounded))
        df = df.withColumn("util_expanding_std", F.stddev("utilization").over(window_account_unbounded))
        
        df = df.withColumn(
            "util_spike",
            F.when(
                F.col("utilization") > (F.col("util_expanding_mean") + 2 * F.col("util_expanding_std")),
                1
            ).otherwise(0)
        ).fillna(0, subset=["util_spike"])
        
        df = df.drop("util_expanding_mean", "util_expanding_std")
    
    # Payment stress indicators
    if "total_payments" in df.columns and "minimum_payment_due" in df.columns:
        df = df.withColumn(
            "payment_stress",
            F.when(F.col("total_payments") < F.col("minimum_payment_due"), 1).otherwise(0)
        )
        df = df.withColumn(
            "payment_ratio",
            F.col("total_payments") / (F.col("minimum_payment_due") + 1)
        )
    
    # Credit line usage
    if "credit_line_amount" in df.columns and "total_principal_balance" in df.columns:
        # Calculate utilization ratio safely
        df = df.withColumn(
            "utilization_ratio_temp",
            F.col("total_principal_balance") / (F.col("credit_line_amount") + 1)
        )
        
        # Clip to [0, 1] range
        df = df.withColumn(
            "utilization_ratio_temp",
            F.when(F.col("utilization_ratio_temp") > 1, 1)
            .when(F.col("utilization_ratio_temp") < 0, 0)
            .otherwise(F.col("utilization_ratio_temp"))
        ).fillna(0, subset=["utilization_ratio_temp"])
        
        # Create categories using when-otherwise chain
        df = df.withColumn(
            "credit_utilization_category",
            F.when(F.col("utilization_ratio_temp") <= 0.3, 0)
            .when(F.col("utilization_ratio_temp") <= 0.6, 1)
            .when(F.col("utilization_ratio_temp") <= 0.9, 2)
            .otherwise(3)
        )
        
        df = df.drop("utilization_ratio_temp")
    
    print("✅ Risk indicators created")
    return df


def create_lifecycle_features_spark(df):
    """Create account maturity and lifecycle features using PySpark"""
    
    print("🔧 Creating lifecycle features with PySpark...")
    
    # Account age categories
    df = df.withColumn(
        "account_age_category",
        F.when(F.col("Month on Book") <= 6, 0)
        .when(F.col("Month on Book") <= 12, 1)
        .when(F.col("Month on Book") <= 24, 2)
        .when(F.col("Month on Book") <= 60, 3)
        .otherwise(4)
    )
    
    # Seasonality (if month_date exists)
    if "month_date" in df.columns:
        df = df.withColumn("month", F.month(F.col("month_date")))
        df = df.withColumn("quarter", F.quarter(F.col("month_date")))
        df = df.withColumn(
            "is_holiday_season",
            F.when(F.col("month").isin([11, 12, 1]), 1).otherwise(0)
        )
    
    print("✅ Lifecycle features created")
    return df


def compute_markov_features_spark(df, account_col="cc_account_id", stage_col="risk_stage_num", time_col="Month on Book"):
    """
    Compute empirical transition matrix from training data using PySpark
    
    Returns: numpy array of transition matrix
    """
    
    print("🔧 Computing Markov transition matrix with PySpark...")
    
    window = Window.partitionBy(account_col).orderBy(time_col)
    
    # Get next state for each row
    df_transitions = df.withColumn("next_state", F.lead(stage_col, 1).over(window))
    
    # Filter out rows where next_state is null (last observation per account)
    df_transitions = df_transitions.filter(F.col("next_state").isNotNull())
    
    # Count transitions
    transition_counts = df_transitions.groupBy(stage_col, "next_state").count()
    
    # Collect to pandas for easier manipulation
    transitions_pd = transition_counts.toPandas()
    
    # Build transition matrix
    n_states = df.select(stage_col).distinct().count()
    transition_matrix = np.zeros((n_states, n_states))
    
    # Populate matrix
    transition_dict = defaultdict(lambda: defaultdict(int))
    for row in transitions_pd.itertuples():
        from_state = int(row[1])  # stage_col
        to_state = int(row[2])    # next_state
        count = row[3]             # count
        transition_dict[from_state][to_state] = count
    
    # Convert to probabilities
    for from_state in range(n_states):
        total = sum(transition_dict[from_state].values())
        if total > 0:
            for to_state in range(n_states):
                transition_matrix[from_state, to_state] = transition_dict[from_state][to_state] / total
        else:
            # If no transitions observed, assume staying in same state
            transition_matrix[from_state, from_state] = 1.0
    
    print("✅ Markov transition matrix computed")
    return transition_matrix


def add_markov_features_spark(df, transition_matrix, stage_col="risk_stage_num", account_col="cc_account_id", time_col="Month on Book"):
    """Add Markov features using ONLY past information (no data leakage) with PySpark"""
    
    print("🔧 Adding Markov features with PySpark...")
    
    window_account = Window.partitionBy(account_col).orderBy(time_col)
    window_account_unbounded = Window.partitionBy(account_col).orderBy(time_col).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    
    # 1. Previous state information (safe - looking backward)
    df = df.withColumn("prev_state", F.lag(stage_col, 1).over(window_account))
    df = df.withColumn("prev_prev_state", F.lag(stage_col, 2).over(window_account))
    
    # 2. Pre-compute lookup maps from transition matrix (native Spark, no UDFs)
    n_states = len(transition_matrix)
    
    # Stickiness map: probability of staying in same state
    stickiness_map = F.create_map([
        x for i in range(n_states) 
        for x in (F.lit(i), F.lit(float(transition_matrix[i][i])))
    ])
    df = df.withColumn("prev_state_stickiness",
        F.when(F.col("prev_state").isNull(), 0.5)
         .otherwise(F.coalesce(stickiness_map[F.col("prev_state").cast("int")], F.lit(0.5)))
    )
    
    # Entropy map: pre-compute entropy for each possible prev_state
    entropy_values = {}
    for i in range(n_states):
        probs = np.array(transition_matrix[i]) + 1e-8
        entropy_values[i] = float(-np.sum(probs * np.log(probs)))
    
    entropy_map = F.create_map([
        x for i in range(n_states)
        for x in (F.lit(i), F.lit(entropy_values[i]))
    ])
    df = df.withColumn("prev_state_entropy",
        F.when(F.col("prev_state").isNull(), 0.5)
         .otherwise(F.coalesce(entropy_map[F.col("prev_state").cast("int")], F.lit(0.5)))
    )
    
    # Reachable states map: count of states with >1% probability
    reachable_values = {}
    for i in range(n_states):
        reachable_values[i] = int(sum(1 for p in transition_matrix[i] if p > 0.01))
    
    reachable_map = F.create_map([
        x for i in range(n_states)
        for x in (F.lit(i), F.lit(reachable_values[i]))
    ])
    df = df.withColumn("prev_state_reachable",
        F.when(F.col("prev_state").isNull(), 0)
         .otherwise(F.coalesce(reachable_map[F.col("prev_state").cast("int")], F.lit(0)))
    )
    
    # 3. Consecutive months in current state
    # Use cumulative sum to detect state changes
    df = df.withColumn("state_change", 
                      F.when(F.col(stage_col) != F.lag(stage_col, 1).over(window_account), 1).otherwise(0))
    df = df.withColumn("state_change_cumsum", F.sum("state_change").over(window_account_unbounded))
    df = df.withColumn("consecutive_months_in_state", 
                      F.row_number().over(Window.partitionBy(account_col, "state_change_cumsum").orderBy(time_col)))
    df = df.drop("state_change", "state_change_cumsum")
    
    # 4. Total state changes so far
    df = df.withColumn(
        "total_state_changes_so_far",
        F.sum(F.when(F.col(stage_col) != F.lag(stage_col, 1).over(window_account), 1).otherwise(0)).over(window_account_unbounded)
    ).fillna(0, subset=["total_state_changes_so_far"])
    
    # 5. Historical transition direction
    df = df.withColumn(
        "historical_transition_direction",
        F.when(F.col("prev_state").isNull(), 0)
        .when(F.col(stage_col) > F.col("prev_state"), 1)
        .when(F.col(stage_col) < F.col("prev_state"), -1)
        .otherwise(0)
    )
    
    # 6. Account volatility (expanding window)
    df = df.withColumn(
        "account_volatility_expanding",
        F.stddev(stage_col).over(window_account_unbounded)
    ).fillna(0, subset=["account_volatility_expanding"])
    
    # 7. Deterioration count (cumulative)
    df = df.withColumn(
        "total_deteriorations",
        F.sum(
            F.when(F.col(stage_col) > F.lag(stage_col, 1).over(window_account), 1).otherwise(0)
        ).over(window_account_unbounded)
    ).fillna(0, subset=["total_deteriorations"])
    
    # 8. Transition likelihood
    # 8. Transition likelihood — native Spark expression using nested map
    #    Build a map of maps: prev_state -> (curr_state -> probability)
    transition_matrix_broadcast = transition_matrix.tolist()
    n_states_tm = len(transition_matrix_broadcast)
    
    # Flatten to (prev_state, curr_state) -> probability lookup
    tl_map_items = []
    for ps in range(n_states_tm):
        for cs in range(n_states_tm):
            # Encode (prev, curr) as a single int key: prev * n_states + curr
            key = ps * n_states_tm + cs
            tl_map_items.extend([F.lit(key), F.lit(float(transition_matrix_broadcast[ps][cs]))])
    
    tl_map = F.create_map(tl_map_items)
    tl_key = F.col("prev_state").cast("int") * F.lit(n_states_tm) + F.col(stage_col).cast("int")
    
    df = df.withColumn("transition_likelihood",
        F.when(F.col("prev_state").isNull(), 0.5)
         .otherwise(F.coalesce(tl_map[tl_key], F.lit(0.5)))
    )
    
    # 9. Recent patterns (last 3 periods)
    df = df.withColumn("state_lag2", F.lag(stage_col, 2).over(window_account))
    
    # Recent deterioration: any increase in last 3 periods
    df = df.withColumn(
        "recent_deterioration",
        F.when(
            (F.col(stage_col) > F.col("prev_state")) | 
            (F.col("prev_state") > F.col("state_lag2")),
            1
        ).otherwise(0)
    ).fillna(0, subset=["recent_deterioration"])
    
    # Recent improvement: any decrease in last 3 periods
    df = df.withColumn(
        "recent_improvement",
        F.when(
            (F.col(stage_col) < F.col("prev_state")) | 
            (F.col("prev_state") < F.col("state_lag2")),
            1
        ).otherwise(0)
    ).fillna(0, subset=["recent_improvement"])
    
    # Recent volatility — native Spark: std = sqrt(mean(x^2) - mean(x)^2)
    # Using current, prev, prev_prev states
    c = F.col(stage_col).cast("double")
    p = F.col("prev_state").cast("double")
    pp = F.col("prev_prev_state").cast("double")
    
    # Count non-null values
    cnt = (F.when(c.isNotNull(), 1).otherwise(0) + 
           F.when(p.isNotNull(), 1).otherwise(0) + 
           F.when(pp.isNotNull(), 1).otherwise(0))
    
    # Sum and sum of squares (coalesce nulls to 0 in sums, but track count)
    s = F.coalesce(c, F.lit(0.0)) + F.coalesce(p, F.lit(0.0)) + F.coalesce(pp, F.lit(0.0))
    s2 = (F.coalesce(c * c, F.lit(0.0)) + 
          F.coalesce(p * p, F.lit(0.0)) + 
          F.coalesce(pp * pp, F.lit(0.0)))
    
    # Population std: sqrt(E[X^2] - E[X]^2)
    variance_expr = s2 / cnt - (s / cnt) * (s / cnt)
    
    df = df.withColumn(
        "recent_volatility",
        F.when(cnt < 2, 0.0).otherwise(F.sqrt(F.greatest(variance_expr, F.lit(0.0))))
    )
    
    # Clean up temporary columns
    df = df.drop("prev_state", "prev_prev_state", "state_lag2")
    
    print("✅ Markov features added")
    return df


def engineer_features_spark(
    df, 
    label_col="delinquency_bucket", 
    top_k=None, 
    include_markov=True, 
    transition_matrix=None, 
    apply_scaling=True
):
    """
    Enhanced credit risk feature engineering with PySpark
    
    Args:
        df: PySpark DataFrame
        label_col: Label column name
        top_k: Number of top features to select (None = all features)
        include_markov: Whether to include Markov features
        transition_matrix: Pre-computed transition matrix (for validation data)
        apply_scaling: Whether to apply feature scaling
    
    Returns:
        df: Enhanced PySpark DataFrame
        selected_features: List of selected feature column names
        scaler: Fitted scaler object (or None if not applied)
        computed_transition_matrix: Transition matrix (computed or provided)
    """
    
    print("\n🏗️  ENHANCED FEATURE ENGINEERING WITH PYSPARK")
    print("=" * 70)
    
    # NOTE: Removed global orderBy — Window functions handle their own ordering.
    # NOTE: Removed premature cache — cache after all features are built.
    
    # 1. Behavioral patterns (past data only)
    df = create_behavioral_features_spark(df)
    
    # 2. Risk indicators (past data only)
    df = create_risk_indicators_spark(df)
    
    # 3. Lifecycle features
    df = create_lifecycle_features_spark(df)
    
    # 4. Markov features (if requested and risk_stage_num exists)
    computed_transition_matrix = transition_matrix
    
    if include_markov and "risk_stage_num" in df.columns:
        if computed_transition_matrix is None:
            # Compute new transition matrix (for training data)
            computed_transition_matrix = compute_markov_features_spark(df)
            print("✅ New transition matrix computed")
        else:
            print("✅ Using provided transition matrix")
        
        df = add_markov_features_spark(df, computed_transition_matrix)
    
    # 5. Encode labels — use explicit mapping instead of dense_rank (which
    #    triggers a single-partition sort and produces non-deterministic codes)
    if label_col in df.columns:
        bucket_to_code = {
            "1. Current": 0,
            "2. 1-Cycle DQ": 1,
            "3. 2-Cycle DQ": 2,
            "4. 3-Cycle DQ": 3,
            "5. 4-Cycle DQ": 4,
            "6. 5-Cycle DQ": 5,
            "7. 6-Cycle DQ": 6,
            "8. 7+-Cycle DQ": 7,
            "9. Charged-off": 8,
        }
        code_expr = F.create_map([F.lit(x) for pair in bucket_to_code.items() for x in pair])
        df = df.withColumn("delinquency_bucket", code_expr[F.col(label_col)])
    
    # 6. Select numeric features
    numeric_types = ["int", "bigint", "double", "float", "decimal"]
    exclude_cols = ["cc_account_id", "delinquency_bucket", "risk_stage_num", 
                   "max_delinquency_days_to_date", "Month on Book", "calendar_month"]
    
    # Get all numeric columns
    numeric_features = [
        field.name for field in df.schema.fields 
        if any(t in str(field.dataType).lower() for t in numeric_types)
        and field.name not in exclude_cols
    ]
    
    print(f"📊 Total features before selection: {len(numeric_features)}")
    
    # 7. Feature selection (optional)
    selected_features = numeric_features
    
    if top_k is not None and top_k < len(numeric_features):
        print(f"⚠️  Feature selection with mutual information not implemented in PySpark version")
        print(f"   Using all {len(numeric_features)} numeric features")
    
    # 8. Fill NaNs — ONE Spark job for medians, ONE fillna call for all columns
    print("🔧 Filling missing values with median...")
    
    # Batch: compute all medians in a single Spark job
    all_medians = df.approxQuantile(selected_features, [0.5], 0.01)
    median_values = {col: all_medians[i][0] for i, col in enumerate(selected_features)}
    
    # Single fillna call with dict (avoids 300 plan nodes)
    df = df.fillna(median_values)
    
    # Cache AFTER all features are built (not before)
    df.cache()
    
    # 9. Apply scaling to NON-OVERLAPPING range [5, 10]
    scaler = None
    if apply_scaling and transition_matrix is None:
        print("🔧 Applying Hybrid RobustMinMaxScaler with feature range [5, 10]")
        
        scaler = RobustMinMaxScalerSpark(feature_range=(5, 10), outlier_percentiles=(1, 99))
        df = scaler.fit_transform(df, selected_features)
        
        # Verify scaling range — batch check
        print("🔍 Verifying feature scaling range...")
        sample_cols = selected_features[:5]
        verify_exprs = []
        for col in sample_cols:
            verify_exprs.append(F.min(col).alias(f"{col}__min"))
            verify_exprs.append(F.max(col).alias(f"{col}__max"))
        verify_stats = df.agg(*verify_exprs).collect()[0]
        
        all_mins = [verify_stats[f"{c}__min"] for c in sample_cols]
        all_maxs = [verify_stats[f"{c}__max"] for c in sample_cols]
        print(f"   Sample feature range: [{min(all_mins):.2f}, {max(all_maxs):.2f}]")
        print(f"   ✅ Features scaled using Hybrid RobustMinMaxScaler")
    else:
        print("✅ Features prepared for validation data (robust scaler will be applied separately)")
    
    print(f"\n✅ Feature engineering complete. Final features: {len(selected_features)}")
    
    return df, selected_features, scaler, computed_transition_matrix