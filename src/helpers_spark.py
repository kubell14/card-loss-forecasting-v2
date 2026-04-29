# src/helpers_spark.py
# PySpark version of helpers.py for Databricks

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import *
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence


def load_and_prepare_data_spark(spark, file_path, sample_fraction=None):
    """
    Load and prepare data from parquet using PySpark
    
    Args:
        spark: SparkSession
        file_path: Path to parquet file/directory
        sample_fraction: If provided, sample this fraction of data (for testing)
    
    Returns:
        PySpark DataFrame with cleaned and prepared data
    """
    
    print(f"📂 Loading data from: {file_path}")
    
    # Load parquet (handles directories with multiple files automatically)
    df = spark.read.parquet(file_path)
    
    # Apply sampling if requested (useful for development/testing)
    if sample_fraction is not None and 0 < sample_fraction < 1:
        print(f"🎲 Sampling {sample_fraction*100:.1f}% of data")
        df = df.sample(fraction=sample_fraction, seed=42)
    
    initial_count = df.count()
    print(f"📊 Initial records: {initial_count:,}")
    
    # NOTE: Removed global orderBy — Window functions handle their own ordering.
    
    # Drop columns with too many nulls (>80% threshold) — ONE Spark job
    print("🧹 Cleaning data: dropping high-null columns...")
    null_threshold = 0.8
    total_rows = initial_count
    
    # Calculate null fractions for ALL columns in a single agg()
    null_exprs = [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in df.columns
    ]
    null_counts = df.agg(*null_exprs).collect()[0]
    
    columns_to_drop = [
        c for c in df.columns 
        if null_counts[c] is not None and null_counts[c] / total_rows > null_threshold
    ]
    
    if columns_to_drop:
        print(f"   Dropping {len(columns_to_drop)} columns with >{null_threshold*100:.0f}% nulls")
        df = df.drop(*columns_to_drop)
    
    # Fill numeric columns' NaNs with 0
    print("🔧 Filling missing values in numeric columns...")
    numeric_types = ["int", "bigint", "double", "float", "decimal"]
    numeric_cols = [
        field.name for field in df.schema.fields
        if any(t in str(field.dataType).lower() for t in numeric_types)
    ]
    
    fill_dict = {col: 0 for col in numeric_cols}
    df = df.fillna(fill_dict)
    
    # Remove rows where delinquency_bucket is Null or '10. Closed'
    print("🧹 Filtering out closed accounts...")
    df = df.filter(F.col('delinquency_bucket').isNotNull())
    df = df.filter(F.col('delinquency_bucket') != '10. Closed')
    
    # Map delinquency_bucket to risk_stage_num
    print("🏷️  Mapping delinquency buckets to risk stages...")
    bucket_to_stage_num = {
        "1. Current": 0,
        "2. 1-Cycle DQ": 1,
        "3. 2-Cycle DQ": 1,
        "4. 3-Cycle DQ": 2,
        "5. 4-Cycle DQ": 2,
        "6. 5-Cycle DQ": 2,
        "7. 6-Cycle DQ": 2,
        "8. 7+-Cycle DQ": 2,
        "9. Charged-off": 3
    }
    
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
    }
    
    # Create mapping expressions
    stage_num_expr = F.create_map([F.lit(x) for pair in bucket_to_stage_num.items() for x in pair])
    stage_expr = F.create_map([F.lit(x) for pair in bucket_to_stage.items() for x in pair])
    
    df = df.withColumn('risk_stage_num', stage_num_expr[F.col('delinquency_bucket')])
    df = df.withColumn('risk_stage', stage_expr[F.col('delinquency_bucket')])
    
    # Remove rows with null risk_stage_num
    df = df.filter(F.col('risk_stage_num').isNotNull())
    
    # Create calendar_month for temporal forecasting
    if 'measurement_date' in df.columns:
        print("📅 Creating calendar features...")
        # Ensure measurement_date is timestamp type
        df = df.withColumn('measurement_date', F.to_timestamp('measurement_date'))
        df = df.withColumn('calendar_month', F.month('measurement_date'))
    
    final_count = df.count()
    unique_accounts = df.select('cc_account_id').distinct().count()
    
    print(f"\n✅ Data preparation complete:")
    print(f"   Records: {initial_count:,} → {final_count:,}")
    print(f"   Unique accounts: {unique_accounts:,}")
    
    # Show risk stage distribution
    print(f"\n📊 Risk stage distribution:")
    stage_dist = df.groupBy('risk_stage_num').count().orderBy('risk_stage_num').collect()
    stage_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    for row in stage_dist:
        stage_idx = int(row['risk_stage_num'])
        count = row['count']
        pct = count / final_count * 100
        print(f"   {stage_names[stage_idx]}: {count:,} ({pct:.1f}%)")
    
    # Cache the cleaned dataframe for better performance
    df.cache()
    
    return df


def samples_to_arrays_spark(samples, metadata_df=None):
    """
    Convert samples list to numpy arrays
    
    Args:
        samples: List of sample dictionaries from multi-horizon sequence generation
        metadata_df: Optional pandas DataFrame with metadata
    
    Returns:
        X: Features array (last MOB features)
        Y: Targets array
        mask: Mask array
        metadata: Metadata DataFrame
    """
    
    X = np.array([s['features'] for s in samples])  # Full sequence: (n_samples, seq_len, n_features)
    Y = np.array([s['targets'] for s in samples])
    mask = np.array([s['mask'] for s in samples])
    
    if metadata_df is None:
        metadata = pd.DataFrame([s['metadata'] for s in samples])
    else:
        metadata = metadata_df
    
    return X, Y, mask, metadata


def collect_to_pandas_batched(df, batch_size=100000):
    """
    Collect a large PySpark DataFrame to pandas in batches to avoid memory issues.
    
    Uses Spark's Arrow-based toPandas with limit/offset pattern instead of
    row_number() (which forces all data to a single partition and OOMs).
    
    Args:
        df: PySpark DataFrame
        batch_size: Number of rows per batch
    
    Returns:
        pandas DataFrame
    """
    
    print(f"📦 Collecting PySpark DataFrame to pandas in batches of {batch_size:,}...")
    
    total_rows = df.count()
    print(f"   Total rows: {total_rows:,}")
    
    if total_rows <= batch_size * 2:
        # Small enough to collect directly — Spark Arrow is efficient
        print(f"   Dataset small enough for direct collection")
        result_df = df.toPandas()
        print(f"✅ Collected {len(result_df):,} rows to pandas")
        return result_df
    
    # For large datasets, use monotonically_increasing_id for batching
    # This is partition-local, so no single-partition bottleneck
    id_col = "__batch_id__"
    df_with_id = df.withColumn(id_col, F.monotonically_increasing_id())
    df_with_id.cache()
    
    # Get the min/max IDs to determine batch ranges
    id_stats = df_with_id.agg(F.min(id_col).alias("min_id"), F.max(id_col).alias("max_id")).collect()[0]
    min_id, max_id = id_stats["min_id"], id_stats["max_id"]
    
    # Collect using ID ranges (approximate batching — some batches may be larger/smaller)
    batches = []
    # Use percentile-based splits for more even batching
    n_batches = max(1, total_rows // batch_size)
    quantile_probs = [i / n_batches for i in range(n_batches + 1)]
    boundaries = df_with_id.approxQuantile(id_col, quantile_probs, 0.01)
    
    for i in range(len(boundaries) - 1):
        lo, hi = boundaries[i], boundaries[i + 1]
        batch_df = df_with_id.filter((F.col(id_col) >= lo) & (F.col(id_col) < hi))
        batch_pandas = batch_df.drop(id_col).toPandas()
        batches.append(batch_pandas)
        print(f"   Batch {i+1}/{len(boundaries)-1}: {len(batch_pandas):,} rows")
    
    df_with_id.unpersist()
    
    result_df = pd.concat(batches, ignore_index=True)
    print(f"✅ Collected {len(result_df):,} rows to pandas")
    
    return result_df


def prepare_features_for_pytorch(df, feature_cols, batch_collect_size=100000):
    """
    Prepare PySpark DataFrame features for PyTorch training
    
    This function efficiently converts PySpark DataFrames to numpy arrays
    suitable for PyTorch, using batched collection to manage memory.
    
    Args:
        df: PySpark DataFrame with features
        feature_cols: List of feature column names
        batch_collect_size: Size of batches for collection
    
    Returns:
        numpy array of features
    """
    
    print(f"🔄 Preparing features for PyTorch...")
    
    # Select only feature columns
    df_features = df.select(*feature_cols)
    
    # Collect to pandas in batches
    df_pandas = collect_to_pandas_batched(df_features, batch_size=batch_collect_size)
    
    # Convert to numpy
    features_array = df_pandas.values
    
    print(f"✅ Features prepared: shape {features_array.shape}")
    
    return features_array


def optimize_spark_dataframe(df, num_partitions="auto", persist_level="MEMORY_AND_DISK"):
    """
    Optimize Spark DataFrame for processing on Databricks.
    
    Args:
        df: Input Spark DataFrame
        num_partitions: Number of partitions ("auto" for cluster-based calculation, or integer)
        persist_level: Storage level for caching ("MEMORY_ONLY", "MEMORY_AND_DISK", "DISK_ONLY")
    
    Returns:
        Optimized and persisted DataFrame
    """
    # Auto-calculate optimal partitions based on cluster resources
    if num_partitions == "auto" or num_partitions is None:
        spark = df.sparkSession
        num_cores = int(spark.sparkContext.defaultParallelism)
        num_partitions = num_cores * 2  # 2x cores for better parallelism
        print(f"   Auto-detected {num_cores} cores → using {num_partitions} partitions")
    else:
        # Ensure it's an integer
        num_partitions = int(num_partitions)
        print(f"   Using specified {num_partitions} partitions")
    
    # Repartition for balanced distribution
    df = df.repartition(num_partitions)
    print(f"   Repartitioned to {num_partitions} partitions")
    
    # Apply persistence/caching with correct storage levels
    if persist_level:
        from pyspark import StorageLevel
        level_map = {
            "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
            "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
            "DISK_ONLY": StorageLevel.DISK_ONLY,
        }
        storage_level = level_map.get(persist_level, StorageLevel.MEMORY_AND_DISK)
        df.persist(storage_level)
        print(f"   Applied {persist_level} persistence")
    
    return df


def pad_sequences(sequences, maxlen, dtype=torch.float):
    """Pad sequences for PyTorch (same as original)"""
    padded = torch.zeros(len(sequences), maxlen, sequences[0].shape[-1], dtype=dtype)
    lengths = []
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        padded[i, :length, :] = torch.tensor(seq[:length])
        lengths.append(length)
    return padded, lengths


def collate_fn(batch):
    """
    Collate function for PyTorch DataLoader.
    
    Expected batch element: (features, targets, mask, seq_len, initial_state, metadata)
    
    Returns: (padded_features, targets, masks, seq_lens, initial_states, metadatas)
    """
    features = [s[0] for s in batch]
    targets = [s[1] for s in batch]
    masks = [s[2] for s in batch]
    seq_lens_raw = [s[3] for s in batch]
    initial_states_raw = [s[4] for s in batch]
    metadatas = [s[5] for s in batch]
    
    seq_lens = torch.tensor([int(sl) if not isinstance(sl, torch.Tensor) else sl.item() 
                             for sl in seq_lens_raw], dtype=torch.long)
    initial_states = torch.tensor([int(st) if not isinstance(st, torch.Tensor) else st.item()
                                   for st in initial_states_raw], dtype=torch.long)
    
    padded_histories = pad_sequence(features, batch_first=True)
    targets = torch.stack(targets)
    masks = torch.stack(masks)
    return padded_histories, targets, masks, seq_lens, initial_states, metadatas


def get_spark_config_for_databricks():
    """
    Get recommended Spark configuration for Databricks with large datasets
    
    Returns:
        Dictionary of Spark configuration settings
    """
    
    config = {
        # Memory settings
        "spark.executor.memory": "8g",
        "spark.driver.memory": "8g",
        "spark.executor.memoryOverhead": "2g",
        "spark.driver.memoryOverhead": "2g",
        
        # Shuffle settings for large joins/aggregations
        "spark.sql.shuffle.partitions": "800",
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        
        # Broadcast join threshold
        "spark.sql.autoBroadcastJoinThreshold": "50MB",
        
        # Serialization
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        
        # Dynamic allocation
        "spark.dynamicAllocation.enabled": "true",
        "spark.dynamicAllocation.minExecutors": "2",
        "spark.dynamicAllocation.maxExecutors": "20",
        
        # Parquet settings for optimal read
        "spark.sql.parquet.compression.codec": "snappy",
        "spark.sql.parquet.mergeSchema": "false",
        "spark.sql.parquet.filterPushdown": "true",
        
        # Delta Lake optimizations (if using Delta)
        "spark.databricks.delta.optimizeWrite.enabled": "true",
        "spark.databricks.delta.autoCompact.enabled": "true",
    }
    
    return config


def print_spark_execution_plan(df, description="DataFrame"):
    """
    Print Spark execution plan for debugging and optimization
    
    Args:
        df: PySpark DataFrame
        description: Description of the DataFrame
    """
    
    print(f"\n📋 Execution Plan for {description}:")
    print("="*60)
    df.explain(extended=False)
    print("="*60)