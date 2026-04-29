import torch

# Data paths
DATA_PATH = "data/2023_Oct_dataset_v2.csv"

# Model parameters — MUST match values used in model_training_pipeline.py
SEQ_LENGTH = 6   # forecast up to X months
HORIZON = 6      # Maximum horizon for sequences (months)
N_STAGES = 4      # delinquency stages
BATCH_SIZE = 64
LEARNING_RATE = 0.001   # Fixed: was 0.002, training uses 0.001
EPOCHS = 60             # Fixed: was 50, training uses 60
HIDDEN_SIZE = 64        # Fixed: was 128, training uses 64
NUM_LAYERS = 2
OUTPUT_SIZE = 4         # Added: number of output classes
DROPOUT = 0.2           # Added: dropout rate used in training
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Class weights for loss function (moderate to avoid prediction collapse)
CLASS_WEIGHTS = {
    0: 1.0,   # Current (baseline)
    1: 3.0,   # Early Delinquent
    2: 3.5,   # Delinquent
    3: 6.0    # Charged-off
}

# Stratified sampling distribution (sequence-level balancing)
STRATIFIED_DISTRIBUTION = {
    0: 0.65,  # Current
    1: 0.13,  # Early Delinquent
    2: 0.12,  # Delinquent
    3: 0.10   # Charged-off
}

# ============================================================================
# DATABRICKS / PYSPARK CONFIGURATION
# ============================================================================

# Memory Management for Large Datasets
SPARK_BATCH_SIZE = 10000
PANDAS_COLLECT_BATCH_SIZE = 100000
MAX_SEQUENCES_FOR_TRAINING = 50000

# PySpark Optimization Settings
SPARK_NUM_PARTITIONS = None
SPARK_PERSIST_LEVEL = "MEMORY_AND_DISK"

# Data Processing Configuration
USE_SAMPLING_FOR_DEV = False
SAMPLING_FRACTION = 0.1

# Feature Engineering
FEATURE_SCALING_RANGE = (5, 10)       # Critical: Must not overlap with target range [0,1,2,3]
OUTLIER_PERCENTILES = (1, 99)         # Percentile bounds for robust scaling
FEATURE_PADDING_VALUE = 7.5           # Midpoint of [5,10] for sequence padding

# Mask value for padded targets
MASK_VALUE = 99
