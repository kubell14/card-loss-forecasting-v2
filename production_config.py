"""
Production Forecasting Configuration

Configuration settings for the production credit risk forecaster.
These settings should be adjusted based on your production requirements.
"""

# Model Configuration
MODEL_PATH = "outputs/model.pth"
SCALER_PATH = "outputs/scaler.pkl"

# Forecasting Parameters
DEFAULT_FORECAST_HORIZON = 72  # months
DEFAULT_TEMPERATURE = 1.0      # prediction temperature
DEFAULT_USE_ARGMAX = True      # use deterministic predictions

# Data Processing
REQUIRED_COLUMNS = [
    'account_id',
    'Month_on_Book', 
    'risk_stage_num'
]

OPTIONAL_COLUMNS = [
    'balance',
    'payment_amount',
    'utilization_rate',
    'calendar_month'
]

# Risk Stage Definitions
RISK_STAGES = {
    0: 'Current',
    1: 'Early Delinquent',
    2: 'Delinquent', 
    3: 'Charged Off'
}

# Output Configuration
OUTPUT_COLUMNS = [
    'account_id',
    'month_ahead',
    'forecast_mob',
    'predicted_state',
    'prob_chargeoff',
    'prob_current',
    'prob_early_delinquent',
    'prob_delinquent',
    'base_start_mob',
    'forecast_date',
    'model_version'
]

# Performance Settings
BATCH_PROCESSING_SIZE = 1000  # Process accounts in batches for memory efficiency
PROGRESS_REPORT_INTERVAL = 1000  # Report progress every N accounts

# Validation Thresholds
MAX_FORECAST_HORIZON = 120  # Maximum allowed forecast horizon (months)
MIN_ACCOUNT_HISTORY = 1     # Minimum months of history required
MAX_MISSING_VALUES_PCT = 0.1  # Maximum percentage of missing values allowed

# Feature Engineering Settings
FEATURE_RANGE = (5, 10)     # Feature scaling range (prevents target leakage)
OUTLIER_PERCENTILES = (1, 99)  # Outlier clipping percentiles

# Production Monitoring
EXPECTED_CHARGEOFF_RATE_RANGE = (0.05, 0.50)  # Expected range for validation
EXPECTED_ACCOUNT_COUNT_MIN = 10  # Minimum accounts for meaningful forecast

# File Paths
DEFAULT_OUTPUT_DIR = "forecasts"
BACKUP_OUTPUT_DIR = "forecasts/backups"

# Model Performance Baselines (for monitoring)
EXPECTED_MODEL_ACCURACY_MIN = 0.70
EXPECTED_CHARGEOFF_AUC_MIN = 0.80
