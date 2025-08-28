# Credit Risk Forecasting v3 - GitHub Copilot Instructions

## Project Overview
This is a multi-state survival modeling system for credit risk forecasting using PyTorch LSTM models. The system predicts transitions between credit risk states (Current → Early Delinquent → Delinquent → Charged-off) over a 20-month horizon using temporal account sequences.

## Critical Architecture Patterns

### Multi-State Sequence Modeling
The core pattern is **sequence-level stratified sampling** with **absorbing states**:
- Use `create_multistate_sequences()` to generate account-level sequences with proper masking
- Apply `create_stratified_sequence_dataset()` for class balancing at sequence level (not timestep level)
- Always handle absorbing states (Charged-off) with zero-padding and mask=0 after absorption
- Validation data stays in natural distribution while training data is stratified

### Data Leakage Prevention (CRITICAL)
```python
# CRITICAL: Feature scaling must avoid target value ranges [0,1,2,3]
scaler = MinMaxScaler(feature_range=(5, 10))  # Never [0,1] or StandardScaler
```
**Why**: The model targets are risk_stage_num ∈ {0,1,2,3}. StandardScaler or MinMaxScaler(0,1) creates features that overlap with targets, causing perfect prediction through data leakage.

### Training Pipeline Sequence
1. `engineer_features()` with [5,10] scaling range and Markov features
2. `create_multistate_sequences()` for temporal sequences with absorbing states
3. `create_stratified_sequence_dataset()` for training balance (40/25/25/10 distribution)
4. `MaskedCrossEntropyLoss` with moderate class weights (2-10:1 ratio max)

## Key Components

### Feature Engineering (`src/feature_engineer.py`)
- **Pattern**: Always use MinMaxScaler(feature_range=(5,10)) to prevent target leakage
- **Markov Features**: Create transition-based features with `include_markov=True`
- **Risk Indicators**: Use expanding windows (never future data)
- **Behavioral Features**: Past-only payment patterns, utilization volatility, balance trends

### Sequence Generation (`src/multistate_sequence_generator.py`)
- **Pattern**: Account-level sequences with terminal state classification
- **Masking**: `mask[i,t] = 1` for observed timesteps, `0` for padding/post-absorption
- **Right-censoring**: Handle accounts that don't reach max_horizon without absorption
- **Absorbing States**: Once Charged-off, sequence continues with zero-padding

### Model Training (`src/trainer.py`)
- **Pattern**: Train on stratified sequences, validate on natural distribution
- **Loss Function**: Use MaskedCrossEntropyLoss with moderate weights (avoid 1000:1+ ratios)
- **Evaluation**: Focus on account-level terminal state prediction, not just timestep accuracy
- **Progressive Training**: Start with minority-heavy sequences, gradually add majority class

## Business Context
This models the reality that:
- 85% of timesteps are "Current" transitions due to temporal progression
- Minority classes (Charged-off) often have shorter account histories
- Model must predict meaningful transitions, not just majority class
- Account-level AUC for charge-off prediction should be 0.85-0.92

## Anti-Patterns to Avoid

### Data Leakage
- **Never** use StandardScaler (creates target value overlap)
- **Never** use MinMaxScaler with feature_range=(0,1) or any range overlapping [0,1,2,3]
- **Always** check: `df[features].min()` should be ≥ 5, `df[features].max()` should be ≤ 10

### Class Imbalance
- **Never** exclude short-history accounts (minority class bias)
- **Never** use extreme class weights (>100:1 ratios cause prediction collapse)
- **Never** apply SMOTE at timestep level (use sequence-level balancing)
- **Always** use stratified sampling at sequence level, not timestep level

### Temporal Issues
- **Never** use future data in features (avoid rolling windows, use expanding)
- **Never** include features that "leak" the target (month-ahead delinquency indicators)
- **Always** validate with `validate_multistate_sequences()`

## Key Files and Responsibilities

- **`src/config.py`**: Horizon (20 months), batch size, learning rate, device settings
- **`src/trainer.py`**: Main orchestration with stratified sampling and business evaluation
- **`src/feature_engineer.py`**: Scaling [5,10] and Markov feature generation
- **`src/multistate_sequence_generator.py`**: Sequence creation with absorbing states
- **`src/model.py`**: RNNLSTMHybrid architecture
- **`src/validator.py`**: Business metrics, PSI, calibration, ROC curves

## Testing/Debugging Checklist

### Data Leakage Detection
```python
# Check feature ranges don't overlap [0,1,2,3]
print(f"Feature range: [{df[features].min().min():.2f}, {df[features].max().max():.2f}]")
# Should show [5.00, 10.00] or similar non-overlapping range
```

### Sequence Balance Verification
```python
# Terminal state distribution should be ~40/25/25/10 after stratification
# Natural distribution is ~85/7/6/1 (heavily imbalanced)
```

### Training Monitoring
- Minority predictions should appear within 10-20 epochs
- Account-level charge-off AUC should be 0.85-0.92
- Validation loss should decrease (not just training loss)

### Business Metrics
- Focus on account-level terminal state accuracy
- Critical transition accuracy (deterioration/recovery)
- Population Stability Index (PSI) < 0.2 for model stability

## Model Architecture Notes
- **RNNLSTMHybrid**: Combines LSTM with temporal pooling
- **Sequence Length**: 20 months (HORIZON in config.py)
- **States**: 4 risk stages (Current=0, Early Delinquent=1, Delinquent=2, Charged-off=3)
- **Features**: ~50-100 engineered features including Markov transition probabilities

## Common Debugging Scenarios

### Model Predicts Only Majority Class
1. Check class weights are reasonable (< 10:1 ratio)
2. Verify stratified sampling is applied to training data
3. Ensure features don't have extreme outliers
4. Monitor minority class predictions in early epochs

### Data Leakage Suspected (Unrealistic Performance)
1. Check feature scaling range doesn't overlap [0,1,2,3]
2. Verify no future data used in feature engineering
3. Run explicit leakage detection with random target permutation
4. Check Markov features use only past transition patterns

### Poor Business Performance Despite Good Loss
1. Evaluate account-level metrics (not just timestep accuracy)
2. Check sequence-level evaluation vs timestep-level
3. Verify absorbing state handling in sequences
4. Assess critical transition prediction quality
