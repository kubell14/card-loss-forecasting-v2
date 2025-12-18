
# Credit Risk Forecasting Model - Training Summary

## Model Architecture
- Type: RNNLSTMHybrid
- Input Size: 321 features
- Hidden Size: 64
- Layers: 2
- Output Size: 4 states
- Sequence Length: 12 months
- Total Parameters: 139,632

## Training Configuration
- Training Sequences: 80,119
- Validation Sequences: 19,881
- Batch Size: 64
- Learning Rate: 0.001
- Epochs Trained: 23
- Early Stopping: True

## Performance Metrics
- Final Training Loss: 0.6737
- Best Validation Loss: 0.7016
- Validation Accuracy: 0.752
- Charge-off AUC: 0.949

## Class Weights Used
- Current: 1.0x
- Early Delinquent: 3.0x
- Delinquent: 3.5x
- Charged-off: 6.0x

## Data Leakage Prevention
- Feature Range: [5.00, 10.00]
- Target Range: [0, 1, 2, 3]
- No Overlap: ✅

Generated: 2025-11-06 16:17:46
