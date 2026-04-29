
# Credit Risk Forecasting Model - Training Summary

## Model Architecture
- Type: RNNLSTMHybrid
- Input Size: 328 features
- Hidden Size: 64
- Layers: 2
- Output Size: 4 states
- Sequence Length: 12 months
- Total Parameters: 141,424

## Training Configuration
- Training Sequences: 25,969
- Validation Sequences: 6,531
- Batch Size: 64
- Learning Rate: 0.001
- Epochs Trained: 41
- Early Stopping: True

## Performance Metrics
- Final Training Loss: 0.7024
- Best Validation Loss: 0.7139
- Validation Accuracy: 0.857
- Charge-off AUC: 0.949

## Class Weights Used
- Current: 1.0x
- Early Delinquent: 5.0x
- Delinquent: 8.0x
- Charged-off: 15.0x

## Data Leakage Prevention
- Feature Range: [N/A, N/A]
- Target Range: [0, 1, 2, 3]
- No Overlap: ✅

Generated: 2026-04-23 15:39:37
