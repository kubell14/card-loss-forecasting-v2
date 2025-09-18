
# Credit Risk Forecasting Model - Training Summary

## Model Architecture
- Type: RNNLSTMHybrid
- Input Size: 331 features
- Hidden Size: 64
- Layers: 2
- Output Size: 4 states
- Sequence Length: 12 months
- Total Parameters: 142,192

## Training Configuration
- Training Sequences: 80,010
- Validation Sequences: 19,990
- Batch Size: 64
- Learning Rate: 0.001
- Epochs Trained: 24
- Early Stopping: True

## Performance Metrics
- Final Training Loss: 0.6635
- Best Validation Loss: 0.6610
- Validation Accuracy: 0.777
- Charge-off AUC: 0.961

## Class Weights Used
- Current: 1.0x
- Early Delinquent: 2.0x
- Delinquent: 2.5x
- Charged-off: 3.0x

## Data Leakage Prevention
- Feature Range: [5.00, 10.00]
- Target Range: [0, 1, 2, 3]
- No Overlap: ✅

Generated: 2025-09-16 13:14:18
