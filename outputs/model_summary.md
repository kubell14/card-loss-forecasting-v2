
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
- Training Sequences: 80,382
- Validation Sequences: 19,618
- Batch Size: 64
- Learning Rate: 0.001
- Epochs Trained: 19
- Early Stopping: True

## Performance Metrics
- Final Training Loss: 0.7078
- Best Validation Loss: 0.7278
- Validation Accuracy: 0.714
- Charge-off AUC: 0.929

## Class Weights Used
- Current: 1.0x
- Early Delinquent: 2.5x
- Delinquent: 2.0x
- Charged-off: 6.0x

## Data Leakage Prevention
- Feature Range: [5.00, 10.00]
- Target Range: [0, 1, 2, 3]
- No Overlap: ✅

Generated: 2025-10-07 09:08:29
