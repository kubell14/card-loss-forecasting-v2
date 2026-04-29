"""
validator.py - Evaluation utilities for credit risk forecasting model.

Provides metric computation, calibration analysis, and population stability
index (PSI) for multi-class credit risk predictions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_fscore_support, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')


def multiclass_metrics(y_true, y_pred, y_prob, class_names=None):
    """
    Compute comprehensive multi-class metrics for credit risk model evaluation.
    
    Args:
        y_true: array of true class indices (0-3)
        y_pred: array of predicted class indices (0-3)
        y_prob: array of predicted probabilities (n_samples, n_classes)
        class_names: list of class names
    
    Returns:
        dict with overall and per-class metrics
    """
    if class_names is None:
        class_names = ['Current', 'Early Delinquent', 'Delinquent', 'Charged-off']
    
    n_classes = len(class_names)
    
    # Overall accuracy
    accuracy = (y_true == y_pred).mean()
    
    # Per-class precision, recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    
    # One-vs-rest AUC for each class
    auc_per_class = {}
    for i, name in enumerate(class_names):
        y_binary = (y_true == i).astype(int)
        if y_binary.sum() > 0 and len(np.unique(y_binary)) > 1:
            try:
                auc_per_class[name] = roc_auc_score(y_binary, y_prob[:, i])
            except ValueError:
                auc_per_class[name] = None
        else:
            auc_per_class[name] = None
    
    # Macro and weighted averages
    macro_f1 = np.mean(f1)
    weighted_f1 = np.average(f1, weights=support) if support.sum() > 0 else 0.0
    
    results = {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'confusion_matrix': cm,
        'per_class': {}
    }
    
    for i, name in enumerate(class_names):
        results['per_class'][name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i]),
            'auc': auc_per_class.get(name)
        }
    
    return results


def binary_metrics(y_true, y_prob, threshold=0.5):
    """
    Compute binary classification metrics for charge-off detection.
    
    Args:
        y_true: binary array (1 = charged-off, 0 = not)
        y_prob: predicted probability of charge-off
        threshold: classification threshold
    
    Returns:
        dict with binary metrics
    """
    y_pred = (y_prob >= threshold).astype(int)
    
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # AUC
    auc = None
    if y_true.sum() > 0 and len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = None
    
    # Average Precision (PR-AUC) — better for imbalanced data
    avg_precision = None
    if y_true.sum() > 0 and len(np.unique(y_true)) > 1:
        try:
            avg_precision = average_precision_score(y_true, y_prob)
        except ValueError:
            avg_precision = None
    
    return {
        'threshold': threshold,
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'auc': float(auc) if auc is not None else None,
        'average_precision': float(avg_precision) if avg_precision is not None else None,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'prevalence': float(y_true.mean())
    }


def calibration_curve_plot(y_true, y_prob, n_bins=10, class_idx=3,
                           class_name='Charged-off', save_path=None):
    """
    Create calibration curve (reliability diagram) for a specific class.
    
    Args:
        y_true: array of true class indices
        y_prob: array of predicted probabilities (n_samples, n_classes) or (n_samples,)
        n_bins: number of calibration bins
        class_idx: which class to evaluate (default 3 = Charged-off)
        class_name: label for the class
        save_path: if provided, save plot to this path
    
    Returns:
        dict with calibration metrics (ECE, bin data)
    """
    # Handle 1D or 2D probability arrays
    if y_prob.ndim == 2:
        probs = y_prob[:, class_idx]
    else:
        probs = y_prob
    
    y_binary = (y_true == class_idx).astype(int)
    
    # Create calibration bins
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = []
    bin_true_freqs = []
    bin_pred_means = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if i == n_bins - 1:  # Include right edge in last bin
            mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
        
        if mask.sum() > 0:
            bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_true_freqs.append(y_binary[mask].mean())
            bin_pred_means.append(probs[mask].mean())
            bin_counts.append(int(mask.sum()))
    
    # Expected Calibration Error (ECE)
    total = sum(bin_counts)
    ece = sum(
        count / total * abs(true_freq - pred_mean)
        for count, true_freq, pred_mean in zip(bin_counts, bin_true_freqs, bin_pred_means)
    ) if total > 0 else 0.0
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Calibration curve
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
    ax1.plot(bin_pred_means, bin_true_freqs, 'o-', color='#1f77b4',
             linewidth=2, markersize=6, label=f'{class_name} (ECE={ece:.4f})')
    ax1.set_xlabel('Mean predicted probability', fontsize=11)
    ax1.set_ylabel('Observed frequency', fontsize=11)
    ax1.set_title(f'Calibration curve — {class_name}', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    
    # Histogram of predicted probabilities
    ax2.hist(probs, bins=50, color='#1f77b4', alpha=0.7, edgecolor='white')
    ax2.set_xlabel('Predicted probability', fontsize=11)
    ax2.set_ylabel('Count', fontsize=11)
    ax2.set_title(f'Prediction distribution — {class_name}', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Calibration plot saved to {save_path}")
    plt.close()
    
    return {
        'ece': float(ece),
        'bin_centers': bin_centers,
        'bin_true_freqs': bin_true_freqs,
        'bin_pred_means': bin_pred_means,
        'bin_counts': bin_counts
    }


def calculate_psi(expected, actual, n_bins=10):
    """
    Calculate Population Stability Index (PSI) between two distributions.
    
    Used to detect distribution shift between training and OOT data.
    
    PSI interpretation:
        < 0.10: No significant shift
        0.10 - 0.25: Moderate shift — investigate
        > 0.25: Significant shift — model may need retraining
    
    Args:
        expected: array of values from training/reference distribution
        actual: array of values from OOT/production distribution
        n_bins: number of bins for discretization
    
    Returns:
        dict with PSI value and per-bin breakdown
    """
    # Create bins based on expected distribution
    bin_edges = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    # Remove duplicate edges (can happen with discrete features)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 3:
        return {'psi': 0.0, 'interpretation': 'Insufficient unique bins', 'bins': []}
    
    # Compute bin proportions
    expected_counts = np.histogram(expected, bins=bin_edges)[0]
    actual_counts = np.histogram(actual, bins=bin_edges)[0]
    
    # Convert to proportions (add small epsilon to avoid log(0))
    eps = 1e-6
    expected_pcts = expected_counts / expected_counts.sum() + eps
    actual_pcts = actual_counts / actual_counts.sum() + eps
    
    # PSI formula: sum( (actual_pct - expected_pct) * ln(actual_pct / expected_pct) )
    psi_bins = (actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts)
    psi = float(np.sum(psi_bins))
    
    # Interpretation
    if psi < 0.10:
        interpretation = "No significant population shift"
    elif psi < 0.25:
        interpretation = "Moderate shift — investigate feature drift"
    else:
        interpretation = "Significant shift — model retraining recommended"
    
    return {
        'psi': psi,
        'interpretation': interpretation,
        'bins': [
            {
                'bin_edge_left': float(bin_edges[i]),
                'bin_edge_right': float(bin_edges[i + 1]),
                'expected_pct': float(expected_pcts[i]),
                'actual_pct': float(actual_pcts[i]),
                'psi_contribution': float(psi_bins[i])
            }
            for i in range(len(psi_bins))
        ]
    }
