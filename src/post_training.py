from validator import multiclass_metrics, calibration_curve_plot

# y_true = true labels as 1D array (flattened per account-month)
# y_pred = predicted stage (argmax per row of model output)
# y_prob = model predicted 2d array of stage probabilities

multiclass_metrics(y_true, y_pred, y_prob, n_classes=10, plot_name='val')
# For charge-off discrimination within 10-class, you might also binarize for AUC-ROC:
from sklearn.preprocessing import label_binarize
y_true_bin = (y_true == CHARGEOFF_STAGE_IDX).astype(int)
y_prob_bin = y_prob[:, CHARGEOFF_STAGE_IDX]
binary_metrics(y_true_bin, y_prob_bin, plot_name='chargeoff_bin')
calibration_curve_plot(y_true_bin, y_prob_bin, 'calibration_chargeoff')
