import numpy as np

# Sequence Classification Metrics (Parity check)
def calculate_accuracy(y_pred_probs, y_true):
    """
    Computes accuracy.
    """
    preds = np.argmax(y_pred_probs, axis=1)
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        actuals = np.argmax(y_true, axis=1)
    else:
        actuals = y_true.squeeze()
    return np.mean(preds == actuals)

def confusion_matrix(y_true, y_pred):
    """
    Computes confusion matrix.
    """
    y_true = np.array(y_true).squeeze()
    y_pred = np.array(y_pred).squeeze()
    
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    num_classes = len(unique_classes) if len(unique_classes) > 1 else 2
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm, num_classes

def classification_report_metrics(y_pred_probs, y_true_oh, y_true_labels):
    """
    Computes precision, recall, and F1-score for binary parity classification.
    """
    preds = np.argmax(y_pred_probs, axis=1)
    actuals = y_true_labels.squeeze()
    
    tp = np.sum((preds == 1) & (actuals == 1))
    fp = np.sum((preds == 1) & (actuals == 0))
    fn = np.sum((preds == 0) & (actuals == 1))
    tn = np.sum((preds == 0) & (actuals == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "Accuracy": np.mean(preds == actuals),
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn
    }

# Time-Series Forecasting Metrics
def calculate_forecasting_metrics(y_pred, y_true):
    """
    Computes R2, MSE, and MAE for forecasting predictions.
    """
    y_pred = y_pred.squeeze()
    y_true = y_true.squeeze()
    
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    
    r2 = 1.0 - (ss_res / (ss_tot + 1e-15))
    
    return {
        "R2-Score": r2,
        "MSE": mse,
        "MAE": mae
    }
