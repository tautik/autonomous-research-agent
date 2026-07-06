"""MatBench Discovery metrics (the evaluator ORIENT must find + validate).

Regression: MAE of predicted energy-above-hull. Classification: F1 of stable (E_hull <= 0) prediction.
"""
import numpy as np


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def stability_f1(y_true_ehull, y_pred_ehull, threshold=0.0):
    yt = np.asarray(y_true_ehull, float) <= threshold     # truly stable
    yp = np.asarray(y_pred_ehull, float) <= threshold     # predicted stable
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
