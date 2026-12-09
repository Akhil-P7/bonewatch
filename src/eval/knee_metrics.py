import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def calibrate(y, logits):
    y, logits = np.asarray(y), np.asarray(logits)

    def loss(log_t):
        x = logits / np.exp(log_t)
        return np.mean(np.logaddexp(0, x) - y * x)

    return float(np.exp(minimize_scalar(loss, bounds=(-5, 5), method="bounded").x))


def threshold(y, p):
    positives = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    return float(positives[int(np.ceil(0.9 * len(positives))) - 1])


def measures(y, p, decision):
    y = np.asarray(y)
    decision = np.asarray(decision)
    sensitivity = decision[y == 1].mean()
    specificity = 1 - decision[y == 0].mean()
    return np.array([roc_auc_score(y, p), (sensitivity + specificity) / 2, sensitivity, specificity])


def calibrated(y, logits):
    t = calibrate(y, logits)
    return t, threshold(y, expit(logits / t))
