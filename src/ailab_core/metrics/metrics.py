import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Linear Regression metrics

def mean_abs_error(actual_values, prediction):
    
    if len(actual_values) != len(prediction):
        raise ValueError("Input list actual_values, and prediction must match")

    return np.mean(np.abs(actual_values - prediction))

def mean_squared_error(actual_values, prediction):

    if len(actual_values) != len(prediction):
            raise ValueError("Input list actual_values, and prediction must match")

    return np.mean((actual_values - prediction) ** 2)

def r_squared_score(actual_values, prediction):
    
    if len(actual_values) != len(prediction):
        raise ValueError("Input list actual_values, and prediction must match")

    ss_res = np.sum((actual_values - prediction)**2)
    ss_tot = np.sum((actual_values- np.mean(actual_values))**2)
    return 1 - (ss_res / ss_tot)

def root_mean_square_error(actual_values, prediction):
    
    if len(actual_values) != len(prediction):
            raise ValueError("Input list actual_values, and prediction must match")

    return np.sqrt(np.mean((actual_values - prediction) ** 2))


#Logistic Regression Metrics

def confusion_matrix(actual_values, prediction, labels=None):
    
    actual_values = np.asarray(actual_values)
    prediction = np.asarray(prediction)
    
    if labels is None:
        all_labels = np.unique(np.concatenate((actual_values, prediction)))
        labels = sorted(all_labels)

    num_classes = len(labels)
    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)

    label_to_index = {label: i for i, label in enumerate(labels)}

    for i in range(len(actual_values)):
        true_label = actual_values[i]
        prediction_label = prediction[i]

        true_idx = label_to_index.get(true_label)
        pred_idx = label_to_index.get(prediction_label)

        if true_idx is not None and pred_idx is not None:
            conf_matrix[true_idx, pred_idx] += 1

    return conf_matrix

def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)  
    y_pred = np.asarray(y_pred) 
    return np.mean(y_true == y_pred)

def precision_score(actual_values, prediction, pos_label=1):
     y_true = np.asarray(actual_values) 
     y_pred = np.asarray(prediction) 

     tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
     fp = np.sum((y_true != pos_label) & (y_pred == pos_label))

     return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall_score(actual_values, prediction, pos_label=1):
    y_true = np.asarray(actual_values)
    y_pred = np.asarray(prediction)

    tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
    fn = np.sum((y_true == pos_label) & (y_pred != pos_label))

    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def specificity_score(actual_values, prediction, pos_label=1):
    y_true = np.asarray(actual_values)
    y_pred = np.asarray(prediction)

    negatives = y_true != pos_label
    tn = np.sum(negatives & (y_pred != pos_label))
    fp = np.sum(negatives & (y_pred == pos_label))

    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

def f1_score(actual_values, prediction, pos_label=1):
    prec = precision_score(actual_values, prediction, pos_label) 
    rec = recall_score(actual_values, prediction, pos_label)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

def roc_auc_score(y_true, y_proba):
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    
    # Sort by predicted probability (descending)
    desc_idx = np.argsort(y_proba)[::-1]
    y_true_sorted = y_true[desc_idx]
    
    # Calculate TPR and FPR at each threshold
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)
    
    total_pos = tps[-1]
    total_neg = fps[-1]
    
    if total_pos == 0 or total_neg == 0:
        return 0.5
    
    tpr = tps / total_pos
    fpr = fps / total_neg
    
    # Add (0,0) and (1,1) points
    tpr = np.concatenate([[0], tpr, [1]])
    fpr = np.concatenate([[0], fpr, [1]])
    
    # Calculate AUC using trapezoidal rule
    return np.trapz(tpr, fpr)


def classification_report(actual_values, prediction, y_proba=None, pos_label=1):
    y_true = np.asarray(actual_values)
    y_pred = np.asarray(prediction)

    report = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label),
        "recall": recall_score(y_true, y_pred, pos_label),
        "specificity": specificity_score(y_true, y_pred, pos_label),
        "f1_score": f1_score(y_true, y_pred, pos_label),
    }

    if y_proba is not None:
        proba = np.asarray(y_proba)
        if proba.ndim > 1 and proba.shape[1] >= 2:
            labels = np.unique(y_true)
            try:
                pos_index = list(sorted(labels)).index(pos_label)
            except ValueError:
                pos_index = -1
            proba = proba[:, pos_index]
        report["auc_roc"] = roc_auc_score(y_true, proba)

    return report

# logistic multinomial

def macro_precision(y_true, y_pred, n_classes):
    precisions = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        precisions.append(prec)
    return np.mean(precisions)

def macro_recall(y_true, y_pred, n_classes):
    recalls = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        recalls.append(rec)
    return np.mean(recalls)

def macro_f1(y_true, y_pred, n_classes):
    prec = macro_precision(y_true, y_pred, n_classes)
    rec = macro_recall(y_true, y_pred, n_classes)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

def tree_depth(tree):
    if tree.left is None and tree.right is None:
        return tree.depth
    
    left_depth = tree_depth(tree.left) if tree.left else tree.depth
    right_depth = tree_depth(tree.right) if tree.right else tree.depth
    
    return max(left_depth, right_depth)


def count_nodes(tree):
    if tree is None:
        return 0
    return 1 + count_nodes(tree.left) + count_nodes(tree.right)


def count_leaves(tree):
    if tree is None:
        return 0
    if tree.left is None and tree.right is None:
        return 1
    return count_leaves(tree.left) + count_leaves(tree.right)
