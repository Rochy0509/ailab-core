from typing import Dict, Tuple
import numpy as np
from metrics.metrics import (
    mean_squared_error, r_squared_score, root_mean_square_error,
    macro_f1, macro_precision, macro_recall,
    confusion_matrix, classification_report,
    tree_depth, count_nodes, count_leaves
)
from regression_models.regression_models import (
    linear_regression, Logistic_Regression, Multinomial_Logistic_Regression
)
from decision_trees.decision_tree import Decision_Tree
from knn.knn import KNN
from bayesian.bayesian_classifier import Naive_Bayes


def _compute_metrics(y_true, y_pred, prefix: str) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Compute regression metrics for true and predicted values."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    metrics = {
        f"{prefix}_mse": mean_squared_error(yt, yp),
        f"{prefix}_rmse": root_mean_square_error(yt, yp),
        f"{prefix}_r2": r_squared_score(yt, yp),
        f"{prefix}_samples": len(yt),
    }
    return metrics, yt, yp


def train_linear_model(X_train_norm, y_train, X_test_norm, y_test, params: dict):
    """Train a linear regression model."""
    model = linear_regression(
        learning_rate=params.get("learning_rate", 0.01),
        num_iter=int(params.get("num_iter", 1000)),
    )
    model.fit(X_train_norm, y_train)

    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)

    train_metrics, yt_tr, yp_tr = _compute_metrics(y_train, y_train_pred, "train")
    test_metrics, yt_te, yp_te = _compute_metrics(y_test, y_test_pred, "test")

    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, {}, model


def train_logistic_model(X_train_norm, y_train, X_test_norm, y_test, params: dict):
    """Train a logistic regression model (binary or multinomial)."""
    n_classes = len(np.unique(y_train))
    
    if n_classes > 2:
        model = Multinomial_Logistic_Regression(
            learning_rate=params.get("learning_rate", 0.1),
            num_iter=int(params.get("num_iter", 2000))
        )
        is_binary = False
    else:
        model = Logistic_Regression(
            learning_rate=params.get("learning_rate", 0.01),
            num_iter=int(params.get("num_iter", 1000))
        )
        is_binary = True
    
    model.fit(X_train_norm, y_train)
    
    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)
    y_train_proba = model.predict_proba(X_train_norm)
    y_test_proba = model.predict_proba(X_test_norm)
    
    train_cm = confusion_matrix(y_train, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    
    if is_binary:
        train_report = classification_report(y_train, y_train_pred, y_train_proba)
        test_report = classification_report(y_test, y_test_pred, y_test_proba)
        
        train_metrics = {
            **{f'train_{k}': v for k, v in train_report.items()},
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            **{f'test_{k}': v for k, v in test_report.items()},
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba,
            'y_test_proba': y_test_proba,
        }
    else:
        train_acc = np.mean(y_train == y_train_pred)
        test_acc = np.mean(y_test == y_test_pred)
        
        train_metrics = {
            'train_accuracy': train_acc,
            'train_macro_precision': macro_precision(y_train, y_train_pred, n_classes),
            'train_macro_recall': macro_recall(y_train, y_train_pred, n_classes),
            'train_macro_f1': macro_f1(y_train, y_train_pred, n_classes),
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            'test_accuracy': test_acc,
            'test_macro_precision': macro_precision(y_test, y_test_pred, n_classes),
            'test_macro_recall': macro_recall(y_test, y_test_pred, n_classes),
            'test_macro_f1': macro_f1(y_test, y_test_pred, n_classes),
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba,
            'y_test_proba': y_test_proba,
        }
    
    yt_tr = np.asarray(y_train)
    yp_tr = np.asarray(y_train_pred)
    yt_te = np.asarray(y_test)
    yp_te = np.asarray(y_test_pred)
    
    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model


def train_decision_tree_model(X_train_norm, y_train, X_test_norm, y_test, params: dict):
    """Train a decision tree classifier."""
    n_classes = len(np.unique(y_train))
    
    model = Decision_Tree(
        max_depth=int(params.get("max_depth", 5)),
        min_samples_split=int(params.get("min_samples_split", 2))
    )
    
    model.fit(X_train_norm, y_train)
    
    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)
    y_train_proba = model.predict_proba(X_train_norm)
    y_test_proba = model.predict_proba(X_test_norm)
    
    train_cm = confusion_matrix(y_train, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    
    tree_info = {
        'tree_depth': tree_depth(model),
        'tree_nodes': count_nodes(model),
        'tree_leaves': count_leaves(model),
    }
    
    is_binary = n_classes == 2
    
    if is_binary:
        train_report = classification_report(y_train, y_train_pred, y_train_proba[:, 1])
        test_report = classification_report(y_test, y_test_pred, y_test_proba[:, 1])
        
        train_metrics = {
            **{f'train_{k}': v for k, v in train_report.items()},
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
            **{f'train_{k}': v for k, v in tree_info.items()},
        }
        
        test_metrics = {
            **{f'test_{k}': v for k, v in test_report.items()},
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
            **{f'test_{k}': v for k, v in tree_info.items()},
        }
        
        extras = {
            'y_train_proba': y_train_proba[:, 1],
            'y_test_proba': y_test_proba[:, 1],
        }
    else:
        train_acc = np.mean(y_train == y_train_pred)
        test_acc = np.mean(y_test == y_test_pred)
        
        train_metrics = {
            'train_accuracy': train_acc,
            'train_macro_precision': macro_precision(y_train, y_train_pred, n_classes),
            'train_macro_recall': macro_recall(y_train, y_train_pred, n_classes),
            'train_macro_f1': macro_f1(y_train, y_train_pred, n_classes),
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
            **{f'train_{k}': v for k, v in tree_info.items()},
        }
        
        test_metrics = {
            'test_accuracy': test_acc,
            'test_macro_precision': macro_precision(y_test, y_test_pred, n_classes),
            'test_macro_recall': macro_recall(y_test, y_test_pred, n_classes),
            'test_macro_f1': macro_f1(y_test, y_test_pred, n_classes),
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
            **{f'test_{k}': v for k, v in tree_info.items()},
        }
        
        extras = {
            'y_train_proba': y_train_proba,
            'y_test_proba': y_test_proba,
        }
    
    yt_tr = np.asarray(y_train)
    yp_tr = np.asarray(y_train_pred)
    yt_te = np.asarray(y_test)
    yp_te = np.asarray(y_test_pred)
    
    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model

def train_knn_model(X_train_norm, y_train, X_test_norm, y_test, params: dict):
    """Train a KNN classifier.""" 
    n_classes = len(np.unique(y_train))
    
    model = KNN(
        k=int(params.get("k", 5)),
        p=params.get("p", 2)
    )
    
    model.fit(X_train_norm, y_train)
    
    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)
    y_train_proba = model.predict_proba(X_train_norm)
    y_test_proba = model.predict_proba(X_test_norm)
    
    train_cm = confusion_matrix(y_train, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    
    is_binary = n_classes == 2
    
    if is_binary:
        train_report = classification_report(y_train, y_train_pred, y_train_proba[:, 1])
        test_report = classification_report(y_test, y_test_pred, y_test_proba[:, 1])
        
        train_metrics = {
            **{f'train_{k}': v for k, v in train_report.items()},
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            **{f'test_{k}': v for k, v in test_report.items()},
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba[:, 1],
            'y_test_proba': y_test_proba[:, 1],
        }
    else:
        train_acc = np.mean(y_train == y_train_pred)
        test_acc = np.mean(y_test == y_test_pred)
        
        train_metrics = {
            'train_accuracy': train_acc,
            'train_macro_precision': macro_precision(y_train, y_train_pred, n_classes),
            'train_macro_recall': macro_recall(y_train, y_train_pred, n_classes),
            'train_macro_f1': macro_f1(y_train, y_train_pred, n_classes),
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            'test_accuracy': test_acc,
            'test_macro_precision': macro_precision(y_test, y_test_pred, n_classes),
            'test_macro_recall': macro_recall(y_test, y_test_pred, n_classes),
            'test_macro_f1': macro_f1(y_test, y_test_pred, n_classes),
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba,
            'y_test_proba': y_test_proba,
        }
    
    yt_tr = np.asarray(y_train)
    yp_tr = np.asarray(y_train_pred)
    yt_te = np.asarray(y_test)
    yp_te = np.asarray(y_test_pred)
    
    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model


def train_naive_bayes_model(X_train_norm, y_train, X_test_norm, y_test, params: dict):
    """Train a Naive Bayes classifier.""" 
    n_classes = len(np.unique(y_train))
    
    model = Naive_Bayes(
        var_smoothing=params.get("var_smoothing", 1e-9)
    )
    
    model.fit(X_train_norm, y_train)
    
    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)
    y_train_proba = model.predict_proba(X_train_norm)
    y_test_proba = model.predict_proba(X_test_norm)
    
    train_cm = confusion_matrix(y_train, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    
    is_binary = n_classes == 2
    
    if is_binary:
        train_report = classification_report(y_train, y_train_pred, y_train_proba[:, 1])
        test_report = classification_report(y_test, y_test_pred, y_test_proba[:, 1])
        
        train_metrics = {
            **{f'train_{k}': v for k, v in train_report.items()},
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            **{f'test_{k}': v for k, v in test_report.items()},
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba[:, 1],
            'y_test_proba': y_test_proba[:, 1],
        }
    else:
        train_acc = np.mean(y_train == y_train_pred)
        test_acc = np.mean(y_test == y_test_pred)
        
        train_metrics = {
            'train_accuracy': train_acc,
            'train_macro_precision': macro_precision(y_train, y_train_pred, n_classes),
            'train_macro_recall': macro_recall(y_train, y_train_pred, n_classes),
            'train_macro_f1': macro_f1(y_train, y_train_pred, n_classes),
            'train_samples': len(y_train),
            'train_confusion_matrix': train_cm,
        }
        
        test_metrics = {
            'test_accuracy': test_acc,
            'test_macro_precision': macro_precision(y_test, y_test_pred, n_classes),
            'test_macro_recall': macro_recall(y_test, y_test_pred, n_classes),
            'test_macro_f1': macro_f1(y_test, y_test_pred, n_classes),
            'test_samples': len(y_test),
            'test_confusion_matrix': test_cm,
        }
        
        extras = {
            'y_train_proba': y_train_proba,
            'y_test_proba': y_test_proba,
        }
    
    yt_tr = np.asarray(y_train)
    yp_tr = np.asarray(y_train_pred)
    yt_te = np.asarray(y_test)
    yp_te = np.asarray(y_test_pred)
    
    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model