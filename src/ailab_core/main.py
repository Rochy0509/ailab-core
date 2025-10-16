from pathlib import Path
from typing import Dict, Tuple
from utils.load_config import load_config

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype, is_object_dtype

from preprocessing.preprocess import load_datasets, clean_dataset, arrange_target, split_dataset, normalize_features
from utils.utils import corr_report, create_residual_plots, display_metrics, create_initial_visualizations, create_classification_plots, create_effect_plots
from utils.utils import create_multiclass_plots
from regression_models.regression_models import linear_regression, Logistic_Regression
from metrics.metrics import mean_squared_error, r_squared_score, root_mean_square_error, macro_f1, macro_precision, macro_recall

DATASETS, LINEAR_DEFAULTS, LOGISTIC_DEFAULTS, DEFAULT_THRESHOLD = load_config()

def prompt_dataset_choice() -> str | None:
    keys = list(DATASETS.keys())
    print("Available datasets:")
    for idx, key in enumerate(keys, start=1):
        print(f"  [{idx}] {DATASETS[key]['display']} ({key})")
    print("  [0] Exit")

    while True:
        selection = input("Select dataset by number or key: ").strip()
        if not selection:
            print("Please provide a selection.")
            continue
        lowered = selection.lower()
        if lowered in {"0", "q", "quit", "exit"}:
            return None
        if selection.isdigit():
            idx = int(selection)
            if 1 <= idx <= len(keys):
                return keys[idx - 1]
            print("Number out of range. Try again.")
            continue
        if lowered in DATASETS:
            return lowered
        print("Invalid option. Try again.")


def prompt_threshold(corr_series: pd.Series, default: float = DEFAULT_THRESHOLD) -> float:
    magnitudes = corr_series.abs().dropna()
    suggested = [
        ("median", float(np.median(magnitudes))) if len(magnitudes) else None,
        ("75th pct", float(np.quantile(magnitudes, 0.75))) if len(magnitudes) else None,
        ("max", float(magnitudes.max())) if len(magnitudes) else None,
    ]
    suggested = [item for item in suggested if item and item[1] > 0]

    if suggested:
        print("Suggested thresholds (abs correlation):")
        for label, value in suggested:
            print(f"  {label}: {value:.2f}")

    prompt = f"Enter correlation threshold (press Enter for default {default:.2f}): "
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = float(raw)
            if value < 0:
                print("Threshold cannot be negative.")
                continue
            return value
        except ValueError:
            print("Invalid number. Try again.")


def prompt_continue() -> bool:
    response = input("\nTrain another dataset? [y/N]: ").strip().lower()
    return response in {"y", "yes"}


def _encode_target(series: pd.Series, mapping: dict | None) -> pd.Series:
    if mapping:
        encoded = series.map(mapping)
        if encoded.isnull().any():
            missing = sorted(series[encoded.isnull()].unique())
            raise ValueError(f"Target mapping missing values: {missing}")
        return encoded.astype(float)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isnull().any():
        numeric = pd.Categorical(series).codes.astype(float)
    return numeric.astype(float)


def prepare_dataframe(dataset_key: str) -> Tuple[pd.DataFrame, str]:
    config = DATASETS[dataset_key]
    loaded = load_datasets([dataset_key], [str(config["path"])])
    df = loaded[dataset_key]

    column_remove = config.get("column_remove")
    if column_remove:
        df = clean_dataset(df, column_remove)
    else:
        df = clean_dataset(df)

    for col in config.get("drop_columns", []):
        if col in df.columns:
            df = df.drop(col, axis=1)

    target_col = config["target"]

    df[target_col] = _encode_target(df[target_col], config.get("target_mapping"))

    feature_frame = df.drop(columns=[target_col])
    feature_mappings: Dict[str, Dict[str, float]] = config.get("feature_mappings", {})
    for col, mapping in feature_mappings.items():
        if col in feature_frame.columns:
            mapped = feature_frame[col].map(mapping)
            if mapped.isnull().any():
                missing = sorted(feature_frame[col][mapped.isnull()].unique())
                raise ValueError(
                    f"Feature mapping for column '{col}' missing values: {missing}"
                )
            feature_frame[col] = mapped.astype(float)

    encoding = config.get("feature_encoding", "label")
    if encoding == "label":
        for col in feature_frame.columns:
            dtype = feature_frame[col].dtype
            if is_object_dtype(feature_frame[col]) or isinstance(dtype, CategoricalDtype):
                feature_frame[col] = pd.Categorical(feature_frame[col]).codes.astype(float)
    else:
        categorical_cols = feature_frame.select_dtypes(include=["object", "category"]).columns.tolist()
        if categorical_cols:
            feature_frame = pd.get_dummies(feature_frame, columns=categorical_cols, drop_first=True)

    feature_frame = feature_frame.apply(pd.to_numeric, errors="coerce")
    if feature_frame.isnull().any().any():
        feature_frame = feature_frame.fillna(0.0)

    processed = feature_frame.copy()
    processed[target_col] = df[target_col].astype(float)
    processed = arrange_target(processed, target_col)

    return processed, target_col


def _compute_metrics(y_true, y_pred, prefix: str) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    metrics = {
        f"{prefix}_mse": mean_squared_error(yt, yp),
        f"{prefix}_rmse": root_mean_square_error(yt, yp),
        f"{prefix}_r2": r_squared_score(yt, yp),
        f"{prefix}_samples": len(yt),
    }
    return metrics, yt, yp


def prompt_model_choice(dataset_key: str, target_series: pd.Series) -> str:
    config = DATASETS[dataset_key]
    unique_values = pd.unique(target_series)
    is_binary = len(unique_values) == 2
    n_classes = len(unique_values)

    options = ["linear", "logistic"]

    default_model = config.get("default_model")
    if default_model not in options:
        default_model = "logistic" if is_binary else "linear"

    print("Available models:")
    for idx, opt in enumerate(options, start=1):
        suffix = " (default)" if opt == default_model else ""
        if opt == "logistic":
            if is_binary:
                note = " - binary classification"
            else:
                note = f" - multi-class classification ({n_classes} classes)"
        else:
            note = ""
        print(f"  [{idx}] {opt.title()} Regression{suffix}{note}")

    while True:
        raw = input(f"Select model [default={default_model}]: ").strip().lower()
        if not raw:
            return default_model
        choice = None
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                choice = options[idx - 1]
        elif raw in options:
            choice = raw

        # Remove the binary check - logistic works for multi-class now
        if choice is not None:
            return choice

        print("Invalid selection. Try again.")


def train_linear_model(dataset_key: str, X_train_norm, y_train, X_test_norm, y_test):
    params = LINEAR_DEFAULTS | DATASETS[dataset_key].get("linear_params", {})
    model = linear_regression(
        learning_rate=params.get("learning_rate", LINEAR_DEFAULTS["learning_rate"]),
        num_iter=int(params.get("num_iter", LINEAR_DEFAULTS["num_iter"])),
    )
    model.fit(X_train_norm, y_train)

    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)

    train_metrics, yt_tr, yp_tr = _compute_metrics(y_train, y_train_pred, "train")
    test_metrics, yt_te, yp_te = _compute_metrics(y_test, y_test_pred, "test")

    return train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, {}, model


def train_logistic_model(dataset_key: str, X_train_norm, y_train, X_test_norm, y_test):
    params = LOGISTIC_DEFAULTS | DATASETS[dataset_key].get("logistic_params", {})
    n_classes = len(np.unique(y_train))
    
    # Select appropriate model
    if n_classes > 2:
        from regression_models.regression_models import Multinomial_Logistic_Regression
        model = Multinomial_Logistic_Regression(
            learning_rate=params.get("learning_rate", 0.1),
            num_iter=int(params.get("num_iter", 2000))
        )
        is_binary = False
    else:
        model = Logistic_Regression(
            learning_rate=params.get("learning_rate", LOGISTIC_DEFAULTS["learning_rate"]),
            num_iter=int(params.get("num_iter", LOGISTIC_DEFAULTS["num_iter"]))
        )
        is_binary = True
    
    # Train model
    model.fit(X_train_norm, y_train)
    
    # Get predictions
    y_train_pred = model.predict(X_train_norm)
    y_test_pred = model.predict(X_test_norm)
    y_train_proba = model.predict_proba(X_train_norm)
    y_test_proba = model.predict_proba(X_test_norm)
    
    from metrics.metrics import confusion_matrix
    
    train_cm = confusion_matrix(y_train, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    
    # Binary classification metrics
    if is_binary:
        from metrics.metrics import classification_report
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
    
    # Multi-class metrics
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


def main() -> None:
    while True:
        dataset_key = prompt_dataset_choice()
        if dataset_key is None:
            print("Exiting.")
            break

        print(f"\nLoading dataset: {DATASETS[dataset_key]['display']}")
        df, target_col = prepare_dataframe(dataset_key)

        # Add initial data visualizations
        print("\nGenerating initial data visualizations...")
        create_initial_visualizations(df, target_col, max_features=8)

        model_choice = prompt_model_choice(dataset_key, df[target_col])
        print(f"Selected model: {model_choice.title()} regression")

        corr_m, corr_to_target = corr_report(
            df,
            target_col=target_col,
            method="pearson",
            top=12,
            figsize=(8, 6),
            title="Correlation Matrix",
        )

        threshold = prompt_threshold(corr_to_target)
        to_drop = corr_to_target[corr_to_target.abs() < threshold].index.tolist()

        df_filtered = df.drop(columns=to_drop)
        if df_filtered.shape[1] <= 1:
            print("Threshold removed all predictive features; using full feature set instead.")
            df_filtered = df

        X_train, y_train, X_test, y_test = split_dataset(df_filtered, target_col)
        X_train_norm, X_test_norm, _, _ = normalize_features(X_train, X_test)

        print(f"X_train shape: {X_train_norm.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"X_test shape: {X_test_norm.shape}")
        print(f"y_test shape: {y_test.shape}")

        trainer = train_linear_model if model_choice == "linear" else train_logistic_model
        (
            train_metrics,
            test_metrics,
            yt_tr,
            yp_tr,
            yt_te,
            yp_te,
            extras,
            model,
        ) = trainer(dataset_key, X_train_norm, y_train, X_test_norm, y_test)

        display_metrics(train_metrics, test_metrics)

        # Create appropriate plots based on model type
        if model_choice == "linear":
            train_residuals = yt_tr - yp_tr
            test_residuals = yt_te - yp_te
            create_residual_plots(
                y_train_pred=yp_tr,
                train_residuals=train_residuals,
                y_test_pred=yp_te,
                test_residuals=test_residuals,
            )
        else:  # logistic
            n_classes = len(np.unique(yt_tr))
            
            if n_classes == 2:
                # Binary classification plots
                create_classification_plots(
                    y_train_true=yt_tr,
                    y_train_pred=yp_tr,
                    y_train_proba=extras['y_train_proba'],
                    y_test_true=yt_te,
                    y_test_pred=yp_te,
                    y_test_proba=extras['y_test_proba']
                )
                # Feature effect plots work for both binary and multi-class
                feature_names = df_filtered.drop(columns=[target_col]).columns.tolist()
                print("\nGenerating feature effect plots...")
                create_effect_plots(model, X_train_norm, feature_names, top_n=6)
            else:
                # Multi-class classification plots
                create_multiclass_plots(
                    y_train_true=yt_tr,
                    y_train_pred=yp_tr,
                    y_train_proba=extras['y_train_proba'],
                    y_test_true=yt_te,
                    y_test_pred=yp_te,
                    y_test_proba=extras['y_test_proba'],
                    n_classes=n_classes
                )

        if not prompt_continue():
            print("Exiting.")
            break


if __name__ == "__main__":
    main()
