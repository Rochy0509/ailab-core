from typing import Dict, Tuple
from utils.load_config import load_config

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype, is_object_dtype

from preprocessing.preprocess import (load_datasets,
                                       clean_dataset, 
                                       arrange_target, 
                                       split_dataset, 
                                       normalize_features)
from utils.utils import (
    corr_report, 
    create_residual_plots, 
    display_metrics, 
    create_initial_visualizations, 
    create_classification_plots, 
    create_effect_plots,
    create_multiclass_plots, 
    visualize_decision_tree,
    visualize_naive_bayes_distributions,
    visualize_knn_neighbors
)
from utils.train_module import (train_linear_model, 
                                train_logistic_model, 
                                train_decision_tree_model,
                                train_knn_model,
                                train_naive_bayes_model)
DATASETS, LINEAR_DEFAULTS, LOGISTIC_DEFAULTS, DEFAULT_THRESHOLD = load_config()

TREE_DEFAULTS = {
    "max_depth": 5,
    "min_samples_split": 2,
    
}

KNN_DEFAULTS = {
    "k": 5,
    "p": 1,
    "batch_size": 100,
}

NB_DEFAULTS = {
    "var_smoothing": 1e-9,
}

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


def prompt_model_choice(dataset_key: str, target_series: pd.Series) -> str:
    config = DATASETS[dataset_key]
    unique_values = pd.unique(target_series)
    is_binary = len(unique_values) == 2
    n_classes = len(unique_values)

    options = ["linear", "logistic", "decision_tree", "knn", "naive_bayes"]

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
        elif opt == "decision_tree":
            note = " - tree-based classification"
        else:
            note = ""
        print(f"  [{idx}] {opt.replace('_', ' ').title()}{suffix}{note}")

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

        if choice is not None:
            return choice

        print("Invalid selection. Try again.")


def main() -> None:
    while True:
        dataset_key = prompt_dataset_choice()
        if dataset_key is None:
            print("Exiting.")
            break

        print(f"\nLoading dataset: {DATASETS[dataset_key]['display']}")
        df, target_col = prepare_dataframe(dataset_key)

        print("\nGenerating initial data visualizations...")
        create_initial_visualizations(df, target_col, max_features=8)

        model_choice = prompt_model_choice(dataset_key, df[target_col])
        print(f"Selected model: {model_choice.replace('_', ' ').title()}")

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

        # Get parameters and call appropriate training function
        if model_choice == "linear":
            params = LINEAR_DEFAULTS | DATASETS[dataset_key].get("linear_params", {})
            (train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model) = \
                train_linear_model(X_train_norm, y_train, X_test_norm, y_test, params)
                
        elif model_choice == "logistic":
            params = LOGISTIC_DEFAULTS | DATASETS[dataset_key].get("logistic_params", {})
            (train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model) = \
                train_logistic_model(X_train_norm, y_train, X_test_norm, y_test, params)
                
        elif model_choice == "knn":
            params = KNN_DEFAULTS | DATASETS[dataset_key].get("knn_params", {})
            (train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model) = \
                train_knn_model(X_train_norm, y_train, X_test_norm, y_test, params)
                
        elif model_choice == "naive_bayes":
            params = NB_DEFAULTS | DATASETS[dataset_key].get("nb_params", {})
            (train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model) = \
                train_naive_bayes_model(X_train_norm, y_train, X_test_norm, y_test, params)
                
        else:  # decision_tree
            params = TREE_DEFAULTS | DATASETS[dataset_key].get("tree_params", {})
            (train_metrics, test_metrics, yt_tr, yp_tr, yt_te, yp_te, extras, model) = \
                train_decision_tree_model(X_train_norm, y_train, X_test_norm, y_test, params)

        display_metrics(train_metrics, test_metrics)

        # Visualizations based on model type
        if model_choice == "linear":
            train_residuals = yt_tr - yp_tr
            test_residuals = yt_te - yp_te
            create_residual_plots(
                y_train_pred=yp_tr,
                train_residuals=train_residuals,
                y_test_pred=yp_te,
                test_residuals=test_residuals,
            )
            
        elif model_choice == "decision_tree":
            feature_names = df_filtered.drop(columns=[target_col]).columns.tolist()
            print("\nGenerating decision tree visualization...")
            visualize_decision_tree(model, feature_names, max_depth=5)
            
            n_classes = len(np.unique(yt_tr))
            if n_classes == 2:
                create_classification_plots(
                    y_train_true=yt_tr,
                    y_train_pred=yp_tr,
                    y_train_proba=extras['y_train_proba'],
                    y_test_true=yt_te,
                    y_test_pred=yp_te,
                    y_test_proba=extras['y_test_proba']
                )
            else:
                create_multiclass_plots(
                    y_train_true=yt_tr,
                    y_train_pred=yp_tr,
                    y_train_proba=extras['y_train_proba'],
                    y_test_true=yt_te,
                    y_test_pred=yp_te,
                    y_test_proba=extras['y_test_proba'],
                    n_classes=n_classes
                )
        
        elif model_choice in ["logistic", "knn", "naive_bayes"]:
            n_classes = len(np.unique(yt_tr))
            
            if n_classes == 2:
                create_classification_plots(
                    y_train_true=yt_tr,
                    y_train_pred=yp_tr,
                    y_train_proba=extras['y_train_proba'],
                    y_test_true=yt_te,
                    y_test_pred=yp_te,
                    y_test_proba=extras['y_test_proba']
                )
                
                # Model-specific visualizations
                if model_choice == "logistic":
                    feature_names = df_filtered.drop(columns=[target_col]).columns.tolist()
                    print("\nGenerating feature effect plots...")
                    create_effect_plots(model, X_train_norm, feature_names, top_n=6)
                    
                elif model_choice == "knn":
                    print("\nGenerating KNN-specific visualizations...")
                    feature_names = df_filtered.drop(columns=[target_col]).columns.tolist()
                    visualize_knn_neighbors(model, X_test_norm, y_test, sample_idx=0,
                                        feature_indices=(0, 1), feature_names=feature_names)
                    
                elif model_choice == "naive_bayes":
                    feature_names = df_filtered.drop(columns=[target_col]).columns.tolist()
                    print("\nGenerating Naive Bayes feature distributions...")
                    visualize_naive_bayes_distributions(model, X_train_norm, y_train, 
                                                    feature_names, max_features=6)
            else:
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