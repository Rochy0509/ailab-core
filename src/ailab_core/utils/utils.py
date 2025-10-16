import matplotlib.pyplot as plt
from pandas.plotting import table
import textwrap
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from metrics.metrics import confusion_matrix


def visualizer(df):
    n_cols = len(df.columns)
    figsize = (max(10, n_cols * 0.8), max(6, 4 * 1.2))
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('tight')
    ax.axis('off')
    
    tb = table(ax, df.head(), loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1.2, 1.2)
    
    # Wrap long column names
    for i, col_name in enumerate(df.columns):
        if len(str(col_name)) > 15:
            tb[(0, i)].get_text().set_text(textwrap.fill(str(col_name), width=8))
    
    plt.title("Dataset Visualization", fontsize=12, fontweight='bold', pad=20)
    fig.text(0.5, 0.02, f'Shape: {df.shape} | First {len(df.head())} rows',
             ha='center', fontsize=10, style='italic')
    plt.tight_layout()
    plt.show()


def one_hot_encoder(dataframe, feature_to_encode):
    return pd.concat([dataframe, pd.get_dummies(dataframe[[feature_to_encode]])], axis=1).drop(feature_to_encode, axis=1)


def display_metrics(train_metrics, test_metrics):
    # Check metric type
    if "train_mse" in train_metrics:
        # Regression metrics
        metrics_data = {
            "Training": [train_metrics["train_mse"], train_metrics["train_rmse"], 
                        train_metrics["train_r2"], train_metrics.get("train_samples", 0)],
            "Test": [test_metrics["test_mse"], test_metrics["test_rmse"],
                    test_metrics["test_r2"], test_metrics.get("test_samples", 0)]
        }
        df = pd.DataFrame(metrics_data, index=["MSE", "RMSE", "R²", "Samples"])
        df.iloc[:-1] = df.iloc[:-1].round(4)
        
    elif "train_macro_f1" in train_metrics:
        # Multi-class classification metrics
        metrics_data = {
            "Training": [
                train_metrics["train_accuracy"],
                train_metrics["train_macro_precision"],
                train_metrics["train_macro_recall"],
                train_metrics["train_macro_f1"],
                train_metrics["train_samples"]
            ],
            "Test": [
                test_metrics["test_accuracy"],
                test_metrics["test_macro_precision"],
                test_metrics["test_macro_recall"],
                test_metrics["test_macro_f1"],
                test_metrics["test_samples"]
            ]
        }
        df = pd.DataFrame(metrics_data, index=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Samples"])
        df.iloc[:-1] = df.iloc[:-1].round(4)
        
    else:
        # Binary classification metrics
        metric_keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                      ("specificity", "Specificity"), ("f1_score", "F1 Score"), ("auc_roc", "AUC-ROC")]
        
        metrics_data = {"Training": [], "Test": []}
        labels = []
        
        for key, label in metric_keys:
            if f"train_{key}" in train_metrics:
                metrics_data["Training"].append(train_metrics[f"train_{key}"])
                metrics_data["Test"].append(test_metrics[f"test_{key}"])
                labels.append(label)
        
        metrics_data["Training"].append(train_metrics.get("train_samples", 0))
        metrics_data["Test"].append(test_metrics.get("test_samples", 0))
        labels.append("Samples")
        
        df = pd.DataFrame(metrics_data, index=labels)
        df.iloc[:-1] = df.iloc[:-1].round(4)
    
    print("\n" + "="*40)
    print("MODEL PERFORMANCE METRICS")
    print("="*40)
    print(df.to_string())
    print("="*40 + "\n")

def create_residual_plots(y_train_pred, train_residuals, y_test_pred, test_residuals,
                         target_name="Target", figsize=(12, 10), bins=30):
    
    y_train_pred, y_test_pred = np.ravel(y_train_pred), np.ravel(y_test_pred)
    train_residuals, test_residuals = np.ravel(train_residuals), np.ravel(test_residuals)
    all_residuals = np.concatenate([train_residuals, test_residuals])
    all_residuals = all_residuals[np.isfinite(all_residuals)]
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f"Residual Analysis for {target_name}", fontsize=16)
    
    # Residuals vs Fitted
    axes[0, 0].scatter(y_train_pred, train_residuals, alpha=0.5, label="Training", s=10)
    axes[0, 0].scatter(y_test_pred, test_residuals, alpha=0.5, label="Test", s=10)
    axes[0, 0].axhline(0, color='red', linestyle='--', linewidth=1)
    axes[0, 0].set(xlabel=f"Predicted {target_name}", ylabel="Residuals", title="Residuals vs Fitted")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Q-Q Plot
    if all_residuals.size:
        stats.probplot(all_residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Q-Q Plot')
    axes[0, 1].grid(alpha=0.3)
    
    # Distribution of Residuals
    axes[1, 0].hist(train_residuals, bins=bins, alpha=0.5, label="Training", density=True)
    axes[1, 0].hist(test_residuals, bins=bins, alpha=0.5, label="Test", density=True)
    
    if all_residuals.size and (std := np.std(all_residuals)) > 0:
        mean = np.mean(all_residuals)
        x = np.linspace(mean - 4*std, mean + 4*std, 200)
        axes[1, 0].plot(x, stats.norm.pdf(x, mean, std), 'r-', lw=2, label='Normal')
    
    axes[1, 0].set(xlabel="Residuals", ylabel='Density', title='Distribution of Residuals')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Scale-Location Plot
    tr_std, te_std = np.std(train_residuals) or 1.0, np.std(test_residuals) or 1.0
    axes[1, 1].scatter(y_train_pred, np.sqrt(np.abs(train_residuals / tr_std)), 
                      alpha=0.5, label="Training", s=10)
    axes[1, 1].scatter(y_test_pred, np.sqrt(np.abs(test_residuals / te_std)), 
                      alpha=0.5, label="Test", s=10)
    axes[1, 1].set(xlabel=f"Predicted {target_name}", ylabel='√|Std Residuals|', 
                   title='Scale-Location Plot')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def corr_report(data_df, target_col=None, method="pearson", top=None, 
               figsize=(8, 6), title=None, annot=True, print_series=True):
    
    target_col = target_col or data_df.columns[-1]
    corr_m = data_df.corr(method=method, numeric_only=True)
    corr_target = corr_m[target_col].drop(labels=[target_col])
    
    if print_series:
        print(corr_target.abs().sort_values(ascending=False))
    
    # Limit to top features if requested
    if top:
        top_feats = corr_target.abs().nlargest(top).index.tolist()
        cols = top_feats + [target_col]
        corr_plot = corr_m.loc[cols, cols]
    else:
        corr_plot = corr_m
    
    # Plot heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(corr_plot, annot=annot, cmap='coolwarm', center=0, fmt='.2f',
               square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title(title or f'Correlation Matrix ({method.title()})', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    return corr_m, corr_target


def create_classification_plots(y_train_true, y_train_pred, y_train_proba,
                               y_test_true, y_test_pred, y_test_proba,
                               figsize=(14, 10)):

    
    y_train_true = np.asarray(y_train_true)
    y_test_true = np.asarray(y_test_true)
    y_train_pred = np.asarray(y_train_pred)
    y_test_pred = np.asarray(y_test_pred)
    y_train_proba = np.asarray(y_train_proba)
    y_test_proba = np.asarray(y_test_proba)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle("Classification Analysis", fontsize=16)
    
    # Confusion matrices
    train_cm = confusion_matrix(y_train_true, y_train_pred)
    test_cm = confusion_matrix(y_test_true, y_test_pred)
    
    sns.heatmap(train_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], 
                cbar_kws={"shrink": 0.8})
    axes[0, 0].set(xlabel='Predicted', ylabel='Actual', title='Training Confusion Matrix')
    
    sns.heatmap(test_cm, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1],
                cbar_kws={"shrink": 0.8})
    axes[0, 1].set(xlabel='Predicted', ylabel='Actual', title='Test Confusion Matrix')
    
    # ROC Curve
    def compute_roc(y_true, y_proba):
        desc_idx = np.argsort(y_proba)[::-1]
        y_sorted = y_true[desc_idx]
        tps = np.concatenate([[0], np.cumsum(y_sorted)])
        fps = np.concatenate([[0], np.cumsum(1 - y_sorted)])
        tpr = tps / (tps[-1] or 1)
        fpr = fps / (fps[-1] or 1)
        return fpr, tpr
    
    train_fpr, train_tpr = compute_roc(y_train_true, y_train_proba)
    test_fpr, test_tpr = compute_roc(y_test_true, y_test_proba)
    train_auc = np.trapz(train_tpr, train_fpr)
    test_auc = np.trapz(test_tpr, test_fpr)
    
    axes[1, 0].plot(train_fpr, train_tpr, label=f'Train (AUC={train_auc:.3f})', linewidth=2)
    axes[1, 0].plot(test_fpr, test_tpr,'--',label=f'Test (AUC={test_auc:.3f})', linewidth=2)
    axes[1, 0].plot([0, 1], [0, 1], 'r--', label='Random', linewidth=1)
    axes[1, 0].set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Probability distribution
    axes[1, 1].hist(y_train_proba[y_train_true == 0], bins=30, alpha=0.5, 
                    label='Train Class 0', color='blue', density=True)
    axes[1, 1].hist(y_train_proba[y_train_true == 1], bins=30, alpha=0.5, 
                    label='Train Class 1', color='red', density=True)
    axes[1, 1].hist(y_test_proba[y_test_true == 0], bins=30, alpha=0.3, 
                    label='Test Class 0', color='cyan', density=True)
    axes[1, 1].hist(y_test_proba[y_test_true == 1], bins=30, alpha=0.3, 
                    label='Test Class 1', color='orange', density=True)
    axes[1, 1].axvline(0.5, color='black', linestyle='--', linewidth=1, label='Threshold')
    axes[1, 1].set(xlabel='Predicted Probability', ylabel='Density', 
                   title='Probability Distribution')
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def create_effect_plots(model, X_train, feature_names, top_n=6, figsize=(15, 10), n_points=50):
    X_arr = np.asarray(X_train)
    n_features = X_arr.shape[1]
    X_mean = X_arr.mean(axis=0)
    
    # Calculate feature importance by prediction variance
    importances = []
    for i in range(n_features):
        feature_range = np.linspace(X_arr[:, i].min(), X_arr[:, i].max(), n_points)
        X_temp = np.tile(X_mean, (n_points, 1))
        X_temp[:, i] = feature_range
        
        preds = model.predict_proba(X_temp) if hasattr(model, 'predict_proba') else model.predict(X_temp)
        importances.append(np.var(preds))
    
    # Plot top N features
    top_indices = np.argsort(importances)[-top_n:][::-1]
    n_cols = 3
    n_rows = (top_n + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_1d(axes).flatten()
    
    for idx, feat_idx in enumerate(top_indices):
        feature_range = np.linspace(X_arr[:, feat_idx].min(), X_arr[:, feat_idx].max(), n_points)
        X_temp = np.tile(X_mean, (n_points, 1))
        X_temp[:, feat_idx] = feature_range
        
        preds = model.predict_proba(X_temp) if hasattr(model, 'predict_proba') else model.predict(X_temp)
        ylabel = 'Predicted Probability' if hasattr(model, 'predict_proba') else 'Predicted Value'
        
        axes[idx].plot(feature_range, preds, linewidth=2, color='steelblue')
        axes[idx].fill_between(feature_range, preds, alpha=0.3, color='steelblue')
        axes[idx].set(xlabel=feature_names[feat_idx], ylabel=ylabel,
                     title=f'{feature_names[feat_idx]}\n(Importance: {importances[feat_idx]:.4f})')
        axes[idx].grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(top_n, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Feature Effect Plots (Top by Variance)', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.show()


def create_initial_visualizations(df, target_col, figsize=(16, 12), max_features=8):
    y = df[target_col].values
    numeric_features = df.drop(columns=target_col).select_dtypes(include=[np.number]).columns[:max_features]
    
    n_features = len(numeric_features)
    n_cols = 3
    n_rows = ((n_features + 1) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    # Target distribution
    unique, counts = np.unique(y, return_counts=True)
    colors = ['steelblue', 'coral'] if len(unique) == 2 else sns.color_palette("husl", len(unique))
    
    axes[0].bar(unique, counts, color=colors)
    axes[0].set(xlabel=target_col, ylabel='Count', title=f'Target: {target_col}')
    axes[0].set_xticks(unique)
    
    # Add count labels
    for u, c in zip(unique, counts):
        axes[0].text(u, c, f'{c}\n({c/counts.sum()*100:.1f}%)', ha='center', va='bottom')
    
    # Feature distributions by class
    for idx, feature in enumerate(numeric_features):
        ax = axes[idx + 1]
        
        if len(unique) == 2:
            # Binary: overlapping histograms
            for class_val in unique:
                data = df[df[target_col] == class_val][feature].values
                ax.hist(data, bins=30, alpha=0.6, label=f'Class {int(class_val)}', density=True)
            ax.legend()
            ylabel = 'Density'
        else:
            # Multi-class: box plots
            data_by_class = [df[df[target_col] == c][feature].values for c in unique]
            ax.boxplot(data_by_class, labels=[f'C{int(c)}' for c in unique])
            ylabel = 'Value'
        
        ax.set(xlabel=feature, ylabel=ylabel, title=f'{feature} by {target_col}')
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features + 1, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Initial Data Exploration', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.show()


#multinomial plots

def create_multiclass_plots(y_train_true, y_train_pred, y_train_proba,
                           y_test_true, y_test_pred, y_test_proba,
                           n_classes=None, figsize=(16, 12)):
    
    y_train_true = np.asarray(y_train_true)
    y_test_true = np.asarray(y_test_true)
    y_train_pred = np.asarray(y_train_pred)
    y_test_pred = np.asarray(y_test_pred)
    
    if n_classes is None:
        n_classes = int(max(y_train_true.max(), y_test_true.max()) + 1)
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Confusion Matrix (Training)
    ax1 = fig.add_subplot(gs[0, 0])
    train_cm = confusion_matrix(y_train_true, y_train_pred)
    sns.heatmap(train_cm, annot=False, cmap='Blues', ax=ax1, cbar_kws={"shrink": 0.8})
    ax1.set(xlabel='Predicted Class', ylabel='Actual Class', title='Training Confusion Matrix')
    
    # 2. Confusion Matrix (Test)
    ax2 = fig.add_subplot(gs[0, 1])
    test_cm = confusion_matrix(y_test_true, y_test_pred)
    sns.heatmap(test_cm, annot=False, cmap='Greens', ax=ax2, cbar_kws={"shrink": 0.8})
    ax2.set(xlabel='Predicted Class', ylabel='Actual Class', title='Test Confusion Matrix')
    
    # 3. Top-K Accuracy
    ax3 = fig.add_subplot(gs[1, 0])
    k_values = [1, 3, 5, 10, 15, 20]
    train_accs, test_accs = [], []
    
    for k in k_values:
        # Get top-k predictions
        train_topk = np.argsort(y_train_proba, axis=1)[:, -k:]
        test_topk = np.argsort(y_test_proba, axis=1)[:, -k:]
        
        # Check if true label is in top-k
        train_correct = np.array([y_train_true[i] in train_topk[i] for i in range(len(y_train_true))])
        test_correct = np.array([y_test_true[i] in test_topk[i] for i in range(len(y_test_true))])
        
        train_accs.append(np.mean(train_correct) * 100)
        test_accs.append(np.mean(test_correct) * 100)
    
    ax3.plot(k_values, train_accs, marker='o', linewidth=2, label='Training')
    ax3.plot(k_values, test_accs, marker='s', linewidth=2, label='Test', linestyle='--')
    ax3.set(xlabel='K (number of guesses)', ylabel='Accuracy (%)', title='Top-K Accuracy')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Per-Class Accuracy
    ax4 = fig.add_subplot(gs[1, 1])
    test_class_acc = []
    for c in range(n_classes):
        mask = y_test_true == c
        if mask.sum() > 0:
            acc = np.mean(y_test_pred[mask] == c)
            test_class_acc.append(acc * 100)
        else:
            test_class_acc.append(0)
    
    ax4.bar(range(n_classes), test_class_acc, color='steelblue', alpha=0.7)
    ax4.axhline(np.mean(test_class_acc), color='red', linestyle='--', linewidth=2, label='Mean')
    ax4.set(xlabel='Class', ylabel='Accuracy (%)', title='Per-Class Accuracy (Test)')
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    # 5. Prediction Confidence Distribution
    ax5 = fig.add_subplot(gs[2, 0])
    train_max_probs = np.max(y_train_proba, axis=1)
    test_max_probs = np.max(y_test_proba, axis=1)
    
    ax5.hist(train_max_probs, bins=30, alpha=0.6, label='Training', density=True, color='blue')
    ax5.hist(test_max_probs, bins=30, alpha=0.6, label='Test', density=True, color='orange')
    ax5.axvline(np.mean(train_max_probs), color='blue', linestyle='--', linewidth=2)
    ax5.axvline(np.mean(test_max_probs), color='orange', linestyle='--', linewidth=2)
    ax5.set(xlabel='Maximum Predicted Probability', ylabel='Density', 
            title='Prediction Confidence Distribution')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Correct vs Incorrect Confidence
    ax6 = fig.add_subplot(gs[2, 1])
    test_correct_mask = y_test_true == y_test_pred
    correct_conf = test_max_probs[test_correct_mask]
    incorrect_conf = test_max_probs[~test_correct_mask]
    
    ax6.hist(correct_conf, bins=20, alpha=0.6, label=f'Correct ({len(correct_conf)})', 
             density=True, color='green')
    ax6.hist(incorrect_conf, bins=20, alpha=0.6, label=f'Incorrect ({len(incorrect_conf)})', 
             density=True, color='red')
    ax6.set(xlabel='Prediction Confidence', ylabel='Density',
            title='Confidence: Correct vs Incorrect Predictions')
    ax6.legend()
    ax6.grid(alpha=0.3)
    
    plt.suptitle('Multi-Class Classification Analysis', fontsize=16, y=0.995)
    plt.show()