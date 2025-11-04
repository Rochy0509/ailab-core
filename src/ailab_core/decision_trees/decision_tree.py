import numpy as np
import pandas as pd


def entropy(col):
    counts = np.unique(col, return_counts=True)
    N = float(col.shape[0])
    ent = 0.0
    for ix in counts[1]:
        p = ix / N
        if p > 0:
            ent += (-1.0 * p * np.log2(p))
    return ent


def divide_data(x_data, fkey, fval):
    mask = x_data[fkey] > fval
    x_right = x_data[mask].reset_index(drop=True)
    x_left = x_data[~mask].reset_index(drop=True)
    return x_left, x_right


def info_gain(x_data, fkey, fval, target_col):
    left, right = divide_data(x_data, fkey, fval)
    l = float(left.shape[0]) / x_data.shape[0]
    r = float(right.shape[0]) / x_data.shape[0]

    if left.shape[0] == 0 or right.shape[0] == 0:
        return -1000
    
    i_gain = entropy(x_data[target_col]) - (
        l * entropy(left[target_col]) + r * entropy(right[target_col])
    )
    return i_gain


class Decision_Tree:
    
    def __init__(self, max_depth=5, min_samples_split=2, depth=0):
        self.left = None
        self.right = None
        self.fkey = None
        self.fval = None
        self.max_depth = max_depth
        self.depth = depth
        self.target = None
        self.min_samples_split = min_samples_split
        self.n_classes = None
        self.class_distribution = None
        self.feature_names_ = None
        
    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            features = X.columns.tolist()
            self.feature_names_ = features
            data = X.copy()
            data['__target__'] = y.values if isinstance(y, pd.Series) else y
        else:
            features = [f"feature_{i}" for i in range(X.shape[1])]
            self.feature_names_ = features
            data = pd.DataFrame(X, columns=features)
            data['__target__'] = y
        
        self.n_classes = len(np.unique(data['__target__']))
        self._train(data, features, '__target__')
        
    def _train(self, X_train, features, target_col):
        info_gains = []
        for feature in features:
            i_gain = info_gain(X_train, feature, X_train[feature].mean(), target_col)
            info_gains.append(i_gain)
        
        self.fkey = features[np.argmax(info_gains)]
        self.fval = X_train[self.fkey].mean()
        
        data_left, data_right = divide_data(X_train, self.fkey, self.fval)
        
        target_values = X_train[target_col].values
        unique, counts = np.unique(target_values, return_counts=True)
        self.target = unique[np.argmax(counts)]
        self.class_distribution = dict(zip(unique, counts / len(target_values)))
        
        if data_left.shape[0] < self.min_samples_split or data_right.shape[0] < self.min_samples_split:
            return
        
        if data_left.shape[0] == 0 or data_right.shape[0] == 0:
            return
        
        if self.depth >= self.max_depth:
            return
        
        self.left = Decision_Tree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            depth=self.depth + 1
        )
        self.left.n_classes = self.n_classes
        self.left.feature_names_ = self.feature_names_
        self.left._train(data_left, features, target_col)
        
        self.right = Decision_Tree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            depth=self.depth + 1
        )
        self.right.n_classes = self.n_classes
        self.right.feature_names_ = self.feature_names_
        self.right._train(data_right, features, target_col)
        
    def _predict_single(self, test):
        if test[self.fkey] > self.fval:
            if self.right is None:
                return self.target
            return self.right._predict_single(test)
        else:
            if self.left is None:
                return self.target
            return self.left._predict_single(test)
    
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            predictions = []
            for idx in range(X.shape[0]):
                pred = self._predict_single(X.iloc[idx])
                predictions.append(pred)
            return np.array(predictions)
        else:
            X_df = pd.DataFrame(X, columns=self.feature_names_)
            predictions = []
            for idx in range(X_df.shape[0]):
                pred = self._predict_single(X_df.iloc[idx])
                predictions.append(pred)
            return np.array(predictions)
    
    def predict_proba(self, X):
        if self.n_classes is None:
            raise ValueError("Model must be fitted before calling predict_proba")
        
        if isinstance(X, pd.DataFrame):
            probas = []
            for idx in range(X.shape[0]):
                node = self._get_leaf_node(X.iloc[idx])
                if node.class_distribution:
                    proba = [node.class_distribution.get(c, 0.0) for c in range(self.n_classes)]
                else:
                    proba = [1.0 if c == node.target else 0.0 for c in range(self.n_classes)]
                probas.append(proba)
            return np.array(probas)
        else:
            X_df = pd.DataFrame(X, columns=self.feature_names_)
            probas = []
            for idx in range(X_df.shape[0]):
                node = self._get_leaf_node(X_df.iloc[idx])
                if node.class_distribution:
                    proba = [node.class_distribution.get(c, 0.0) for c in range(self.n_classes)]
                else:
                    proba = [1.0 if c == node.target else 0.0 for c in range(self.n_classes)]
                probas.append(proba)
            return np.array(probas)
    
    def _get_leaf_node(self, test):
        if test[self.fkey] > self.fval:
            if self.right is None:
                return self
            return self.right._get_leaf_node(test)
        else:
            if self.left is None:
                return self
            return self.left._get_leaf_node(test)
    
    def score(self, X, y):
        predictions = self.predict(X)
        y_true = y.values if isinstance(y, pd.Series) else y
        accuracy = np.mean(predictions == y_true)
        return accuracy