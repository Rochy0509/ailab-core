import numpy as np
from collections import Counter

class KNN:
    def __init__(self, k=3, p=2, batch_size=100):
        # k: number of neighbors, p: Minkowski power, batch_size: for memory efficiency
        self.k = k
        self.p = p
        self.batch_size = batch_size
        self.X_train = None
        self.y_train = None
        self.classes_ = None
    
    @staticmethod
    def _minkowski_distance(X1, X2, p):
        # X1: (m1, n), X2: (m2, n) -> distances: (m1, m2)
        if p == np.inf:
            return np.max(np.abs(X1[:, np.newaxis, :] - X2[np.newaxis, :, :]), axis=2)
        else:
            diff = np.abs(X1[:, np.newaxis, :] - X2[np.newaxis, :, :])
            return np.power(np.sum(np.power(diff, p), axis=2), 1/p)
    
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        self.classes_ = np.unique(self.y_train)
        return self
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        m = X.shape[0]
        n_classes = len(self.classes_)
        probs = np.zeros((m, n_classes))
        
        # Process in batches to avoid memory issues
        for start_idx in range(0, m, self.batch_size):
            end_idx = min(start_idx + self.batch_size, m)
            X_batch = X[start_idx:end_idx]
            
            distances = self._minkowski_distance(X_batch, self.X_train, self.p)
            k_indices = np.argsort(distances, axis=1)[:, :self.k]
            
            for i, indices in enumerate(k_indices):
                k_nearest_labels = self.y_train[indices]
                for j, cls in enumerate(self.classes_):
                    probs[start_idx + i, j] = np.sum(k_nearest_labels == cls) / self.k
        
        return probs
    
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        m = X.shape[0]
        predictions = np.zeros(m, dtype=int)
        
        # Process in batches to avoid memory issues
        for start_idx in range(0, m, self.batch_size):
            end_idx = min(start_idx + self.batch_size, m)
            X_batch = X[start_idx:end_idx]
            
            distances = self._minkowski_distance(X_batch, self.X_train, self.p)
            k_indices = np.argsort(distances, axis=1)[:, :self.k]
            
            for i, indices in enumerate(k_indices):
                k_nearest_labels = self.y_train[indices]
                predictions[start_idx + i] = Counter(k_nearest_labels).most_common(1)[0][0]
        
        return predictions


class Weighted_KNN:
    def __init__(self, k=3, p=2, batch_size=100):
        self.k = k
        self.p = p
        self.batch_size = batch_size
        self.X_train = None
        self.y_train = None
        self.classes_ = None
    
    @staticmethod
    def _minkowski_distance(X1, X2, p):
        if p == np.inf:
            return np.max(np.abs(X1[:, np.newaxis, :] - X2[np.newaxis, :, :]), axis=2)
        else:
            diff = np.abs(X1[:, np.newaxis, :] - X2[np.newaxis, :, :])
            return np.power(np.sum(np.power(diff, p), axis=2), 1/p)
    
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        self.classes_ = np.unique(self.y_train)
        return self
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        m = X.shape[0]
        n_classes = len(self.classes_)
        probs = np.zeros((m, n_classes))
        
        # Process in batches
        for start_idx in range(0, m, self.batch_size):
            end_idx = min(start_idx + self.batch_size, m)
            X_batch = X[start_idx:end_idx]
            
            distances = self._minkowski_distance(X_batch, self.X_train, self.p)
            k_indices = np.argsort(distances, axis=1)[:, :self.k]
            k_distances = np.take_along_axis(distances, k_indices, axis=1)
            
            weights = 1.0 / (k_distances + 1e-8)
            
            for i, indices in enumerate(k_indices):
                k_nearest_labels = self.y_train[indices]
                for j, cls in enumerate(self.classes_):
                    mask = (k_nearest_labels == cls)
                    probs[start_idx + i, j] = np.sum(weights[i][mask])
            
            # Normalize
            batch_probs = probs[start_idx:end_idx]
            probs[start_idx:end_idx] = batch_probs / batch_probs.sum(axis=1, keepdims=True)
        
        return probs
    
    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]