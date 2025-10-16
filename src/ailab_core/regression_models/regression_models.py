import numpy as np

class linear_regression:
    def __init__(self, learning_rate, num_iter):
        self.learning_rate = learning_rate
        self.num_iter = num_iter
        self.w = None
        self.b = None

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train, dtype=float).reshape(-1, 1)  # (m,1)
        m, n = X.shape

        w = np.zeros((n, 1))
        b = 0.0

        for _ in range(self.num_iter):
            y_pred = X.dot(w) + b          # (m,1)
            err = y - y_pred               # (m,1)

            dw = -(2/m) * X.T.dot(err)     # (n,1)
            db = -(2/m) * err.sum()        # scalar

            w -= self.learning_rate * dw
            b -= self.learning_rate * db

        self.w, self.b = w, b
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return (X.dot(self.w) + self.b).ravel()  # 1-D for external use

class Logistic_Regression:
    def __init__(self, learning_rate=1e-2, num_iter=2000):
        self.lr = learning_rate
        self.num_iter = num_iter
        self.w = None
        self.b = None

    @staticmethod
    def _sigmoid(z):
        # numerically safe sigmoid
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        m, n = X.shape
        w = np.zeros((n, 1)); b = 0.0
        for _ in range(self.num_iter):
            p = self._sigmoid(X @ w + b)          # (m,1)
            err = p - y                           # (m,1)
            w -= self.lr * (X.T @ err) / m        # (n,1)
            b -= self.lr * err.sum() / m
        self.w, self.b = w, b
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.w + self.b).ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
    
class Multinomial_Logistic_Regression:
    def __init__(self, learning_rate=0.1, num_iter=1000):
        self.lr = learning_rate
        self.num_iter = num_iter
        self.W = None  
        self.b = None  
        
    @staticmethod
    def _softmax(z):
        # Numerically stable softmax
        z_max = np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z - z_max)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        m, n = X.shape
        
        # Get number of classes
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        
        # One-hot encode y
        y_onehot = np.zeros((m, k))
        y_onehot[np.arange(m), y] = 1
        
        # Initialize parameters
        self.W = np.zeros((n, k))
        self.b = np.zeros(k)
        
        # Gradient descent
        for _ in range(self.num_iter):
            # Forward pass
            z = X @ self.W + self.b  # (m, k)
            probs = self._softmax(z)  # (m, k)
            
            # Compute gradients
            error = probs - y_onehot  # (m, k)
            dW = (X.T @ error) / m    # (n, k)
            db = np.sum(error, axis=0) / m  # (k,)
            
            # Update parameters
            self.W -= self.lr * dW
            self.b -= self.lr * db
            
        return self
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        z = X @ self.W + self.b
        return self._softmax(z)
    
    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)