import numpy as np

class Naive_Bayes:
    def __init__(self, var_smoothing=1e-9):
        # var_smoothing: smoothing parameter for variance
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_priors_ = None
        self.means_ = None
        self.vars_ = None
    
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        
        # Calculate class priors
        self.class_priors_ = np.zeros(n_classes)
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_ = np.zeros((n_classes, n_features))
        
        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_priors_[idx] = X_c.shape[0] / X.shape[0]
            self.means_[idx, :] = X_c.mean(axis=0)
            self.vars_[idx, :] = X_c.var(axis=0) + self.var_smoothing
        
        return self
    
    def _calculate_likelihood(self, X):
        # Gaussian probability density function
        likelihoods = []
        for idx in range(len(self.classes_)):
            prior = np.log(self.class_priors_[idx])
            likelihood = np.sum(np.log(self._pdf(idx, X)), axis=1)
            likelihoods.append(prior + likelihood)
        return np.array(likelihoods).T
    
    def _pdf(self, class_idx, X):
        # Gaussian PDF: (1/sqrt(2π*var)) * exp(-(x-mean)^2 / (2*var))
        mean = self.means_[class_idx]
        var = self.vars_[class_idx]
        numerator = np.exp(-((X - mean) ** 2) / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        log_probs = self._calculate_likelihood(X)
        
        # Convert log probabilities to probabilities using softmax
        max_log_probs = np.max(log_probs, axis=1, keepdims=True)
        exp_probs = np.exp(log_probs - max_log_probs)
        probs = exp_probs / np.sum(exp_probs, axis=1, keepdims=True)
        
        return probs
    
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        log_probs = self._calculate_likelihood(X)
        return self.classes_[np.argmax(log_probs, axis=1)]


class Categorical_Naive_Bayes:
    def __init__(self, alpha=1.0):
        # alpha: Laplace smoothing parameter
        self.alpha = alpha
        self.classes_ = None
        self.class_priors_ = None
        self.feature_probs_ = None
    
    def fit(self, X, y):
        X = np.asarray(X, dtype=int)
        y = np.asarray(y, dtype=int)
        
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        
        # Calculate class priors
        self.class_priors_ = np.zeros(n_classes)
        
        # Store feature probabilities for each class
        self.feature_probs_ = []
        
        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_priors_[idx] = X_c.shape[0] / X.shape[0]
            
            feature_probs_c = []
            for feature_idx in range(n_features):
                # Get unique values and counts for this feature
                values, counts = np.unique(X_c[:, feature_idx], return_counts=True)
                n_values = len(np.unique(X[:, feature_idx]))
                
                # Laplace smoothing
                probs = (counts + self.alpha) / (len(X_c) + self.alpha * n_values)
                feature_probs_c.append((values, probs))
            
            self.feature_probs_.append(feature_probs_c)
        
        return self
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=int)
        m = X.shape[0]
        n_classes = len(self.classes_)
        
        probs = np.zeros((m, n_classes))
        
        for i in range(m):
            for class_idx in range(n_classes):
                # Start with class prior
                prob = np.log(self.class_priors_[class_idx])
                
                # Multiply by feature likelihoods
                for feature_idx in range(X.shape[1]):
                    values, feature_probs = self.feature_probs_[class_idx][feature_idx]
                    value = X[i, feature_idx]
                    
                    # Find probability for this value
                    idx = np.where(values == value)[0]
                    if len(idx) > 0:
                        prob += np.log(feature_probs[idx[0]])
                    else:
                        # Unseen value - use smoothing
                        prob += np.log(self.alpha / (len(values) + self.alpha))
                
                probs[i, class_idx] = prob
        
        # Convert log probabilities to probabilities
        max_probs = np.max(probs, axis=1, keepdims=True)
        exp_probs = np.exp(probs - max_probs)
        probs = exp_probs / np.sum(exp_probs, axis=1, keepdims=True)
        
        return probs
    
    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]