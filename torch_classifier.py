"""A small CPU neural network for bird-call feature vectors."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class TorchClassifier(ClassifierMixin, BaseEstimator):
    """Full-batch MLP for small, dense numeric feature matrices.

    Scale features before this estimator. ``random_state`` controls network
    initialization; fitting with an integer seed preserves the caller's torch
    RNG state. PyTorch is optional until this estimator is fitted or used.
    """

    def __init__(self, hidden_dim=16, epochs=100, learning_rate=0.01, random_state=0):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        from torch import nn

        for name in ('hidden_dim', 'epochs'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if (not isinstance(self.learning_rate, Real)
                or not np.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError('learning_rate must be a finite positive number')

        X, y = check_X_y(X, y, dtype=np.float32, order='C')
        check_classification_targets(y)
        classes, encoded_y = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError('TorchClassifier requires at least two classes')

        features = torch.from_numpy(X)
        targets = torch.tensor(encoded_y, dtype=torch.long, device='cpu')
        seed = int(check_random_state(self.random_state).randint(2**31 - 1))
        with torch.random.fork_rng(devices=[]):
            # Seed only the CPU generator; leave accelerator RNGs untouched.
            torch.random.default_generator.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(X.shape[1], self.hidden_dim, device='cpu', dtype=torch.float32),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, len(classes), device='cpu', dtype=torch.float32),
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
            loss_function = nn.CrossEntropyLoss()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                loss = loss_function(model(features), targets)
                loss.backward()
                optimizer.step()

        model.eval()
        self.model_ = model
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ['model_', 'classes_', 'n_features_in_'])
        X = check_array(X, dtype=np.float32, order='C')
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f'Expected {self.n_features_in_} features, got {X.shape[1]}'
            )

        import torch

        with torch.inference_mode():
            logits = self.model_(torch.from_numpy(X))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
