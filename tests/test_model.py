import pickle
import unittest

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from model import build_model


class ModelTests(unittest.TestCase):
    def test_svm_remains_the_default(self):
        self.assertIsInstance(build_model().named_steps['clf'], LinearSVC)

    def test_pytorch_model_trains_and_predicts_through_pipeline(self):
        import torch

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            X, y = load_iris(return_X_y=True)
            labels = np.array(['crow', 'robin', 'sparrow'])[y]
            X_train, X_test, y_train, y_test = train_test_split(
                X, labels, test_size=0.25, random_state=42, stratify=labels
            )
            model = build_model('torch')
            model.fit(X_train, y_train)
            self.assertGreaterEqual(model.score(X_test, y_test), 0.8)
            probabilities = model.predict_proba(X_test)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(
                pickle.loads(pickle.dumps(model)).predict(X_test), model.predict(X_test)
            )
        finally:
            torch.set_num_threads(previous_threads)

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            build_model('unknown')


if __name__ == '__main__':
    unittest.main()
