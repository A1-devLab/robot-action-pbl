import unittest
import numpy as np
from src.lstm_numpy import initialize, loss_and_grad, NumpyLSTMClassifier


class NumpyLSTMTests(unittest.TestCase):
    def test_bptt_matches_finite_differences(self):
        rng = np.random.default_rng(7)
        p = initialize(2, 2, rng)
        X, y = rng.normal(size=(2, 3, 2)), np.array([0., 1.])
        mask = np.array([[0., 2.], [2., 2.]])
        _, grad = loss_and_grad(p, X, y, 0.01, mask)
        for name, value in p.items():
            for idx in np.ndindex(value.shape):
                old, eps = value[idx], 1e-5
                value[idx] = old+eps
                hi, _ = loss_and_grad(p, X, y, 0.01, mask)
                value[idx] = old-eps
                lo, _ = loss_and_grad(p, X, y, 0.01, mask)
                value[idx] = old
                self.assertAlmostEqual(grad[name][idx], (hi-lo)/(2*eps), places=7)

    def test_training_and_validation_isolation(self):
        rng = np.random.default_rng(3)
        y = np.array([0]*10+[1]*10)
        X = rng.normal(0, .1, (20, 6, 2)) + (2*y-1)[:, None, None]
        model = NumpyLSTMClassifier(hidden=4, epochs=60, dropout=0, n_augment=0).fit(X, y)
        np.testing.assert_allclose(model.mean_, X[model.train_indices_].mean(axis=(0, 1)))
        self.assertFalse(set(model.train_indices_) & set(model.val_indices_))
        self.assertGreater(np.mean(model.predict(X) == y), .9)
        before = model.mean_.copy()
        model.predict_proba(X+100)
        np.testing.assert_array_equal(before, model.mean_)


if __name__ == '__main__':
    unittest.main()
