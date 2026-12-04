"""CPU NumPy LSTM with BPTT and Adam; no optional PyTorch dependency.

Same experiment settings as the team's small PyTorch LSTM, but independent
initialization/backend: results must not be described as PyTorch reproductions.
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def initialize(channels, hidden, rng):
    bound = 1 / np.sqrt(hidden)
    p = {"Wx": rng.uniform(-bound, bound, (channels, 4 * hidden)),
         "Wh": rng.uniform(-bound, bound, (hidden, 4 * hidden)),
         "b": np.zeros(4 * hidden),
         "Wo": rng.uniform(-bound, bound, hidden), "bo": np.zeros(1)}
    p["b"][hidden:2 * hidden] = 1
    return p


def forward(p, X, dropout_mask=None):
    n, steps, _ = X.shape
    h = np.zeros((n, len(p["Wo"])))
    c = np.zeros_like(h)
    cache, states = [], []
    for t in range(steps):
        hp, cp = h, c
        a = X[:, t] @ p["Wx"] + hp @ p["Wh"] + p["b"]
        ai, af, ag, ao = np.split(a, 4, axis=1)
        i, f, g, o = sigmoid(ai), sigmoid(af), np.tanh(ag), sigmoid(ao)
        c = f * cp + i * g
        tc = np.tanh(c)
        h = o * tc
        cache.append((X[:, t], hp, cp, i, f, g, o, tc))
        states.append(h)
    pooled = np.mean(states, axis=0)
    mask = np.ones_like(pooled) if dropout_mask is None else dropout_mask
    logits = (pooled * mask) @ p["Wo"] + p["bo"][0]
    return logits, (cache, pooled, mask)


def loss_and_grad(p, X, y, l2=0.0, dropout_mask=None):
    logits, (cache, pooled, mask) = forward(p, X, dropout_mask)
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    grad = {k: np.zeros_like(v) for k, v in p.items()}
    dl = (sigmoid(logits) - y) / len(y)
    grad["Wo"] = (pooled * mask).T @ dl
    grad["bo"][0] = dl.sum()
    shared = dl[:, None] * p["Wo"] * mask / X.shape[1]
    dh, dc = np.zeros_like(pooled), np.zeros_like(pooled)
    for x, hp, cp, i, f, g, o, tc in reversed(cache):
        dh = dh + shared
        dc = dc + dh * o * (1 - tc * tc)
        da = np.concatenate((dc * g * i * (1-i), dc * cp * f * (1-f),
                             dc * i * (1-g*g), dh * tc * o * (1-o)), axis=1)
        grad["Wx"] += x.T @ da
        grad["Wh"] += hp.T @ da
        grad["b"] += da.sum(axis=0)
        dh = da @ p["Wh"].T
        dc = dc * f
    for k in ("Wx", "Wh", "Wo"):
        loss += 0.5 * l2 * np.sum(p[k] ** 2)
        grad[k] += l2 * p[k]
    return float(loss), grad


def augment(X, y, copies, rng):
    grid = np.linspace(0, 1, X.shape[1])
    sd = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-12
    arrays = [X]
    for _ in range(copies):
        out = np.empty_like(X)
        for k in range(len(X)):
            warped = grid + rng.uniform(-0.1, 0.1) * np.sin(np.pi * grid) / np.pi
            for channel in range(X.shape[-1]):
                out[k, :, channel] = np.interp(warped, grid, X[k, :, channel])
            out[k] *= 1 + rng.uniform(-0.03, 0.03, X.shape[-1])
            out[k] += rng.normal(0, 0.02, out[k].shape) * sd
        arrays.append(out)
    return np.concatenate(arrays), np.tile(y, copies + 1)


class NumpyLSTMClassifier:
    def __init__(self, hidden=8, epochs=150, lr=0.01, l2=0.01,
                 dropout=0.3, n_augment=2, val_fraction=0.2, seed=42):
        self.hidden, self.epochs, self.lr, self.l2 = hidden, epochs, lr, l2
        self.dropout, self.n_augment = dropout, n_augment
        self.val_fraction, self.seed = val_fraction, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 3 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("Expected finite (episodes, steps, channels) inputs")
        rng = np.random.default_rng(self.seed)
        val = np.zeros(len(y), dtype=bool)
        if self.val_fraction:
            for label in np.unique(y):
                idx = rng.permutation(np.flatnonzero(y == label))
                if len(idx) < 2:
                    raise ValueError("Need at least two examples per training class")
                n = min(len(idx)-1, max(1, round(len(idx)*self.val_fraction)))
                val[idx[:n]] = True
        self.train_indices_, self.val_indices_ = np.flatnonzero(~val), np.flatnonzero(val)
        self.mean_ = X[~val].mean(axis=(0, 1))
        self.std_ = X[~val].std(axis=(0, 1)) + 1e-8
        Z = (X-self.mean_) / self.std_
        train, labels = augment(Z[~val], y[~val], self.n_augment, rng)
        self.params_ = initialize(X.shape[-1], self.hidden, rng)
        m = {k: np.zeros_like(v) for k, v in self.params_.items()}
        v = {k: np.zeros_like(a) for k, a in self.params_.items()}
        self.loss_curve_, self.val_curve_ = [], []
        best_loss, best = np.inf, None
        self.best_epoch_ = self.epochs
        for epoch in range(1, self.epochs+1):
            mask = (rng.random((len(train), self.hidden)) >= self.dropout)/(1-self.dropout)
            loss, grad = loss_and_grad(self.params_, train, labels, self.l2, mask)
            self.loss_curve_.append(loss)
            for k in self.params_:
                m[k] = 0.9*m[k] + 0.1*grad[k]
                v[k] = 0.999*v[k] + 0.001*grad[k]**2
                self.params_[k] -= self.lr*(m[k]/(1-0.9**epoch))/(np.sqrt(v[k]/(1-0.999**epoch))+1e-8)
            if val.any():
                logits, _ = forward(self.params_, Z[val])
                vl = float(np.mean(np.logaddexp(0, logits)-y[val]*logits))
                self.val_curve_.append(vl)
                if vl < best_loss:
                    best_loss, self.best_epoch_ = vl, epoch
                    best = {k: a.copy() for k, a in self.params_.items()}
        if best is not None:
            self.params_ = best
        return self

    def predict_proba(self, X):
        logits, _ = forward(self.params_, (np.asarray(X)-self.mean_)/self.std_)
        p = sigmoid(logits)
        return np.column_stack((1-p, p))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
