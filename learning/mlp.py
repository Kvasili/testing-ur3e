"""
    @Description: A small multilayer perceptron in plain NumPy (no PyTorch needed):
                  tanh hidden layers, linear output, Adam, mean-squared-error loss, and
                  input normalisation stored with the weights. Used as the learned
                  pick-and-place policy (train_policy.py).
"""

import json
from pathlib import Path

import numpy as np


class MLP:
    def __init__(self, n_in: int, n_out: int, hidden=(256, 256), seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.W = [rng.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mu, self.sigma = np.zeros(n_in), np.ones(n_in)
        self._adam = None
        self.meta = {}

    # --- inference --------------------------------------------------------------------
    def __call__(self, x) -> np.ndarray:
        h = (np.atleast_2d(x) - self.mu) / self.sigma
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W + b)
        y = h @ self.W[-1] + self.b[-1]
        return y[0] if np.ndim(x) == 1 else y

    # --- training ---------------------------------------------------------------------
    def set_normalization(self, X) -> None:
        self.mu, self.sigma = X.mean(0), X.std(0) + 1e-6

    def _step(self, X, Y, weights, lr):
        hs = [(X - self.mu) / self.sigma]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            hs.append(np.tanh(hs[-1] @ W + b))
        out = hs[-1] @ self.W[-1] + self.b[-1]
        err = (out - Y) * weights
        loss = float(np.mean(np.sum(err * (out - Y), axis=1)))
        g = 2 * err / len(X)
        grads = []
        for i in range(len(self.W) - 1, -1, -1):
            grads.append((hs[i].T @ g, g.sum(0)))
            if i > 0:
                g = (g @ self.W[i].T) * (1 - hs[i] ** 2)
        grads = grads[::-1]
        if self._adam is None:
            self._adam = {"t": 0, "m": [np.zeros_like(p) for p in self.W + self.b],
                          "v": [np.zeros_like(p) for p in self.W + self.b]}
        a = self._adam
        a["t"] += 1
        params = self.W + self.b
        flat = [gw for gw, _ in grads] + [gb for _, gb in grads]
        for k, (p, gp) in enumerate(zip(params, flat)):
            a["m"][k] = 0.9 * a["m"][k] + 0.1 * gp
            a["v"][k] = 0.999 * a["v"][k] + 0.001 * gp ** 2
            mh = a["m"][k] / (1 - 0.9 ** a["t"])
            vh = a["v"][k] / (1 - 0.999 ** a["t"])
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return loss

    def fit(self, X, Y, epochs=20, batch=256, lr=1e-3, weights=None, rng=None, log=None):
        """Minimise weighted MSE. weights: per-output weights (len n_out)."""
        rng = rng or np.random.default_rng(0)
        w = np.ones(Y.shape[1]) if weights is None else np.asarray(weights, float)
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            losses = [self._step(X[idx[i:i + batch]], Y[idx[i:i + batch]], w, lr)
                      for i in range(0, len(X), batch)]
            if log and (ep == epochs - 1 or ep % 10 == 0):
                log(f"      epoch {ep + 1:3d}/{epochs}  loss {np.mean(losses):.4f}")
        return float(np.mean(losses))

    # --- persistence ------------------------------------------------------------------
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"W{i}": W for i, W in enumerate(self.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, mu=self.mu, sigma=self.sigma, n_layers=len(self.W),
                 meta=np.array(json.dumps(self.meta)), **arrays)

    @classmethod
    def load(cls, path) -> "MLP":
        z = np.load(path, allow_pickle=False)
        n = int(z["n_layers"])
        W = [z[f"W{i}"] for i in range(n)]
        net = cls(W[0].shape[0], W[-1].shape[1], hidden=[w.shape[1] for w in W[:-1]])
        net.W, net.b = W, [z[f"b{i}"] for i in range(n)]
        net.mu, net.sigma = z["mu"], z["sigma"]
        net.meta = json.loads(str(z["meta"]))
        return net
