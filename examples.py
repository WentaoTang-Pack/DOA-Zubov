"""Example systems for the numerical study (all fields vectorized over rows of X)."""
import numpy as np
from zubov_kernel import tapered

TH = np.pi / 3


def f_ex1(X):   # radial system with closed-form Zubov function; DOA = unit disk
    r2 = np.sum(X ** 2, axis=1)
    return np.stack([-X[:, 0] * (1 - r2) - 2 * np.pi * X[:, 1],
                     -X[:, 1] * (1 - r2) + 2 * np.pi * X[:, 0]], axis=1)


def f_ex2(X, mu=1.0):   # reversed van der Pol oscillator
    return np.stack([X[:, 1], -X[:, 0] - mu * (1 - X[:, 0] ** 2) * X[:, 1]], axis=1)


def f_ex3(X):   # two-machine (single machine--infinite bus) power system
    return np.stack([X[:, 1], -0.5 * X[:, 1] - (np.sin(X[:, 0] + TH) - np.sin(TH))], axis=1)


# Example 4: two coupled generators connected to an infinite bus (4 states).
# x = (delta_1 - delta_1^*, omega_1, delta_2 - delta_2^*, omega_2)
D1, D2 = 0.5, 0.4           # damping
P1, P2 = np.pi / 3, np.pi / 4   # equilibrium angles delta_1^*, delta_2^*
B12 = 0.5                    # line coupling


def f_ex4(X):
    a, w1, b, w2 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    c = np.sin(a - b + P1 - P2) - np.sin(P1 - P2)
    return np.stack([w1,
                     -D1 * w1 - (np.sin(a + P1) - np.sin(P1)) - B12 * c,
                     w2,
                     -D2 * w2 - (np.sin(b + P2) - np.sin(P2)) + B12 * c], axis=1)


def sample_disk(rng, n, R):
    r = R * np.sqrt(rng.uniform(size=n)); th = rng.uniform(0, 2 * np.pi, size=n)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1)


def sample_box(rng, n, a, d):
    return rng.uniform(-a, a, size=(n, d))


EXAMPLES = {
    "ex1": dict(d=2, f=tapered(f_ex1, 1.4, 1.5), sampler=lambda rng, n: sample_disk(rng, n, 1.5), a=1.5,
                label=lambda X: np.linalg.norm(X, axis=1) < 1.0),
    "ex2": dict(d=2, f=tapered(f_ex2, 4.5, 5.5), sampler=lambda rng, n: sample_box(rng, n, 3.0, 2), a=3.0),
    "ex3": dict(d=2, f=tapered(f_ex3, 4.5, 5.5), sampler=lambda rng, n: sample_box(rng, n, 3.0, 2), a=3.0),
    "ex4": dict(d=4, f=tapered(f_ex4, 4.5, 5.5), sampler=lambda rng, n: sample_box(rng, n, 2.0, 4), a=2.0),
}


def zeta_true_ex1(X, alpha):
    r2 = np.sum(X ** 2, axis=1)
    return np.where(r2 < 1, np.clip(1 - r2, 0, None) ** (alpha / 2), 0.0)
