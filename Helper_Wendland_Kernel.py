import os, sys
import numpy as np
from scipy.spatial.distance import cdist
 
def wendland_kernel(x, y, k=2, d=2, scale=1.0): 
    r = np.linalg.norm(x - y) / scale
    if r >= 1.0:
        return 0.0
    ell_param = d // 2 + k + 1
    u = 1.0 - r
    # polynomial for k=0, k=1, k=2, and k=3
    if k == 0:
        return u**ell_param 
    elif k == 1:
        return u**(ell_param + 1) * ((ell_param + 1)*r + 1)
    elif k == 2:
        return u**(ell_param + 2) * ((ell_param**2 + 4*ell_param + 3)/3*r**2 + (ell_param + 2)*r + 1)
    elif k == 3:
        return u**(ell_param + 3) * ((ell_param**3 + 9*ell_param**2 + 23*ell_param + 15)/15*r**3 + (6*ell_param**2 + 36*ell_param + 45)/15*r**2 + (ell_param + 3)*r + 1)

def wendland_kernel_matrix(X1, X2, k=2, d=2, scale=1.0):
    R = cdist(X1/scale, X2/scale) 
    ell_param = d // 2 + k + 1
    U = 1.0 - R
    if k == 0:
        return np.where(R < 1.0, U**ell_param, 0.0)
    elif k == 1:
        return np.where(R < 1.0, U**(ell_param + 1) * ((ell_param + 1)*R + 1), 0.0)
    elif k == 2:
        return np.where(R < 1.0, U**(ell_param + 2) * ((ell_param**2 + 4*ell_param + 3)/3*R**2 + (ell_param + 2)*R + 1), 0.0)
    elif k == 3:
        return np.where(R < 1.0, U**(ell_param + 3) * ((ell_param**3 + 9*ell_param**2 + 23*ell_param + 15)/15*R**3 + (6*ell_param**2 + 36*ell_param + 45)/15*R**2 + (ell_param + 3)*R + 1), 0.0)

def linear_wendland_kernel(x, y, k=2, d=2, scale=1.0):
    return np.dot(x, y) * wendland_kernel(x, y, k=k, d=d, scale=scale)

def linear_wendland_kernel_matrix(X1, X2, k=2, d=2, scale=1.0):
    return np.dot(X1, X2.T) * wendland_kernel_matrix(X1, X2, k=k, d=d, scale=scale)

def median_pairwise_dist(X):
    D = cdist(X, X)
    iu = np.triu_indices_from(D, k=1)
    vals = D[iu]; vals = vals[vals > 0]
    return np.median(vals) if vals.size else 1.0

def pick_scale_for_sparsity(Xs, kernel, sparsity_target=(0.25, 0.5), max_tries=100):
    """
    Heuristic: choose scale so the Gramian matrix has ~30-50% zeros.
    """
    scale = median_pairwise_dist(Xs) # with support on [0,1], Entries are exactly zero when |x−x′| > ell.  
    def build_W(scale):             # start with midian_pairwise_dist, then Roughly half the pairs fall inside the support (nonzeros) and half outside (zeros) 
        return kernel_gram_matrix(Xs, Xs, kernel, scale=scale)
    W = build_W(scale); s = np.mean(W == 0.0)
    tries = 0
    while (s > sparsity_target[1] or s < sparsity_target[0]) and tries < max_tries:
        scale = scale * (2 if s > sparsity_target[1] else 0.5)
        W = build_W(scale); s = np.mean(W == 0.0); tries += 1
    print(f"picking scales after {tries} tries ... scale={scale:.4g}, sparsity={s:.3f}")
    return scale

def kernel_gram_matrix(X1, X2, kernel, scale):
    n1, n2 = X1.shape[0], X2.shape[0]
    K = np.zeros((n1, n2))
    for i in range(n1):
        xi = X1[i]
        for j in range(n2):
            xj = X2[j]
            K[i, j] = kernel(xi, xj, scale=scale)
    return K

def ensure_min_neighbors(X_train_in, X_test_in, scale, min_deg=5, step=1.2, max_steps=8):
    for _ in range(max_steps):
        D = cdist(X_test_in, X_train_in)
        deg = np.sum(D <= scale, axis=1)
        if np.min(deg) >= min_deg:
            return scale, deg
        scale *= step
    return scale, deg   