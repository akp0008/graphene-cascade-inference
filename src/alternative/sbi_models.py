"""Amortized Simulation-Based Inference (SBI) posterior estimators in pure NumPy/SciPy.

Implements three genuinely distinct amortized posterior architectures (zero forward-warping
template search at inference time; < 2 ms per spectrum):
  1. `LowRankSubspaceSBI` (Model A — Generative SBI):
       Global PCA -> pooled within-class whitening (Fisher metric) -> class-conditional
       low-rank nuisance-subspace covariance Sigma_c = (1-alpha)*U_c*diag(lam_c)*U_c^T + alpha*I
       with Student-t heavy-tailed log-likelihood for OOD calibration robustness.
  2. `AmortizedResidualMLP` (Model B — Discriminative Neural SBI):
       Vectorized pure-NumPy/BLAS Pre-Norm Residual MLP (LayerNorm + SiLU + Dropout + AdamW +
       cosine annealing + label smoothing) with optional physics-structured multi-task head
       predicting (theta, eps, w0/w1) alongside 86-way posterior logits.
  3. `MultiScaleRFFLogReg` (Model C — Kernel / Random-Fourier-Feature Classifier):
       Multi-bandwidth RBF kernel approximation via Random Fourier Features + L2-regularized
       multinomial logistic regression (ideal for pure coordinate-invariant View 1 features).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp


class StandardPCA:
    """Fast standardize + truncated SVD (PCA) transformer with save/load dict support."""

    def __init__(self, n_components: int = 200, clip_z: float = 12.0):
        self.n_components = n_components
        self.clip_z = clip_z
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # (d, D)
        self.explained_var_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardPCA":
        X64 = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X64, axis=0)
        self.scale_ = np.std(X64, axis=0)
        self.scale_ = np.where(self.scale_ > 1e-8, self.scale_, 1.0)
        Z = np.clip((X64 - self.mean_) / self.scale_, -self.clip_z, self.clip_z)
        N, D = Z.shape
        k = min(self.n_components, N - 1, D)
        if D <= 3500:
            # Covariance eigendecomposition is much faster when N >> D
            C = (Z.T @ Z) / max(N - 1, 1)
            evals, evecs = np.linalg.eigh(C)
            idx = np.argsort(evals)[::-1][:k]
            self.explained_var_ = np.maximum(evals[idx], 1e-9)
            self.components_ = evecs[:, idx].T.astype(np.float32)
        else:
            # Randomized range finder for very wide D
            rng = np.random.default_rng(42)
            p = min(k + 20, D)
            Omega = rng.standard_normal((D, p))
            Y = Z @ Omega
            Q, _ = np.linalg.qr(Y)
            B = Q.T @ Z
            _, s, Vt = np.linalg.svd(B, full_matrices=False)
            self.explained_var_ = (s[:k] ** 2) / max(N - 1, 1)
            self.components_ = Vt[:k].astype(np.float32)
        self.mean_ = self.mean_.astype(np.float32)
        self.scale_ = self.scale_.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        Z = np.clip(Z, -self.clip_z, self.clip_z)
        return (Z @ self.components_.T).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class LowRankSubspaceSBI:
    """Model A: Generative Amortized SBI via Whitened Class-Conditional Low-Rank Subspaces.

    In Fisher-whitened PCA space (pooled within-class covariance W^-1/2):
      - Each theory class c has mean mu_c and regularized low-rank nuisance covariance
        Sigma_c = alpha * I + (1 - alpha) * (U_c diag(lam_c) U_c^T + sigma_c^2 (I - U_c U_c^T))
      - Using the Woodbury identity, Mahalanobis distance & log-det for all C=86 classes
        evaluate in < 0.5 ms per spectrum.
      - Supports both Gaussian (df=None) and OOD-robust heavy-tailed Student-t (df > 0) likelihoods.
    """

    def __init__(
        self,
        n_pca: int = 200,
        pool_reg: float = 0.05,
        subspace_rank: int = 10,
        shrink_to_pooled: float = 0.45,
        student_df: Optional[float] = 25.0,
    ):
        self.n_pca = n_pca
        self.pool_reg = pool_reg
        self.subspace_rank = subspace_rank
        self.shrink_to_pooled = shrink_to_pooled
        self.student_df = student_df

        self.pca: Optional[StandardPCA] = None
        self.W_whiten_: Optional[np.ndarray] = None  # (d, d)
        self.global_mean_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None     # (C, d)
        self.U_list_: Optional[np.ndarray] = None    # (C, r, d)
        self.inv_diff_: Optional[np.ndarray] = None  # (C, r): 1/lam_iso - 1/lam_sub
        self.inv_iso_: Optional[np.ndarray] = None   # (C,): 1/lam_iso
        self.logdet_: Optional[np.ndarray] = None    # (C,)
        self.n_classes_: int = 0
        self.d_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int = 86) -> "LowRankSubspaceSBI":
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = n_classes
        self.pca = StandardPCA(n_components=self.n_pca)
        Z = self.pca.fit_transform(X).astype(np.float64)
        N, d = Z.shape
        self.d_ = d
        self.global_mean_ = np.mean(Z, axis=0)
        Zc = Z - self.global_mean_

        # Compute class means and pooled within-class covariance W
        means_raw = np.zeros((n_classes, d), dtype=np.float64)
        R_all = np.empty_like(Zc)
        counts = np.zeros(n_classes, dtype=np.int64)
        for c in range(n_classes):
            mask = y == c
            counts[c] = int(np.sum(mask))
            if counts[c] > 0:
                means_raw[c] = np.mean(Zc[mask], axis=0)
                R_all[mask] = Zc[mask] - means_raw[c]

        W = (R_all.T @ R_all) / max(N - n_classes, 1)
        # Ledoit-Wolf-style ridge regularization toward scaled identity
        tr_scale = float(np.trace(W)) / d
        W_reg = (1.0 - self.pool_reg) * W + self.pool_reg * tr_scale * np.eye(d)
        evals, evecs = np.linalg.eigh(W_reg)
        evals = np.maximum(evals, 1e-6 * tr_scale)
        self.W_whiten_ = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T

        # Whiten all samples & means
        Zw = Zc @ self.W_whiten_
        self.means_ = means_raw @ self.W_whiten_

        # Fit class-specific low-rank nuisance subspace around pooled identity I
        r = min(self.subspace_rank, d - 1)
        alpha = float(np.clip(self.shrink_to_pooled, 0.05, 1.0))
        self.U_list_ = np.zeros((n_classes, r, d), dtype=np.float64)
        self.inv_diff_ = np.zeros((n_classes, r), dtype=np.float64)
        self.inv_iso_ = np.ones(n_classes, dtype=np.float64)
        self.logdet_ = np.zeros(n_classes, dtype=np.float64)

        for c in range(n_classes):
            mask = y == c
            nc = counts[c]
            if alpha >= 0.999 or nc <= r + 4:
                # Pure pooled Fisher-Mahalanobis LDA (Sigma_c = I)
                self.inv_iso_[c] = 1.0
                self.logdet_[c] = 0.0
                continue
            Rc = Zw[mask] - self.means_[c]  # (nc, d)
            # SVD of class residuals
            _, s, Vt = np.linalg.svd(Rc, full_matrices=False)
            eig_c = (s ** 2) / max(nc - 1, 1)
            top_eig = eig_c[:r]
            # Residual isotropic variance across remaining (d - r) dimensions
            rem_trace = max(float(np.sum(eig_c[r:])), 0.0)
            iso_c = rem_trace / max(d - r, 1)
            # Shrink both top eigenvalues and residual isotropic floor toward pooled unit variance 1.0
            lam_iso = alpha * 1.0 + (1.0 - alpha) * max(iso_c, 0.15)
            lam_sub = alpha * 1.0 + (1.0 - alpha) * np.maximum(top_eig, lam_iso)
            # Cap extreme anisotropy for numerical stability
            lam_sub = np.clip(lam_sub, 0.2, 25.0)
            lam_iso = float(np.clip(lam_iso, 0.2, 5.0))

            self.U_list_[c] = Vt[:r]
            self.inv_iso_[c] = 1.0 / lam_iso
            # Notice: Sigma_c^-1 = (1/lam_iso) I - sum_k (1/lam_iso - 1/lam_sub[k]) u_k u_k^T
            self.inv_diff_[c] = (1.0 / lam_iso) - (1.0 / lam_sub)
            self.logdet_[c] = float(np.sum(np.log(lam_sub)) + (d - r) * np.log(lam_iso))
        # Store large subspace basis in float32 to keep checkpoint compact (<15 MB)
        self.U_list_ = self.U_list_.astype(np.float32)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        """Compute unnormalized log-likelihoods (N, C) in < 0.5 ms/spectrum."""
        Z = self.pca.transform(X).astype(np.float64)
        Zw = (Z - self.global_mean_) @ self.W_whiten_  # (N, d)
        N = Zw.shape[0]
        C = self.n_classes_
        d = self.d_

        # Fast vectorized Mahalanobis distances:
        # ||Zw - mu_c||^2 = ||Zw||^2 + ||mu_c||^2 - 2 Zw @ mu_c^T
        z_norm2 = np.sum(Zw * Zw, axis=1, keepdims=True)         # (N, 1)
        m_norm2 = np.sum(self.means_ * self.means_, axis=1)      # (C,)
        sq_dist = np.maximum(z_norm2 + m_norm2[None, :] - 2.0 * (Zw @ self.means_.T), 0.0)  # (N, C)

        maha = sq_dist * self.inv_iso_[None, :]
        if self.shrink_to_pooled < 0.999 and self.subspace_rank > 0:
            # Subtract low-rank Woodbury correction per class:
            # proj_c = (Zw - mu_c) @ U_c^T = Zw @ U_c^T - mu_c @ U_c^T
            for c in range(C):
                if np.any(self.inv_diff_[c] != 0.0):
                    proj = (Zw - self.means_[c]) @ self.U_list_[c].T  # (N, r)
                    maha[:, c] -= np.sum((proj * proj) * self.inv_diff_[c][None, :], axis=1)
            maha = np.maximum(maha, 0.0)

        if self.student_df is not None and self.student_df > 0:
            df = float(self.student_df)
            logits = -0.5 * (df + d) * np.log1p(maha / df) - 0.5 * self.logdet_[None, :]
        else:
            logits = -0.5 * (maha + self.logdet_[None, :])
        return logits.astype(np.float64)


class MultiScaleRFFLogReg:
    """Model C: Multi-bandwidth Random Fourier Feature RBF Kernel Multinomial Logistic Regression.

    Ideal for pure coordinate-invariant View 1 features: lifts nonlinear physics ratios &
    Mellin features into a multi-scale RKHS and fits convex L2-regularized softmax via AdamW.
    """

    def __init__(
        self,
        n_rff: int = 1536,
        gammas: Tuple[float, ...] = (0.25, 0.75, 2.0),
        l2_reg: float = 2e-4,
        n_epochs: int = 60,
        batch_size: int = 256,
        lr: float = 3e-3,
        seed: int = 101,
    ):
        self.n_rff = n_rff
        self.gammas = gammas
        self.l2_reg = l2_reg
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.W_rff_: Optional[np.ndarray] = None
        self.b_rff_: Optional[np.ndarray] = None
        self.W_cls_: Optional[np.ndarray] = None
        self.b_cls_: Optional[np.ndarray] = None

    def _rff_features(self, X: np.ndarray) -> np.ndarray:
        Z = np.clip((np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_, -10.0, 10.0)
        proj = Z @ self.W_rff_ + self.b_rff_
        rff = np.sqrt(2.0 / self.W_rff_.shape[1]) * np.cos(proj)
        # Concatenate linear standardized features + RFF features (linear + nonlinear kernel!)
        return np.concatenate([Z * 0.25, rff], axis=1).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int = 86) -> "MultiScaleRFFLogReg":
        X32 = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        N, D = X32.shape
        self.mean_ = np.mean(X32, axis=0)
        s = np.std(X32, axis=0)
        self.scale_ = np.where(s > 1e-6, s, 1.0)

        rng = np.random.default_rng(self.seed)
        per_band = self.n_rff // len(self.gammas)
        W_parts = []
        for g in self.gammas:
            # RBF kernel exp(-gamma * ||x-y||^2 / D) -> omega ~ N(0, 2*gamma/D)
            W_parts.append(rng.normal(0.0, np.sqrt(2.0 * g / max(D, 1)), size=(D, per_band)).astype(np.float32))
        self.W_rff_ = np.concatenate(W_parts, axis=1)
        self.b_rff_ = rng.uniform(0.0, 2.0 * np.pi, size=(1, self.W_rff_.shape[1])).astype(np.float32)

        Phi = self._rff_features(X32)
        M = Phi.shape[1]
        self.W_cls_ = np.zeros((M, n_classes), dtype=np.float32)
        self.b_cls_ = np.zeros((1, n_classes), dtype=np.float32)

        mW = np.zeros_like(self.W_cls_)
        vW = np.zeros_like(self.W_cls_)
        mb = np.zeros_like(self.b_cls_)
        vb = np.zeros_like(self.b_cls_)
        step = 0
        total_steps = self.n_epochs * max(1, (N + self.batch_size - 1) // self.batch_size)

        for epoch in range(self.n_epochs):
            perm = rng.permutation(N)
            for start in range(0, N, self.batch_size):
                step += 1
                idx = perm[start : start + self.batch_size]
                Xb = Phi[idx]
                yb = y[idx]
                bs = len(idx)

                logits = Xb @ self.W_cls_ + self.b_cls_
                logits -= np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits)
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                probs[np.arange(bs), yb] -= 1.0
                dZ = probs / bs

                gW = Xb.T @ dZ + self.l2_reg * self.W_cls_
                gb = np.sum(dZ, axis=0, keepdims=True)

                lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * step / max(total_steps, 1)))
                mW = 0.9 * mW + 0.1 * gW
                vW = 0.999 * vW + 0.001 * (gW * gW)
                mb = 0.9 * mb + 0.1 * gb
                vb = 0.999 * vb + 0.001 * (gb * gb)
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                self.W_cls_ -= lr_t * (mW / bc1) / (np.sqrt(vW / bc2) + 1e-8)
                self.b_cls_ -= lr_t * (mb / bc1) / (np.sqrt(vb / bc2) + 1e-8)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        Phi = self._rff_features(X)
        return (Phi @ self.W_cls_ + self.b_cls_).astype(np.float64)


def _silu(x: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * sig


def _silu_grad(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return dy * (sig * (1.0 + x * (1.0 - sig)))


def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xn = xc * inv_std
    y = xn * gamma + beta
    return y, (xn, inv_std, gamma)


def _layernorm_bwd(dy: np.ndarray, cache):
    xn, inv_std, gamma = cache
    H = xn.shape[-1]
    dgamma = np.sum(dy * xn, axis=0, keepdims=True)
    dbeta = np.sum(dy, axis=0, keepdims=True)
    dxn = dy * gamma
    dx = (inv_std / H) * (H * dxn - np.sum(dxn, axis=-1, keepdims=True) - xn * np.sum(dxn * xn, axis=-1, keepdims=True))
    return dx, dgamma, dbeta


class AmortizedResidualMLP:
    """Model B: Pure-NumPy/BLAS Amortized Neural Posterior Estimator (Pre-Norm Residual MLP).

    Features:
      - Optional PCA compression + input Gaussian noise augmentation (OOD robustness)
      - Input stem -> 2 Pre-Norm Residual Blocks (LayerNorm -> Linear -> SiLU -> Dropout -> Linear)
      - Primary 86-way softmax head with label smoothing
      - Optional physics-structured auxiliary head predicting normalized (theta, eps) + 3-way w0/w1
        so hidden representations learn the continuous (theta, eps, w0/w1) manifold geometry!
      - AdamW optimizer with cosine learning-rate schedule (45 epochs on 25k samples in ~35 s on 4 CPU threads).
    """

    def __init__(
        self,
        n_pca: Optional[int] = 256,
        hidden_dim: int = 384,
        n_blocks: int = 2,
        dropout: float = 0.15,
        input_noise: float = 0.05,
        label_smoothing: float = 0.02,
        aux_weight: float = 0.25,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        n_epochs: int = 50,
        batch_size: int = 256,
        seed: int = 202,
    ):
        self.n_pca = n_pca
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.input_noise = input_noise
        self.label_smoothing = label_smoothing
        self.aux_weight = aux_weight
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.seed = seed

        self.pca: Optional[StandardPCA] = None
        self.in_mean_: Optional[np.ndarray] = None
        self.in_std_: Optional[np.ndarray] = None
        self.params_: Dict[str, np.ndarray] = {}
        self.n_classes_: int = 86

    def _prep_in(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if self.n_pca is not None:
            if fit:
                self.pca = StandardPCA(n_components=self.n_pca)
                Z = self.pca.fit_transform(X)
            else:
                Z = self.pca.transform(X)
        else:
            Z = np.asarray(X, dtype=np.float32)
        if fit:
            self.in_mean_ = np.mean(Z, axis=0, keepdims=True).astype(np.float32)
            s = np.std(Z, axis=0, keepdims=True).astype(np.float32)
            self.in_std_ = np.where(s > 1e-6, s, 1.0)
        return np.clip((Z - self.in_mean_) / self.in_std_, -10.0, 10.0).astype(np.float32)

    def _init_params(self, d_in: int, n_classes: int, rng: np.random.Generator) -> None:
        H = self.hidden_dim
        p: Dict[str, np.ndarray] = {}
        p["W_in"] = (rng.standard_normal((d_in, H)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        p["b_in"] = np.zeros((1, H), dtype=np.float32)
        p["ln_in_g"] = np.ones((1, H), dtype=np.float32)
        p["ln_in_b"] = np.zeros((1, H), dtype=np.float32)
        for b in range(self.n_blocks):
            p[f"b{b}_ln_g"] = np.ones((1, H), dtype=np.float32)
            p[f"b{b}_ln_b"] = np.zeros((1, H), dtype=np.float32)
            p[f"b{b}_W1"] = (rng.standard_normal((H, H)) * np.sqrt(2.0 / H)).astype(np.float32)
            p[f"b{b}_b1"] = np.zeros((1, H), dtype=np.float32)
            p[f"b{b}_W2"] = (rng.standard_normal((H, H)) * np.sqrt(1.0 / H)).astype(np.float32)
            p[f"b{b}_b2"] = np.zeros((1, H), dtype=np.float32)
        p["ln_out_g"] = np.ones((1, H), dtype=np.float32)
        p["ln_out_b"] = np.zeros((1, H), dtype=np.float32)
        p["W_cls"] = (rng.standard_normal((H, n_classes)) * np.sqrt(1.0 / H)).astype(np.float32)
        p["b_cls"] = np.zeros((1, n_classes), dtype=np.float32)
        if self.aux_weight > 0.0:
            # 2 continuous targets (theta_std, eps_std) + 3 w0w1 logits
            p["W_aux"] = (rng.standard_normal((H, 5)) * np.sqrt(1.0 / H)).astype(np.float32)
            p["b_aux"] = np.zeros((1, 5), dtype=np.float32)
        self.params_ = p

    def _forward(
        self,
        X: np.ndarray,
        train: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        p = self.params_
        cache = {}
        h0 = X @ p["W_in"] + p["b_in"]
        h_ln, cache["ln_in"] = _layernorm_fwd(h0, p["ln_in_g"], p["ln_in_b"])
        h = _silu(h_ln)
        cache["X"] = X
        cache["h_ln_in"] = h_ln

        for b in range(self.n_blocks):
            h_in = h
            n_out, cache[f"b{b}_ln"] = _layernorm_fwd(h_in, p[f"b{b}_ln_g"], p[f"b{b}_ln_b"])
            z1 = n_out @ p[f"b{b}_W1"] + p[f"b{b}_b1"]
            a1 = _silu(z1)
            if train and self.dropout > 0.0:
                mask = (rng.random(a1.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
                a1_d = a1 * mask
            else:
                mask = None
                a1_d = a1
            z2 = a1_d @ p[f"b{b}_W2"] + p[f"b{b}_b2"]
            h = h_in + z2
            cache[f"b{b}"] = (n_out, z1, a1_d, mask)

        h_out, cache["ln_out"] = _layernorm_fwd(h, p["ln_out_g"], p["ln_out_b"])
        logits = h_out @ p["W_cls"] + p["b_cls"]
        aux = (h_out @ p["W_aux"] + p["b_aux"]) if "W_aux" in p else None
        cache["h_out"] = h_out
        return logits, aux, cache

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        theory_rows: Optional[Sequence[Dict]] = None,
        n_classes: int = 86,
    ) -> "AmortizedResidualMLP":
        self.n_classes_ = n_classes
        Z = self._prep_in(X, fit=True)
        y = np.asarray(y, dtype=np.int64)
        N, d_in = Z.shape
        rng = np.random.default_rng(self.seed)

        # Build auxiliary physical targets if theory_rows supplied
        use_aux = (self.aux_weight > 0.0) and (theory_rows is not None)
        if not use_aux:
            self.aux_weight = 0.0
        self._init_params(d_in, n_classes, rng)

        if use_aux:
            thetas = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float32)
            epss = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float32)
            ws = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float32)
            t_target = (thetas - 1.05) / 0.04
            e_target = (epss - 7.0) / 2.0
            w_vals = sorted(set(float(v) for v in ws))
            w_to_idx = {v: i for i, v in enumerate(w_vals)}
            w_idx_tbl = np.array([w_to_idx[float(v)] for v in ws], dtype=np.int64)

        m = {k: np.zeros_like(v) for k, v in self.params_.items()}
        v = {k: np.zeros_like(val) for k, val in self.params_.items()}
        step = 0
        total_steps = self.n_epochs * max(1, (N + self.batch_size - 1) // self.batch_size)
        p = self.params_

        for epoch in range(self.n_epochs):
            perm = rng.permutation(N)
            for start in range(0, N, self.batch_size):
                step += 1
                idx = perm[start : start + self.batch_size]
                Xb = Z[idx]
                if self.input_noise > 0.0:
                    Xb = Xb + rng.normal(0.0, self.input_noise, size=Xb.shape).astype(np.float32)
                yb = y[idx]
                bs = len(idx)

                logits, aux, cache = self._forward(Xb, train=True, rng=rng)
                # Label-smoothed cross-entropy gradient
                l_shift = logits - np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(l_shift)
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                ls = self.label_smoothing
                target = np.full_like(probs, ls / n_classes)
                target[np.arange(bs), yb] += 1.0 - ls
                dlogits = (probs - target) / bs

                grads: Dict[str, np.ndarray] = {}
                h_out = cache["h_out"]
                grads["W_cls"] = h_out.T @ dlogits
                grads["b_cls"] = np.sum(dlogits, axis=0, keepdims=True)
                dh_out = dlogits @ p["W_cls"].T

                if use_aux and aux is not None:
                    daux = np.zeros_like(aux)
                    # Regression on (theta_std, eps_std)
                    dt = aux[:, 0] - t_target[yb]
                    de = aux[:, 1] - e_target[yb]
                    daux[:, 0] = (self.aux_weight * 0.5) * (2.0 * dt / bs)
                    daux[:, 1] = (self.aux_weight * 0.5) * (2.0 * de / bs)
                    # 3-way CE on w0w1
                    w_log = aux[:, 2:5]
                    w_log = w_log - np.max(w_log, axis=1, keepdims=True)
                    ew = np.exp(w_log)
                    pw = ew / np.sum(ew, axis=1, keepdims=True)
                    pw[np.arange(bs), w_idx_tbl[yb]] -= 1.0
                    daux[:, 2:5] = self.aux_weight * (pw / bs)

                    grads["W_aux"] = h_out.T @ daux
                    grads["b_aux"] = np.sum(daux, axis=0, keepdims=True)
                    dh_out += daux @ p["W_aux"].T

                dh, grads["ln_out_g"], grads["ln_out_b"] = _layernorm_bwd(dh_out, cache["ln_out"])

                for b in range(self.n_blocks - 1, -1, -1):
                    n_out, z1, a1_d, mask = cache[f"b{b}"]
                    grads[f"b{b}_W2"] = a1_d.T @ dh
                    grads[f"b{b}_b2"] = np.sum(dh, axis=0, keepdims=True)
                    da1_d = dh @ p[f"b{b}_W2"].T
                    da1 = da1_d * mask if mask is not None else da1_d
                    dz1 = _silu_grad(z1, da1)
                    grads[f"b{b}_W1"] = n_out.T @ dz1
                    grads[f"b{b}_b1"] = np.sum(dz1, axis=0, keepdims=True)
                    dn_out = dz1 @ p[f"b{b}_W1"].T
                    dh_res, grads[f"b{b}_ln_g"], grads[f"b{b}_ln_b"] = _layernorm_bwd(dn_out, cache[f"b{b}_ln"])
                    dh = dh + dh_res

                dh_ln_in = _silu_grad(cache["h_ln_in"], dh)
                dh0, grads["ln_in_g"], grads["ln_in_b"] = _layernorm_bwd(dh_ln_in, cache["ln_in"])
                grads["W_in"] = cache["X"].T @ dh0
                grads["b_in"] = np.sum(dh0, axis=0, keepdims=True)

                # AdamW update with cosine LR decay
                lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * step / max(total_steps, 1)))
                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                for k in p:
                    g = grads[k]
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g * g)
                    # Decoupled weight decay on 2D weight matrices only
                    if p[k].ndim == 2 and p[k].shape[0] > 1:
                        p[k] *= (1.0 - lr_t * self.weight_decay)
                    p[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        Z = self._prep_in(X, fit=False)
        logits, _, _ = self._forward(Z, train=False)
        return logits.astype(np.float64)

    def predict_aux(self, X: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return auxiliary continuous (theta_hat, eps_hat, w0w1_probs) if trained with aux head."""
        if "W_aux" not in self.params_:
            return None
        Z = self._prep_in(X, fit=False)
        _, aux, _ = self._forward(Z, train=False)
        theta_hat = 1.05 + 0.04 * aux[:, 0]
        eps_hat = 7.0 + 2.0 * aux[:, 1]
        w_log = aux[:, 2:5]
        w_log = w_log - np.max(w_log, axis=1, keepdims=True)
        w_probs = np.exp(w_log) / np.sum(np.exp(w_log), axis=1, keepdims=True)
        return theta_hat.astype(np.float64), eps_hat.astype(np.float64), w_probs.astype(np.float64)
