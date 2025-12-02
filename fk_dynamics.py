"""
fk_dynamics.py

Basic dynamics utilities on a single Fisher-Kahler coadjoint orbit.

This module sits one level above fk_cell.py. It does *not* fix a
specific energy functional or integrator. Instead it provides:

  - Metric weights for different information metrics (FK, BKM, Bures, HS)
  - Conversion of a Hilbert-Schmidt (HS) gradient into a metric gradient
    on the orbit, using those weights
  - Maps between tangent matrices delta_rho and commutator generators K
    via delta_rho = i [K, diag(lambda)]

Conventions
-----------
We work in the eigenbasis of the reference density matrix rho:

    rho = diag(lambda_1, ..., lambda_d),

with a fixed nondegenerate spectrum lambda.

All tangent vectors delta_rho are Hermitian matrices with zero trace.
The tangent space of the coadjoint orbit consists of commutators

    delta_rho = i [K, rho],

with K Hermitian. In the eigenbasis of rho this is

    (delta_rho)_{ij} = i (lambda_j - lambda_i) K_{ij},    i != j.

Metrics
-------
We consider four metrics on the tangent space, all expressed in the
spectral basis as

    g(X, Y) = sum_{i,j} a_ij X_{ij} Y_{ji}

for suitable weights a_ij (for i != j):

    HS    : a_ij = 1
    BKM   : a_ij = c_ij
    FK    : a_ij = w_ij = |lambda_i - lambda_j|
    Bures : a_ij = 1 / (2 (lambda_i + lambda_j))

For BKM and FK we reuse the spectral data from FisherKahlerCell.

Given an HS gradient G_hs (Hermitian) in this basis, the gradient
with respect to a metric with weights a_ij is obtained by

    (grad_g E)_{ij} = (G_hs)_{ij} / a_ij   (i != j),

and diagonals can be projected away if we want to stay on the orbit.

The module exposes this as hs_to_metric_gradient(...).

Note
----
This module assumes that the caller is responsible for:

  - keeping rho on the orbit (for example by working in the eigenbasis
    and evolving a unitary, or by re-diagonalising periodically),
  - choosing time stepping, backtracking, parallelisation, etc.

Here we only provide the geometric pieces that should be shared across
all experiments.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from fk_cell import FisherKahlerCell

MetricName = Literal["fk", "bkm", "bures", "hs"]


def compute_metric_weights(
    lam: np.ndarray,
    metric: MetricName,
    cell: Optional[FisherKahlerCell] = None,
) -> np.ndarray:
    """
    Compute the metric weights a_ij for a given spectrum and metric.

    Parameters
    ----------
    lam : array_like, shape (d,)
        Spectrum (lambda_1, ..., lambda_d). Must be strictly positive.
        It is not renormalised here; use the physical rho you want.
    metric : {"fk", "bkm", "bures", "hs"}
        Choice of metric:
            "fk"    - Fisher-Kahler Kähler metric h with weights
                      a_ij = w_ij = |lambda_i - lambda_j|
            "bkm"   - Bogoliubov-Kubo-Mori metric with weights
                      a_ij = c_ij
            "bures" - Bures (quantum Fisher) metric with weights
                      a_ij = 1 / (2 (lambda_i + lambda_j))
            "hs"    - Hilbert-Schmidt metric with weights a_ij = 1
    cell : FisherKahlerCell, optional
        Precomputed cell for this spectrum. If not provided and the
        metric is "fk" or "bkm", a new FisherKahlerCell is constructed.

    Returns
    -------
    a : np.ndarray, shape (d, d)
        The weight matrix a_ij. Diagonal entries are set but usually
        not used for orbit tangents.
    """
    lam = np.asarray(lam, dtype=float)
    if lam.ndim != 1:
        raise ValueError("lam must be a 1D array")

    d = lam.size

    if metric in ("fk", "bkm"):
        if cell is None:
            cell = FisherKahlerCell(lam)
        if metric == "fk":
            a = cell.w.copy()
        else:  # "bkm"
            a = cell.c.copy()
    elif metric == "hs":
        a = np.ones((d, d), dtype=float)
    elif metric == "bures":
        # Bures metric: g(X, X) = (1/2) sum_{i,j} |X_ij|^2 / (lambda_i + lambda_j)
        # so a_ij = 1 / (2 (lambda_i + lambda_j)).
        lam_i = lam[:, None]
        lam_j = lam[None, :]
        denom = lam_i + lam_j
        if np.any(denom <= 0.0):
            raise ValueError("Bures metric requires lambda_i + lambda_j > 0 for all i, j")
        a = 1.0 / (2.0 * denom)
    else:
        raise ValueError(f"Unknown metric '{metric}'")

    # Diagonal entries are not used for pure orbit tangents,
    # but we set them to something sensible.
    # For HS, FK, BKM we already have finite values; for Bures use
    # the same formula which gives a_ii = 1 / (4 lambda_i).
    return a


def hs_to_metric_gradient(
    grad_hs: np.ndarray,
    lam: np.ndarray,
    metric: MetricName,
    cell: Optional[FisherKahlerCell] = None,
    project_to_orbit: bool = True,
) -> np.ndarray:
    """
    Convert an HS gradient to a metric gradient with respect to
    a chosen information metric on the orbit.

    Let E be an energy functional and grad_hs be the Hilbert-Schmidt
    gradient in the eigenbasis of rho:

        dE(X) = Re Tr(grad_hs^† X)

    For a metric with weights a_ij, the Riemannian gradient grad_g
    is defined by

        dE(X) = g(grad_g, X)
              = sum_{i,j} a_ij (grad_g)_{ij} X_{ji},

    which is satisfied by

        (grad_g)_{ij} = (grad_hs)_{ij} / a_ij.

    Parameters
    ----------
    grad_hs : np.ndarray, shape (d, d)
        HS gradient matrix in the eigenbasis of rho. Should be Hermitian
        for real-valued E, but this is not enforced here.
    lam : array_like, shape (d,)
        Spectrum of rho in this basis.
    metric : {"fk", "bkm", "bures", "hs"}
        Metric with respect to which the gradient should be expressed.
    cell : FisherKahlerCell, optional
        Optional precomputed cell for FK/BKM metrics.
    project_to_orbit : bool, default True
        If True, zero the diagonal part so that the result lies in the
        tangent space of the isospectral coadjoint orbit (traceless,
        off-diagonal directions only).

    Returns
    -------
    grad_metric : np.ndarray, shape (d, d)
        Metric gradient matrix expressed in the same basis.
    """
    G = np.asarray(grad_hs, dtype=complex)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("grad_hs must be a square matrix")

    d = G.shape[0]
    lam = np.asarray(lam, dtype=float)
    if lam.size != d:
        raise ValueError("lam must have size equal to grad_hs dimension")

    a = compute_metric_weights(lam, metric, cell=cell)

    # Componentwise division on off-diagonal entries
    grad = np.zeros_like(G, dtype=complex)
    off_mask = ~np.eye(d, dtype=bool)

    if np.any(a[off_mask] == 0.0):
        raise ZeroDivisionError("metric weights contain zeros on off-diagonal entries")

    grad[off_mask] = G[off_mask] / a[off_mask]

    # Optional projection to orbit tangent: zero diagonals
    if project_to_orbit:
        diag_idx = np.diag_indices(d)
        grad[diag_idx] = 0.0

    # Enforce Hermitian symmetry in case of numerical asymmetries
    grad = 0.5 * (grad + grad.conj().T)

    return grad


def generator_to_tangent(
    K: np.ndarray,
    lam: np.ndarray,
) -> np.ndarray:
    """
    Map a Hermitian generator K (in eigenbasis of rho) to the
    induced tangent matrix delta_rho via

        delta_rho = i [K, diag(lambda)].

    In components, for i != j:

        (delta_rho)_{ij} = i (lambda_j - lambda_i) K_{ij}.

    Parameters
    ----------
    K : np.ndarray, shape (d, d)
        Hermitian generator matrix in the eigenbasis of rho.
    lam : array_like, shape (d,)
        Spectrum (lambda_1, ..., lambda_d).

    Returns
    -------
    delta_rho : np.ndarray, shape (d, d)
        Hermitian tangent matrix corresponding to K.
    """
    K = np.asarray(K, dtype=complex)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square matrix")
    if not np.allclose(K, K.conj().T):
        raise ValueError("K must be Hermitian")

    d = K.shape[0]
    lam = np.asarray(lam, dtype=float)
    if lam.size != d:
        raise ValueError("lam must have size equal to K dimension")

    lam_i = lam[:, None]
    lam_j = lam[None, :]
    diff = lam_j - lam_i  # lambda_j - lambda_i

    delta_rho = 1j * (diff * K)

    # Enforce Hermitian symmetry explicitly
    delta_rho = 0.5 * (delta_rho + delta_rho.conj().T)

    # Tr(delta_rho) = 0 automatically since commutator has zero trace
    return delta_rho


def tangent_to_generator(
    delta_rho: np.ndarray,
    lam: np.ndarray,
) -> np.ndarray:
    """
    Map a tangent matrix delta_rho (in eigenbasis of rho) back to
    a Hermitian generator K on the orbit, assuming nondegenerate spectrum.

    We use the relation

        delta_rho = i [K, diag(lambda)],

    which in components for i != j gives

        (delta_rho)_{ij} = i (lambda_j - lambda_i) K_{ij}
        => K_{ij} = delta_rho_{ij} / (i (lambda_j - lambda_i)).

    For i = j the commutator vanishes, so K_{ii} is not fixed by the
    tangent direction. We set K_{ii} = 0 by default, which corresponds
    to a choice of gauge on the Lie algebra.

    Parameters
    ----------
    delta_rho : np.ndarray, shape (d, d)
        Hermitian tangent matrix in the eigenbasis of rho.
    lam : array_like, shape (d,)
        Spectrum (lambda_1, ..., lambda_d). Must be nondegenerate.

    Returns
    -------
    K : np.ndarray, shape (d, d)
        Hermitian generator matrix satisfying delta_rho = i [K, diag(lambda)].

    Raises
    ------
    ValueError
        If the spectrum is degenerate, since then the map cannot be
        inverted uniquely on those subspaces.
    """
    delta_rho = np.asarray(delta_rho, dtype=complex)
    if delta_rho.ndim != 2 or delta_rho.shape[0] != delta_rho.shape[1]:
        raise ValueError("delta_rho must be a square matrix")
    if not np.allclose(delta_rho, delta_rho.conj().T):
        raise ValueError("delta_rho must be Hermitian")

    d = delta_rho.shape[0]
    lam = np.asarray(lam, dtype=float)
    if lam.size != d:
        raise ValueError("lam must have size equal to delta_rho dimension")

    lam_i = lam[:, None]
    lam_j = lam[None, :]
    diff = lam_j - lam_i  # lambda_j - lambda_i

    # Nondegeneracy check: off-diagonal differences must be nonzero
    off_mask = ~np.eye(d, dtype=bool)
    if np.any(np.isclose(diff[off_mask], 0.0)):
        raise ValueError("spectrum is degenerate on some pairs; cannot invert commutator map")

    K = np.zeros_like(delta_rho, dtype=complex)

    # K_ij = delta_rho_ij / (i (lambda_j - lambda_i)) = -i delta_rho_ij / (lambda_j - lambda_i)
    K[off_mask] = -1j * delta_rho[off_mask] / diff[off_mask]

    # Diagonal entries set to zero (gauge choice)
    diag_idx = np.diag_indices(d)
    K[diag_idx] = 0.0

    # Enforce Hermitian symmetry explicitly
    K = 0.5 * (K + K.conj().T)

    return K
