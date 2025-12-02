"""
fk_cluster.py

Clusters of Fisher-Kahler cells embedded in 1D, 2D or 3D space.

This module builds on fk_cell.FisherKahlerCell and fk_dynamics to
provide a reusable representation of many interacting cells.

Design goals
------------
- Geometry aware: cells live on coadjoint orbits with fixed spectra.
- Space aware: cells carry positions in R^d (d = 1, 2, 3 or general).
- Metric aware: gradients can be expressed in FK, BKM, Bures, or HS metrics.
- Experiment friendly: energy functionals and parallelisation are kept
  outside, in small scripts that call into this module.

States
------
Each cell a has a fixed spectrum lambda^(a) of dimension d_a. In the
current implementation we require a common Hilbert dimension d across
the cluster. The spectrum for cell a is lam[a, :].

The state of cell a is stored as a density matrix rho[a, :, :] in the
eigenbasis of its reference spectrum. By default we start from the
diagonal state diag(lam[a, :]) for each cell, but the user may replace
rho with any Hermitian positive matrix of trace 1.

Dynamics
--------
Given an energy functional E[rho_1, ..., rho_N] and its Hilbert-Schmidt
gradients dE/drho_a in matrix form, this module provides

    hs_to_metric_gradient(...)

via fk_dynamics, and a helper method step_gradient(...) to take a
single explicit gradient descent step on all cells simultaneously.

It is the caller's responsibility to provide the HS gradients and to
decide on integrator sophistication. This keeps fk_cluster general.

Spatial embedding
-----------------
Cells are embedded at positions x_a in R^d. This supports

    d = 1 : x_a on a line
    d = 2 : x_a on a plane
    d = 3 : x_a in 3D space

The positions enter naturally in distance based coupling kernels. The
cluster exposes

    pairwise_distances()
    build_coupling_matrix(kernel, cutoff=None, self_interaction=False)

and a classmethod

    FKCluster.from_lattice(...)

for quickly building 1D/2D/3D regular grids.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from fk_cell import FisherKahlerCell
from fk_dynamics import hs_to_metric_gradient, MetricName


@dataclass
class FKClusterConfig:
    """
    Configuration container for FKCluster.

    Attributes
    ----------
    metric : {"fk", "bkm", "bures", "hs"}
        Default metric used when converting HS gradients to metric
        gradients. Can be overridden per call in step_gradient.
    eta : float
        Default step size for gradient descent. Used in step_gradient
        if eta is not specified explicitly.
    project_to_orbit : bool
        If True, HS to metric gradients are projected to the orbit
        tangent (off diagonal, traceless) in the instantaneous eigenbasis.
    reproject_trace : bool
        If True, after each gradient step each rho_a is renormalised
        to have trace 1.
    clip_neg_evals : bool
        If True, after each gradient step each rho_a is reprojected
        to positive semidefinite form by eigenvalue clipping.
    min_eigenvalue : float
        Minimum eigenvalue allowed when clip_neg_evals is True.
    """

    metric: MetricName = "fk"
    eta: float = 0.01
    project_to_orbit: bool = True
    reproject_trace: bool = True
    clip_neg_evals: bool = False
    min_eigenvalue: float = 1e-10


class FKCluster:
    """
    Cluster of Fisher-Kahler cells in R^d.

    This class holds:
      - spectra lam[a, :] for a = 0, ..., N-1,
      - FisherKahlerCell objects for each spectrum,
      - positions x[a, :] in R^d (d >= 1),
      - current density matrices rho[a, :, :].

    It provides:
      - spatial utilities (pairwise distances, coupling matrices),
      - metric gradient conversion and a basic gradient descent step.

    The energy functional itself and its HS gradients are provided by
    the caller; FKCluster only supplies the geometry and update hook.
    """

    def __init__(
        self,
        lam_array: np.ndarray,
        positions: np.ndarray,
        config: Optional[FKClusterConfig] = None,
    ) -> None:
        """
        Create a cluster from spectra and positions.

        Parameters
        ----------
        lam_array : array_like, shape (N, d) or (d,)
            If shape (d,), the same spectrum is used for all cells.
            If shape (N, d), each cell a uses lam_array[a, :].
            All spectra must be strictly positive and sum to 1.
        positions : array_like, shape (N, dim)
            Positions of each cell in R^dim. For 1D, dim = 1; for 2D,
            dim = 2; for 3D, dim = 3; but any dim >= 1 is accepted.
        config : FKClusterConfig, optional
            Configuration for metric choice and projection behaviour.
        """
        lam_array = np.asarray(lam_array, dtype=float)
        positions = np.asarray(positions, dtype=float)

        if positions.ndim != 2:
            raise ValueError("positions must have shape (N, dim)")
        N_pos, dim_space = positions.shape

        if lam_array.ndim == 1:
            d = lam_array.size
            lam = np.tile(lam_array[None, :], (N_pos, 1))
        elif lam_array.ndim == 2:
            N_lam, d = lam_array.shape
            if N_lam != N_pos:
                raise ValueError(
                    "lam_array and positions must have the same leading dimension"
                )
            lam = lam_array.copy()
        else:
            raise ValueError("lam_array must be 1D or 2D")

        if np.any(lam <= 0.0):
            raise ValueError("all eigenvalues in lam_array must be strictly positive")
        lam_sum = lam.sum(axis=1, keepdims=True)
        lam = lam / lam_sum

        self.N: int = lam.shape[0]
        self.d: int = d
        self.dim_space: int = dim_space

        self.positions: np.ndarray = positions
        self.lam: np.ndarray = lam

        self.cells: Sequence[FisherKahlerCell] = [
            FisherKahlerCell(self.lam[a]) for a in range(self.N)
        ]

        self.rho: np.ndarray = np.zeros((self.N, d, d), dtype=complex)
        for a in range(self.N):
            self.rho[a] = np.diag(self.lam[a])

        self.config: FKClusterConfig = config if config is not None else FKClusterConfig()

    @classmethod
    def from_lattice(
        cls,
        lam: np.ndarray,
        shape: Tuple[int, ...],
        spacing: float = 1.0,
        config: Optional[FKClusterConfig] = None,
    ) -> "FKCluster":
        """
        Build a regular lattice of cells in 1D, 2D, or 3D.

        Parameters
        ----------
        lam : array_like, shape (d,)
            Spectrum to use for every cell on the lattice.
        shape : tuple of ints
            For 1D: (nx,)
            For 2D: (nx, ny)
            For 3D: (nx, ny, nz)
            Higher dimensional shapes are also accepted; the positions
            live in R^len(shape).
        spacing : float, default 1.0
            Lattice spacing along each axis (uniform).
        config : FKClusterConfig, optional
            Cluster configuration.

        Returns
        -------
        FKCluster
            Cluster with N = product(shape) cells placed on a regular
            grid in R^len(shape).
        """
        lam = np.asarray(lam, dtype=float)
        if lam.ndim != 1:
            raise ValueError("lam must be a 1D spectrum")

        dims = len(shape)
        if dims < 1:
            raise ValueError("shape must have at least one dimension")

        grids = np.meshgrid(
            *[np.arange(n, dtype=float) for n in shape],
            indexing="ij",
        )
        coords = np.stack(grids, axis=-1).reshape(-1, dims)
        positions = spacing * coords

        return cls(lam_array=lam, positions=positions, config=config)

    def pairwise_distances(self) -> np.ndarray:
        """
        Compute the Euclidean pairwise distance matrix between cells.

        Returns
        -------
        dist : np.ndarray, shape (N, N)
            dist[a, b] = ||x_a - x_b||_2, symmetric with zeros on
            the diagonal.
        """
        X = self.positions
        diff = X[:, None, :] - X[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        return dist

    def build_coupling_matrix(
        self,
        kernel: Callable[[np.ndarray], np.ndarray],
        cutoff: Optional[float] = None,
        self_interaction: bool = False,
    ) -> np.ndarray:
        """
        Build a symmetric coupling matrix J_ab based on distances.

        Parameters
        ----------
        kernel : callable
            Function that maps an array of distances r to an array of
            couplings k(r). It must accept and return numpy arrays of
            the same shape.
        cutoff : float, optional
            If provided, couplings for dist > cutoff are set to zero.
        self_interaction : bool, default False
            If False, the diagonal J_aa is set to zero even if the
            kernel returns nonzero values at r = 0.

        Returns
        -------
        J : np.ndarray, shape (N, N)
            Symmetric coupling matrix.
        """
        dist = self.pairwise_distances()
        J = kernel(dist)

        if cutoff is not None:
            mask = dist > cutoff
            J[mask] = 0.0

        if not self_interaction:
            np.fill_diagonal(J, 0.0)

        J = 0.5 * (J + J.T)
        return J

    def get_state(self) -> np.ndarray:
        """
        Return a copy of the current density matrices rho[a, :, :].

        Returns
        -------
        rho_copy : np.ndarray, shape (N, d, d)
            Copy of the internal state.
        """
        return self.rho.copy()

    def set_state(self, rho_new: np.ndarray) -> None:
        """
        Replace the current density matrices with rho_new.

        Parameters
        ----------
        rho_new : array_like, shape (N, d, d)
            New density matrices for each cell. They should be Hermitian,
            positive, and of trace 1, but this is not enforced strictly.
        """
        rho_new = np.asarray(rho_new, dtype=complex)
        if rho_new.shape != self.rho.shape:
            raise ValueError(
                f"rho_new must have shape {self.rho.shape}, got {rho_new.shape}"
            )
        self.rho = rho_new.copy()

    def step_gradient(
        self,
        hs_grad_fn: Callable[[np.ndarray, "FKCluster"], np.ndarray],
        eta: Optional[float] = None,
        metric: Optional[MetricName] = None,
        project_to_orbit: Optional[bool] = None,
        reproject_trace: Optional[bool] = None,
        clip_neg_evals: Optional[bool] = None,
        min_eigenvalue: Optional[float] = None,
    ) -> None:
        """
        Take a single explicit gradient descent step on all cells.

        This method expects a callable that, given the current state
        rho and the cluster geometry, returns the Hilbert-Schmidt
        gradients dE/drho_a for all cells. It then converts these to
        metric gradients for the chosen information metric and updates

            rho_a <- rho_a - eta * grad_metric_a

        in place.

        For FK, BKM and Bures metrics the conversion is performed in
        the instantaneous eigenbasis of rho_a:

            1. Diagonalise rho_a = U diag(lambda) U^dagger.
            2. Rotate HS gradient: G_tilde = U^dagger G_hs U.
            3. Apply hs_to_metric_gradient in that eigenbasis using
               lambda as the spectral data.
            4. Rotate back: grad_metric = U G_metric_tilde U^dagger.

        If project_to_orbit is True, the diagonal of G_metric_tilde is
        zeroed in the eigenbasis, which projects the flow to the
        isospectral orbit tangent.

        Parameters
        ----------
        hs_grad_fn : callable
            Function hs_grad_fn(rho, cluster) -> G, where rho is the
            current state array of shape (N, d, d) and cluster is
            this FKCluster instance. It must return an array G of
            shape (N, d, d) containing the HS gradients for each cell.
        eta : float, optional
            Step size. If None, uses cluster.config.eta.
        metric : {"fk", "bkm", "bures", "hs"}, optional
            Metric with respect to which the gradient step is taken.
            If None, uses cluster.config.metric.
        project_to_orbit : bool, optional
            If True, project gradients to the orbit tangent in the
            eigenbasis of rho_a. If None, uses config.project_to_orbit.
        reproject_trace : bool, optional
            If True, renormalise each rho_a to trace 1 after the
            update. If None, uses config.reproject_trace.
        clip_neg_evals : bool, optional
            If True, reproject each rho_a to positive semidefinite
            form by eigenvalue clipping. If None, uses
            config.clip_neg_evals.
        min_eigenvalue : float, optional
            Minimum eigenvalue used in clipping. If None, uses
            config.min_eigenvalue.
        """
        cfg = self.config

        eta_val = cfg.eta if eta is None else float(eta)
        metric_val = cfg.metric if metric is None else metric

        proj_val = cfg.project_to_orbit if project_to_orbit is None else bool(
            project_to_orbit
        )
        trace_val = cfg.reproject_trace if reproject_trace is None else bool(
            reproject_trace
        )
        clip_val = cfg.clip_neg_evals if clip_neg_evals is None else bool(
            clip_neg_evals
        )
        min_eval = cfg.min_eigenvalue if min_eigenvalue is None else float(
            min_eigenvalue
        )

        G_hs = hs_grad_fn(self.rho, self)
        G_hs = np.asarray(G_hs, dtype=complex)
        if G_hs.shape != self.rho.shape:
            raise ValueError(
                f"hs_grad_fn must return an array of shape {self.rho.shape}, "
                f"got {G_hs.shape}"
            )

        for a in range(self.N):
            rho_a = self.rho[a]
            G_a = G_hs[a]

            # Diagonalise rho_a to get instantaneous eigenbasis
            evals_a, U_a = np.linalg.eigh(rho_a)

            # Rotate HS gradient into eigenbasis
            G_eig = U_a.conj().T @ G_a @ U_a

            # Convert HS gradient to metric gradient in eigenbasis.
            # We pass cell=None so hs_to_metric_gradient constructs
            # spectral weights from evals_a directly.
            grad_eig = hs_to_metric_gradient(
                grad_hs=G_eig,
                lam=evals_a,
                metric=metric_val,
                cell=None,
                project_to_orbit=proj_val,
            )

            # Rotate metric gradient back to lab frame
            grad_a_lab = U_a @ grad_eig @ U_a.conj().T

            # Gradient descent step
            self.rho[a] = self.rho[a] - eta_val * grad_a_lab

            # Symmetrise numerically
            self.rho[a] = 0.5 * (self.rho[a] + self.rho[a].conj().T)

            if trace_val:
                tr = np.trace(self.rho[a]).real
                if tr != 0.0:
                    self.rho[a] = self.rho[a] / tr

            if clip_val:
                w, v = np.linalg.eigh(self.rho[a])
                w_clipped = np.maximum(w, min_eval)
                w_clipped = w_clipped / np.sum(w_clipped)
                self.rho[a] = (v * w_clipped[None, :]) @ v.conj().T

    @staticmethod
    def exp_kernel(length_scale: float) -> Callable[[np.ndarray], np.ndarray]:
        """
        Return an exponential distance kernel k(r) = exp(-r / ell).

        Parameters
        ----------
        length_scale : float
            Decay length ell.

        Returns
        -------
        kernel : callable
            Function that maps distances r to exp(-r / ell).
        """
        ell = float(length_scale)

        def kernel(r: np.ndarray) -> np.ndarray:
            r = np.asarray(r, dtype=float)
            return np.exp(-r / ell)

        return kernel

    @staticmethod
    def power_law_kernel(alpha: float, eps: float = 1e-12) -> Callable[[np.ndarray], np.ndarray]:
        """
        Return a power law distance kernel k(r) = 1 / (r^alpha + eps).

        Parameters
        ----------
        alpha : float
            Power law exponent.
        eps : float, default 1e-12
            Small positive number to regularise r = 0.

        Returns
        -------
        kernel : callable
            Function that maps distances r to 1 / (r^alpha + eps).
        """
        alpha_val = float(alpha)
        eps_val = float(eps)

        def kernel(r: np.ndarray) -> np.ndarray:
            r = np.asarray(r, dtype=float)
            return 1.0 / (np.power(r, alpha_val) + eps_val)

        return kernel
