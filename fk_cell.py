"""
fk_cell.py

Spectral Fisher-Kahler cell geometry.

Given a nondegenerate spectrum lambda = (lambda_1, ..., lambda_d),
this module precomputes the arrays

    c_ij      = (lambda_i - lambda_j) / (log lambda_i - log lambda_j)
    delta_ij  = lambda_i - lambda_j
    beta_ij   = log(lambda_i / lambda_j)
    w_ij      = |beta_ij| * c_ij = |lambda_i - lambda_j|

and provides 2x2 blocks for (g, omega, B, S, I, h) on each root plane (i, j).

All quantities are understood in the eigenbasis of rho, where
rho = diag(lambda_1, ..., lambda_d).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


J0 = np.array([[0.0, 1.0],
               [-1.0, 0.0]])


@dataclass
class FisherKahlerCell:
    """
    Fisher-Kahler information cell associated to a nondegenerate spectrum lambda.

    Parameters
    ----------
    lam : array_like
        One dimensional array of eigenvalues (lambda_1, ..., lambda_d).
        Must be strictly positive. The array is normalised to sum to 1.

    Attributes
    ----------
    lam   : np.ndarray, shape (d,)
        Normalised spectrum with lam_i > 0 and sum_i lam_i = 1.
    d     : int
        Dimension of the Hilbert space.
    c     : np.ndarray, shape (d, d)
        BKM resistance coefficients c_ij.
    delta : np.ndarray, shape (d, d)
        Commutator charges delta_ij = lambda_i - lambda_j.
    beta  : np.ndarray, shape (d, d)
        Modular frequencies beta_ij = log(lambda_i) - log(lambda_j).
    w     : np.ndarray, shape (d, d)
        Fisher-Kahler weights w_ij = |beta_ij| * c_ij = |lambda_i - lambda_j|.
    """

    lam: np.ndarray

    def __post_init__(self) -> None:
        lam = np.asarray(self.lam, dtype=float)
        if lam.ndim != 1:
            raise ValueError("lam must be a 1D array of eigenvalues")
        if np.any(lam <= 0.0):
            raise ValueError("all entries of lam must be strictly positive")

        # Normalise to trace 1 if needed
        s = lam.sum()
        if not np.isclose(s, 1.0):
            lam = lam / s

        self.lam = lam
        self.d = lam.size

        # Nondegeneracy check: any off-diagonal entries that are (numerically) equal
        if np.any(
            np.isclose(lam.reshape(-1, 1), lam.reshape(1, -1))
            & ~np.eye(self.d, dtype=bool)
        ):
            raise ValueError("spectrum must be nondegenerate for root plane decomposition")

        self._precompute_spectral_data()

    def _precompute_spectral_data(self) -> None:
        """Precompute c_ij, delta_ij, beta_ij, w_ij."""
        lam_i = self.lam[:, None]  # shape (d, 1)
        lam_j = self.lam[None, :]  # shape (1, d)

        delta = lam_i - lam_j                      # lambda_i - lambda_j
        log_lam_i = np.log(lam_i)
        log_lam_j = np.log(lam_j)
        beta = log_lam_i - log_lam_j               # log(lambda_i / lambda_j)

        d = self.d
        c = np.empty((d, d), dtype=float)

        # Diagonal entries: c_ii = lambda_i
        diag_mask = np.eye(d, dtype=bool)
        c[diag_mask] = self.lam

        # Off diagonal entries: c_ij = (lambda_i - lambda_j) / (log lambda_i - log lambda_j)
        off_mask = ~diag_mask
        c[off_mask] = delta[off_mask] / beta[off_mask]

        # Fisher-Kahler weights: w_ij = |beta_ij| c_ij = |lambda_i - lambda_j|
        w = np.abs(beta) * c

        self.c = c
        self.delta = delta
        self.beta = beta
        self.w = w

    # ------------------------------------------------------------------
    # Basic accessors
    # ------------------------------------------------------------------

    def root_pairs(self) -> List[Tuple[int, int]]:
        """
        Return the list of unordered index pairs (i, j) with i < j
        corresponding to root planes.
        """
        return [(i, j) for i in range(self.d) for j in range(i + 1, self.d)]

    # ------------------------------------------------------------------
    # 2x2 blocks for g, omega, B, S, I, h on a given root plane
    # ------------------------------------------------------------------

    def g_block(self, i: int, j: int) -> np.ndarray:
        """
        Metric block on the (i, j) root plane in the basis (E_x^{(ij)}, E_y^{(ij)}).

        g_block = c_ij * I_2
        """
        c_ij = float(self.c[i, j])
        return c_ij * np.eye(2)

    def omega_block(self, i: int, j: int) -> np.ndarray:
        """
        Symplectic block on the (i, j) root plane in the basis (E_x^{(ij)}, E_y^{(ij)}).

        omega_block(E_x, E_y) = delta_ij, represented as

            omega_block = delta_ij * J0

        where J0 = [[0, 1], [-1, 0]].
        """
        delta_ij = float(self.delta[i, j])
        return delta_ij * J0

    def B_block(self, i: int, j: int) -> np.ndarray:
        """
        Fisher tensor block B|_{(ij)} on the (i, j) root plane.

        We enforce the defining relation

            g(E_x, B E_y) = omega(E_x, E_y)

        in the ordered basis (E_x, E_y). With g_block = c_ij * I,
        omega_block(E_x, E_y) = delta_ij, and

            beta_ij = log(lambda_i / lambda_j),
            c_ij    = (lambda_i - lambda_j) / (log lambda_i - log lambda_j),

        we have delta_ij = beta_ij * c_ij and hence

            B_block = beta_ij * J0.

        This choice satisfies B^2 = -Lambda with Lambda positive definite,
        and is consistent with the Kähler untwisting construction.
        """
        beta_ij = float(self.beta[i, j])
        return beta_ij * J0

    def S_block(self, i: int, j: int) -> np.ndarray:
        """
        Positive part S|_{(ij)} = sqrt(-B^2)|_{(ij)} = |beta_ij| I_2.
        """
        beta_ij = float(self.beta[i, j])
        return abs(beta_ij) * np.eye(2)

    def I_block(self, i: int, j: int) -> np.ndarray:
        """
        Almost complex structure block I|_{(ij)} = S^{-1} B.

        In the basis (E_x, E_y) this is

            I_block = sign(beta_ij) * J0.

        It satisfies I^2 = -I_2 on the root plane.
        """
        beta_ij = float(self.beta[i, j])
        if beta_ij == 0.0:
            raise ValueError("beta_ij is zero; I_block is ill defined (degenerate spectrum).")
        return np.sign(beta_ij) * J0

    def h_block(self, i: int, j: int) -> np.ndarray:
        """
        Kähler metric block h|_{(ij)} = g(S·, ·).

        In the basis (E_x, E_y) this is

            h_block = w_ij * I_2

        with w_ij = |beta_ij| c_ij = |lambda_i - lambda_j|.
        """
        w_ij = float(self.w[i, j])
        return w_ij * np.eye(2)

    # ------------------------------------------------------------------
    # Convenience: pack a full block dictionary
    # ------------------------------------------------------------------

    def blocks(self, i: int, j: int) -> Dict[str, np.ndarray]:
        """
        Return all 2x2 blocks for the (i, j) root plane as a dict:

            {
              "g": g_block,
              "omega": omega_block,
              "B": B_block,
              "S": S_block,
              "I": I_block,
              "h": h_block,
            }
        """
        return {
            "g": self.g_block(i, j),
            "omega": self.omega_block(i, j),
            "B": self.B_block(i, j),
            "S": self.S_block(i, j),
            "I": self.I_block(i, j),
            "h": self.h_block(i, j),
        }
