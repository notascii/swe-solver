from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

BCType = Literal["periodic"]


def apply_bc(q: np.ndarray, bc: BCType) -> np.ndarray:
    """
    `q` has shape (3, nx+2, ny+2)
    where 1..nx and 1..ny are interior cell indices
    0 and nx+1/ny+1 are boundaries
    """

    nvars, nx_ghosts, ny_ghosts = q.shape
    nx = nx_ghosts - 2
    ny = ny_ghosts - 2
    assert (
        nvars == 3
    ), f"vector of interest shape's first dimension should have size 3, got {q.shape[0]}"

    if bc == "periodic":
        # y-direction periodic BC
        q[:, 0, 1 : ny + 1] = q[:, nx, 1 : ny + 1]  #  left ghost <- right interior
        q[:, nx + 1, 1 : ny + 1] = q[:, 1, 1 : ny + 1]  # right ghost <-  left interior
        # x-direction periodic BC
        q[:, 1 : nx + 1, 0] = q[:, 1 : nx + 1, ny]  # bottom ghost <- top interior
        q[:, 1 : nx + 1, ny + 1] = q[:, 1 : nx + 1, 0]  # top ghost <- bottom interior
        # corners
        q[:, 0, 0] = q[:, nx, ny]
        q[:, nx + 1, ny + 1] = q[:, 1, 1]
        q[:, 0, ny + 1] = q[:, nx, 1]
        q[:, nx + 1, 0] = q[:, 1, ny]

    return q


# ---------------------------------------------------------------------------
# Physical flux functions
# ---------------------------------------------------------------------------


def flux_x(q: np.ndarray, g: float) -> np.ndarray:
    """
    Compute the x-direction physical flux F(q) for the SWE.

    Parameters
    ----------
    q : state array, shape (3, nx, ny) — rows are (h, hu, hv).
    g : gravitational acceleration.

    Returns
    -------
    F : flux array, shape (3, nx, ny).
    """
    h, hu, hv = q[0], q[1], q[2]
    # Protect against dry cells
    h_safe = np.where(h > 0.0, h, 1.0)
    u = np.where(h > 0.0, hu / h_safe, 0.0)
    v = np.where(h > 0.0, hv / h_safe, 0.0)

    F = np.empty_like(q)
    F[0] = hu
    F[1] = hu * u + 0.5 * g * h**2
    F[2] = hu * v
    return F


def flux_y(q: np.ndarray, g: float) -> np.ndarray:
    """
    Compute the y-direction physical flux G(q) for the SWE.

    Parameters
    ----------
    q : state array, shape (3, nx, ny) — rows are (h, hu, hv).
    g : gravitational acceleration.

    Returns
    -------
    G : flux array, shape (3, nx, ny).
    """
    h, hu, hv = q[0], q[1], q[2]
    h_safe = np.where(h > 0.0, h, 1.0)
    u = np.where(h > 0.0, hu / h_safe, 0.0)
    v = np.where(h > 0.0, hv / h_safe, 0.0)

    G = np.empty_like(q)
    G[0] = hv
    G[1] = hv * u
    G[2] = hv * v + 0.5 * g * h**2
    return G


class Stepper(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def step(q: np.ndarray, dx: float, dy: float, dt: float) -> np.ndarray:
        pass

    # ------------------------------------------------------------------
    # Shared utility
    # ------------------------------------------------------------------

    def enforce_positivity(self, q: np.ndarray) -> np.ndarray:
        """Clip water depth to zero to avoid unphysical negative values."""
        q[0] = np.maximum(q[0], 0.0)
        return q


class LFStepper(Stepper):
    """
    Lax-Friedrichs stepper
    """

    def step(
        self,
        q: np.ndarray,
        dx: float,
        dy: float,
        dt: float,
    ) -> np.ndarray:
        q = apply_bc(q, "periodic")

        F = flux_x(q, 9.81)
        G = flux_y(q, 9.81)

        # Neighbour averages (interior only)
        avg = 0.25 * (
            q[:, :-2, 1:-1]  # i-1, j
            + q[:, 2:, 1:-1]  # i+1, j
            + q[:, 1:-1, :-2]  # i,   j-1
            + q[:, 1:-1, 2:]  # i,   j+1
        )

        dFdx = (F[:, 2:, 1:-1] - F[:, :-2, 1:-1]) / (2.0 * dx)
        dGdy = (G[:, 1:-1, 2:] - G[:, 1:-1, :-2]) / (2.0 * dy)

        q_new = q.copy()
        q_new[:, 1:-1, 1:-1] = avg - dt * (dFdx + dGdy)

        return self.enforce_positivity(q_new)
