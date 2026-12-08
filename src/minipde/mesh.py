"""One-dimensional mesh utilities."""

import numpy as np


def uniform_grid(a: float, b: float, n: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer")
    if n < 2 or not np.isfinite(a) or not np.isfinite(b) or b <= a:
        raise ValueError("require finite a < b and n >= 2")
    return np.linspace(a, b, n, dtype=float)


def check_uniform_grid_1d(x, min_nodes=2):
    """Comprueba que x es una malla 1D uniforme y devuelve (x, h).

    Cada error explica qué falla y por qué es necesario.
    """
    x = np.asarray(x, float)
    # 1D
    if x.ndim != 1:
        raise ValueError("Invalid grid: Must be 1D to match the problem")
    # al menos 3 nodos
    if x.size < min_nodes:
        raise ValueError(
            f"Invalid grid: {x.size} nodes, but at least {min_nodes} are needed for the method to work"
        )
    # sin nan ni inf
    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Invalid grid: -Not a Number(NaN) or Inf- inside the grid that can cause errors"
        )
    # nodos en orden estrictamente creciente
    dx = np.diff(x)
    if np.any(dx <= 0):
        raise ValueError("Invalid grid: Nodes must be strictly increasing")
    # separaciones iguales (con tolerancia por redondeo)
    if not np.allclose(dx, dx[0], rtol=1e-12, atol=1e-14):
        raise ValueError("Invalid grid: All separations -h- must be equal")

    return x, float(dx[0])
