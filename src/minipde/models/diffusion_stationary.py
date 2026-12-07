"""Difusión estacionaria 1D: -(k u')' = q en (0, L).

Condiciones de contorno: Dirichlet en x = 0 y Robin en x = L.
Discretización conservativa con flujos en los puntos medios.
"""

import numpy as np
from numpy.typing import ArrayLike

from minipde.mesh import check_uniform_grid_1d


def harmonic_mean(a, b):
    """Media armónica elemento a elemento: k en las interfaces."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return 2 * a * b / (a + b)


def _check_k_and_q(n: int, k: ArrayLike, q: ArrayLike):
    """Comprueba los campos nodales k y q y los devuelve como arrays.

    k debe tener un valor finito y positivo en cada nodo (conductividad
    térmica). q debe tener un valor finito en cada nodo; puede ser negativa
    (sumidero de calor).

    Args:
        n (int): número de nodos de la malla.
        k (array_like): conductividad térmica en cada nodo [W/(m·K)].
        q (array_like): fuente de calor por unidad de volumen en cada nodo [W/m³].

    Returns:
        tuple[np.ndarray, np.ndarray]: k y q convertidos a arrays de float.

    Raises:
        ValueError: si k o q no tienen n valores, si contienen NaN o Inf,
            o si algún valor de k es menor o igual que 0.
    """
    k = np.asarray(k, float)
    q = np.asarray(q, float)

    # tamaños de k y q correctos
    if k.shape != (n,):
        raise ValueError(
            f"k tiene forma {k.shape}, pero debe ser ({n},): "
            "se necesita un valor de conductividad en cada nodo de la malla."
        )
    if q.shape != (n,):
        raise ValueError(
            f"q tiene forma {q.shape}, pero debe ser ({n},): "
            "se necesita un valor de la fuente de calor en cada nodo de la malla."
        )

    # finitos k y q
    if not np.all(np.isfinite(k)):
        raise ValueError("Todos los valores de k deben ser finitos (no NaN ni Inf).")
    if not np.all(np.isfinite(q)):
        raise ValueError("Todos los valores de q deben ser finitos (no NaN ni Inf).")

    # k > 0
    if not np.all(k > 0):
        raise ValueError("Todos los valores de k deben ser mayores que 0 (conductividad positiva).")

    return k, q


def assemble_diffusion_1d(x, k, q, u0, h_c, u_inf):
    """Ensambla el sistema A·U = b.

    x      : nodos de la malla (uniforme)
    k, q   : arrays con k(x_i) y q(x_i) en cada nodo
    u0     : temperatura fija en x = 0 (Dirichlet)
    h_c    : coeficiente de convección en x = L (Robin)
    u_inf  : temperatura del aire (Robin)
    """
    # validar malla y sacar h
    x, h = check_uniform_grid_1d(x, min_nodes=3)

    # n, k ,q con validación
    n = x.size
    k, q = _check_k_and_q(n, k, q)

    # TODO: validar h_c, u0 y u_inf

    # k_half: conductividad en las interfaces (media armónica)
    k_half = harmonic_mean(k[:-1], k[1:])

    # A = matriz n×n de ceros, b = vector de n ceros
    A = np.zeros((n, n))
    b = np.zeros(n)

    # fila 0 → Dirichlet
    A[0, 0] = 1
    b[0] = u0

    # filas interiores i = 1 … n-2
    i = np.arange(1, n - 1)
    A[i, i - 1] = -k_half[i - 1]
    A[i, i] = k_half[i - 1] + k_half[i]
    A[i, i + 1] = -k_half[i]
    b[i] = h**2 * q[i]

    # fila n-1 → Robin
    A[-1, -2] = -k_half[-1]
    A[-1, -1] = k_half[-1] + h_c * h
    b[-1] = q[-1] * h**2 / 2 + h_c * h * u_inf

    return A, b
