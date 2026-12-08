"""Difusión estacionaria 1D: -(k u')' = q en (0, L).

Condiciones de contorno: Dirichlet en x = 0 y Robin en x = L.
Discretización conservativa con flujos en los puntos medios.
"""

import numpy as np
from numpy.typing import ArrayLike

from minipde.boundary_conditions import check_dirichlet, check_robin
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

    # validar u0, h_c y u_inf
    u0 = check_dirichlet(u0)
    h_c, u_inf = check_robin(h_c, u_inf)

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


def _boundary_fluxes(h, k, q, u, h_c, u_inf):
    """Flujos de calor en los extremos x = 0 y x = L (sin validar entradas).

    Uso interno: las funciones públicas validan antes de llamarla.
    Ver boundary_fluxes para el significado y el convenio de signos.
    """
    # x = L: el flujo lo fija la condición de Robin
    F_L = h_c * (u[-1] - u_inf)

    # x = 0: flujo en la interfaz h/2, trasladado a x = 0 con la media celda
    k_half = harmonic_mean(k[0], k[1])
    F0 = -k_half * (u[1] - u[0]) / h - q[0] * h / 2

    return F_L, F0


def boundary_fluxes(x, k, q, u, h_c, u_inf):
    """Calcula los flujos de calor en los dos extremos del dominio.

    Convenio de signos: un flujo positivo es calor que avanza en el sentido
    de +x. Así, F_L > 0 es calor que sale por x = L hacia el fluido (Robin)
    y F0 < 0 es calor que sale por x = 0 (Dirichlet). En el estacionario,
    F_L - F0 es el calor total generado por la fuente q.

    En x = L el flujo lo da la condición de Robin. En x = 0 se calcula con
    la ley de Fourier en la primera interfaz (x = h/2) y se traslada a x = 0
    con el balance de la media celda: F0 = F_{1/2} - q_0·h/2.

    Args:
        x (array_like): nodos de la malla uniforme [m].
        k (array_like): conductividad térmica en cada nodo [W/(m·K)].
        q (array_like): fuente de calor en cada nodo [W/m³].
        u (array_like): solución numérica en cada nodo [K].
        h_c (float): coeficiente de convección en x = L [W/(m²·K)].
        u_inf (float): temperatura del fluido en x = L [K].

    Returns:
        tuple[float, float]: (F_L, F0), flujos en x = L y en x = 0 [W/m²].

    Raises:
        ValueError: si la malla, k, q o los datos de Robin no son válidos.
    """
    # validar malla y sacar h
    x, h = check_uniform_grid_1d(x, min_nodes=3)

    # validar robin
    h_c, u_inf = check_robin(h_c, u_inf)

    # u; k y q con validación
    n = x.size
    u = np.asarray(u, float)
    k, q = _check_k_and_q(n, k, q)

    return _boundary_fluxes(h, k, q, u, h_c, u_inf)


def global_balance_defect(
    x: ArrayLike, k: ArrayLike, q: ArrayLike, u: ArrayLike, h_c: float, u_inf: float
):
    """Calcula el defecto de balance global: |F_L - F_0 - Q_generated|.

    Args:
        x (array_like): nodos de la malla uniforme.
        k (array_like): conductividad térmica en cada nodo.
        q (array_like): fuente de calor en cada nodo.
        u (array_like): solución numérica en cada nodo.
        h_c (float): coeficiente de convección en x = L.
        u_inf (float): temperatura del aire en x = L.

    Returns:
        float: defecto de balance global. Un valor ≈ 0, del orden del
            redondeo, indica que el esquema conserva la energía.
    """
    # validar malla y sacar h
    x, h = check_uniform_grid_1d(x, min_nodes=3)

    # validar robin
    h_c, u_inf = check_robin(h_c, u_inf)

    # u; k y q con validación
    n = x.size
    u = np.asarray(u, float)
    k, q = _check_k_and_q(n, k, q)

    # flujos en los extremos y calor generado (celdas de h/2 en los extremos)
    F_L, F0 = _boundary_fluxes(h, k, q, u, h_c, u_inf)
    Q_generated = h * q.sum() - h / 2 * q[0] - h / 2 * q[-1]

    return abs(F_L - F0 - Q_generated)
