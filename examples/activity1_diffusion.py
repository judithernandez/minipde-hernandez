"""Actividad 1 · Estudio de convergencia con solución manufacturada.

u = sin(πx)

Ejecutar desde la raíz del repo:  python examples/activity1_diffusion.py
"""

import numpy as np

from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import assemble_diffusion_1d
from minipde.verification import l2_error, max_error, observed_order, relative_residual

# --- Caso manufacturado (deducido a mano) ---
L = 1.0
H_C = 1.0
U0 = 0.0  #  u(0) (sin(0) = 0)
U_INF = -np.pi  # despejado de la condición de Robin


def u_exact(x):
    return np.sin(np.pi * x)  # la u que elegimos


def k_func(x):
    return np.ones_like(x)  # k=1 en todas partes


def q_func(x):
    return np.pi**2 * np.sin(np.pi * x)  # q = −(k·u′)′


# --- Estudio de convergencia ---
sizes = (21, 41, 81, 161)
hs, max_errors, l2_errors, residuals = [], [], [], []
for N in sizes:
    # malla → k y q en los nodos → ensamblar → resolver
    x = uniform_grid(0, L, N)
    k_N = k_func(x)
    q_N = q_func(x)
    A, b = assemble_diffusion_1d(x, k_N, q_N, U0, H_C, U_INF)
    U = np.linalg.solve(A, b)
    # guardar h en hs y el error L∞ y L2 en errors (con max_error, l2_error)
    h = x[1] - x[0]
    hs.append(h)
    max_errors.append(max_error(U, u_exact(x)))
    l2_errors.append(l2_error(U, u_exact(x), h))
    residuals.append(relative_residual(A, U, b))

p_max = observed_order(hs, max_errors)
p_l2 = observed_order(hs, l2_errors)
print("N, h, E_inf, E_L2, p_max, p_l2, residual")
for i, N in enumerate(sizes):
    print(
        N,
        hs[i],
        max_errors[i],
        l2_errors[i],
        "-" if i == 0 else p_max[i - 1],
        "-" if i == 0 else p_l2[i - 1],
        residuals[i],
    )
