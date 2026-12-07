"""Actividad 1 · Estudio de convergencia con solución manufacturada.

u = sin(πx)

Ejecutar desde la raíz del repo:  python examples/activity1_diffusion.py
"""

import numpy as np

from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import assemble_diffusion_1d
from minipde.verification import max_error, observed_order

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
hs, errors = [], []
for N in sizes:
    # malla → k y q en los nodos → ensamblar → resolver
    x = uniform_grid(0, L, N)
    k_N = k_func(x)
    q_N = q_func(x)
    A, b = assemble_diffusion_1d(x, k_N, q_N, U0, H_C, U_INF)
    U = np.linalg.solve(A, b)
    # guardar h en hs y el error L∞ en errors (con max_error)
    h = x[1] - x[0]
    hs.append(h)
    errors.append(max_error(U, u_exact(x)))

p = observed_order(hs, errors)
print("N, h, E_inf, p")
for i, N in enumerate(sizes):
    print(N, hs[i], errors[i], "-" if i == 0 else p[i - 1])
