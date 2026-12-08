"""Actividad 1 · Estudio de convergencia con solución manufacturada.

u = sin(πx)

Ejecutar desde la raíz del repo:  python examples/activity1_diffusion.py
"""

import numpy as np

from minipde.linear_solvers import thomas
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import assemble_diffusion_1d, harmonic_mean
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
hs, max_errors, l2_errors, residuals, defects, thomas_diffs = [], [], [], [], [], []
for N in sizes:
    # malla → k y q en los nodos → ensamblar → resolver
    x = uniform_grid(0, L, N)
    K = k_func(x)
    Q = q_func(x)
    A, b = assemble_diffusion_1d(x, K, Q, U0, H_C, U_INF)
    U = np.linalg.solve(A, b)
    U_thomas = thomas(np.diag(A, -1), np.diag(A, 0), np.diag(A, 1), b)
    # guardar h en hs,  el error L∞ y L2 y el residuo (|b-AU|/|b|) (con max_error, l2_error, relative_residuals)
    h = x[1] - x[0]
    hs.append(h)
    max_errors.append(max_error(U, u_exact(x)))
    l2_errors.append(l2_error(U, u_exact(x), h))
    residuals.append(relative_residual(A, U, b))
    # defecto balance
    F_L = H_C * (U[-1] - U_INF)
    K_half = harmonic_mean(K[1], K[0])
    F0 = -K_half * (U[1] - U[0]) / h - Q[0] * h / 2
    Q_generated = h * Q.sum() - h / 2 * Q[0] - h / 2 * Q[N - 1]
    defects.append(abs(F_L - F0 - Q_generated))
    # diferencia con thomas
    thomas_diffs.append(max_error(U, U_thomas))

p_max = observed_order(hs, max_errors)
p_l2 = observed_order(hs, l2_errors)
print("N, h, E_inf, E_L2, p_max, p_l2, residual, balance defect, thomas difference")
for i, N in enumerate(sizes):
    print(
        N,
        hs[i],
        max_errors[i],
        l2_errors[i],
        "-" if i == 0 else p_max[i - 1],
        "-" if i == 0 else p_l2[i - 1],
        residuals[i],
        defects[i],
        thomas_diffs[i],
    )
