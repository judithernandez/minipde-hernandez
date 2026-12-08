"""Actividad 1 · Estudio de convergencia con solución manufacturada.

u = sin(πx)

Ejecutar desde la raíz del repo:  python examples/activity1_diffusion.py
"""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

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
mallas, temps = [], []
for N in sizes:
    # malla → k y q en los nodos → ensamblar → resolver
    x = uniform_grid(0, L, N)
    mallas.append(x)
    K = k_func(x)
    Q = q_func(x)
    A, b = assemble_diffusion_1d(x, K, Q, U0, H_C, U_INF)
    U = np.linalg.solve(A, b)
    temps.append(U)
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


ROOT = Path(__file__).resolve().parent.parent  # raíz del repo (minipde-starter/)
FIG_DIR = ROOT / "figures"  # minipde-starter/figures/


plt.figure()
plt.loglog(hs, max_errors, "o-", label=r"$E_\infty$")
plt.loglog(hs, l2_errors, "s-", label=r"$E_{L^2}$")
plt.loglog(hs, np.asarray(hs) ** 2, "--", label=r"$h^2$ (referencia)")  # C = 1
plt.xlabel(r"$h$ (m)")
plt.ylabel(r"error $\|U - u\|$ (K)")
plt.legend()
FIG_DIR.mkdir(exist_ok=True)
plt.savefig(FIG_DIR / "convergencia_loglog.pdf")
plt.close()

plt.figure()
malla_fina = uniform_grid(0, L, 500)
plt.plot(malla_fina, u_exact(malla_fina), label=r"$u(x)$ exacta")
plt.plot(mallas[0], temps[0], "o", label=r"$U_i$ numérica ($N = 21$)")
plt.vlines(mallas[0], 0, temps[0], linestyles="dashed", colors="C1", linewidth=0.8)
plt.xlabel(r"$x$ (m)")
plt.ylabel(r"$u$ (K)")
plt.legend()
FIG_DIR.mkdir(exist_ok=True)  # la crea si no existe
plt.savefig(FIG_DIR / "solucion_manufacturada.pdf")
plt.close()
