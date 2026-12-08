"""Actividad 1 · Difusión estacionaria 1D: verificación y caso físico.

1. Caso manufacturado u = sin(πx): estudio de convergencia en seis mallas.
2. Caso físico: suelo de un hábitat lunar (regolito + suelo de aluminio
   con un cable de potencia embebido).

Ejecutar desde la raíz del repo:  python examples/activity1_diffusion.py
"""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from minipde.linear_solvers import solve_linear_system
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    assemble_diffusion_1d,
    boundary_fluxes,
    global_balance_defect,
)
from minipde.verification import l2_error, max_error, observed_order, relative_residual

ROOT = Path(__file__).resolve().parent.parent  # raíz del repo (minipde-starter/)
FIG_DIR = ROOT / "figures"  # minipde-starter/figures/

# --- Caso manufacturado (deducido a mano) ---
L = 1.0
H_C = 1.0
U0 = 0.0  # u(0) = sin(0) = 0
U_INF = -np.pi  # despejado de la condición de Robin
SIZES = (21, 41, 81, 161, 321, 641)


def u_exact(x):
    return np.sin(np.pi * x)  # la u que elegimos


def k_func(x):
    return np.ones_like(x)  # k = 1 en todas partes


def q_func(x):
    return np.pi**2 * np.sin(np.pi * x)  # q = −(k·u′)′


# --- Caso físico: suelo de un hábitat lunar ---
# constantes con unidade (grosores, k de cada capa,
#       potencia del cable por m² de suelo, u0, h_c y u_inf de la cabina)

FLOOR_T_REG = 1.0  # grosor del regolito bajo el suelo [m]
FLOOR_T_AL = 0.005  # grosor del suelo de aluminio [m]
FLOOR_L = FLOOR_T_REG + FLOOR_T_AL  # longitud del dominio [m]

FLOOR_K_REG = 0.01  # conductividad del regolito [W/(m·K)]
FLOOR_K_AL = 120.0  # conductividad del aluminio 2219 [W/(m·K)]

FLOOR_Q_AREA = 5.0  # pérdidas del cable por m² de suelo [W/m²]
FLOOR_Q_VOL = FLOOR_Q_AREA / FLOOR_T_AL  # pérdidas del cable repartidas en el aluminio [W/m³]

FLOOR_U0 = 250.0  # regolito a ~1 m de profundidad (Dirichlet) [K]
FLOOR_H_C = 4.0  # convección natural del aire de la cabina [W/(m²·K)]
FLOOR_U_INF = 293.0  # aire de la cabina, 20 °C [K]

FLOOR_H = 0.001  # paso de malla deseado [m]
FLOOR_N = round(FLOOR_L / FLOOR_H) + 1  # nodos de la malla (1006)


def q_floor(x):
    """Fuente por tramos: pérdidas del cable repartidas en el aluminio [W/m³].

    El nodo que cae en la interfaz regolito-aluminio toma la media de los dos
    lados (Q/2), para que su celda aporte media celda de fuente. Se compara con
    un margen de h/2 para no depender del redondeo de la posición del nodo.
    """
    h = x[1] - x[0]
    return np.where(
        x < FLOOR_T_REG - h / 2,
        0.0,  # regolito
        np.where(x > FLOOR_T_REG + h / 2, FLOOR_Q_VOL, FLOOR_Q_VOL / 2),  # aluminio / interfaz
    )


def k_floor(x):
    """Conductividad por tramos: regolito y suelo de aluminio [W/(m·K)].

    El nodo que cae en la interfaz se asigna al aluminio, con el mismo margen
    de h/2 que q_floor, para que k y q traten igual ese nodo.
    """
    h = x[1] - x[0]
    return np.where(x < FLOOR_T_REG - h / 2, FLOOR_K_REG, FLOOR_K_AL)


# --- Resolución ---
def solve_case(x, k, q, u0, h_c, u_inf, method="dense_direct"):
    """Ensambla y resuelve A·U = b; devuelve U, A y b."""
    A, b = assemble_diffusion_1d(x, k, q, u0, h_c, u_inf)
    U = solve_linear_system(A, b, method=method).x
    return U, A, b


# --- Estudio de convergencia (caso manufacturado) ---
def convergence_study(sizes):
    """Resuelve el caso manufacturado en cada malla y devuelve los resultados."""
    hs, max_errors, l2_errors, residuals, defects, thomas_diffs = [], [], [], [], [], []
    mallas, temps = [], []
    for N in sizes:
        # malla → k y q en los nodos → ensamblar → resolver
        x = uniform_grid(0, L, N)
        K = k_func(x)
        Q = q_func(x)
        U, A, b = solve_case(x, K, Q, U0, H_C, U_INF)
        U_thomas, _, _ = solve_case(x, K, Q, U0, H_C, U_INF, method="thomas")
        mallas.append(x)
        temps.append(U)
        # guardar h en hs
        h = x[1] - x[0]
        hs.append(h)
        # errores L∞ y L2
        max_errors.append(max_error(U, u_exact(x)))
        l2_errors.append(l2_error(U, u_exact(x), h))
        # residuo ‖b − AU‖/‖b‖
        residuals.append(relative_residual(A, U, b))
        # defecto del balance
        defects.append(global_balance_defect(x, K, Q, U, H_C, U_INF))
        # diferencia con thomas
        thomas_diffs.append(max_error(U, U_thomas))

    return {
        "sizes": sizes,
        "hs": hs,
        "max_errors": max_errors,
        "l2_errors": l2_errors,
        "p_max": observed_order(hs, max_errors),
        "p_l2": observed_order(hs, l2_errors),
        "residuals": residuals,
        "defects": defects,
        "thomas_diffs": thomas_diffs,
        "mallas": mallas,
        "temps": temps,
    }


def print_convergence_table(results):
    """Imprime la tabla N, h, errores, órdenes, residuo, balance y Thomas."""
    print(
        f"{'N':>5s} {'h':>10s} {'E_inf':>10s} {'E_L2':>10s} {'p_inf':>8s} {'p_L2':>8s} "
        f"{'residuo':>10s} {'balance':>10s} {'dif.Thomas':>10s}"
    )
    for i, N in enumerate(results["sizes"]):
        p_max = "-" if i == 0 else f"{results['p_max'][i - 1]:.4f}"
        p_l2 = "-" if i == 0 else f"{results['p_l2'][i - 1]:.4f}"
        print(
            f"{N:5d} {results['hs'][i]:10.5f} "
            f"{results['max_errors'][i]:10.3e} {results['l2_errors'][i]:10.3e} "
            f"{p_max:>8s} {p_l2:>8s} "
            f"{results['residuals'][i]:10.1e} {results['defects'][i]:10.1e} "
            f"{results['thomas_diffs'][i]:10.1e}"
        )


# --- Caso físico ---
def physical_case(n):
    """Resuelve el suelo del hábitat en una malla de n nodos."""
    x = uniform_grid(0, FLOOR_L, n)
    k = k_floor(x)
    q = q_floor(x)
    U, A, b = solve_case(x, k, q, FLOOR_U0, FLOOR_H_C, FLOOR_U_INF)
    residual = relative_residual(A, U, b)
    defect = global_balance_defect(x, k, q, U, FLOOR_H_C, FLOOR_U_INF)
    F_boundaries = boundary_fluxes(x, k, q, U, FLOOR_H_C, FLOOR_U_INF)
    return {
        "x": x,
        "U": U,
        "residual": residual,
        "defect": defect,
        "F_L": F_boundaries[0],
        "F0": F_boundaries[1],
    }


def print_physical_case(floor):
    """Imprime los resultados del caso físico: verificación y reparto del calor."""
    print("\nCaso físico: suelo de un hábitat lunar")
    print(f"  nodos: {FLOOR_N}, h = {FLOOR_H * 1000:.1f} mm")
    print(f"  residuo relativo:      {floor['residual']:.3e}")
    print(f"  defecto de balance:    {floor['defect']:.3e} W/m²")
    print(f"  F_L (hacia la cabina): {floor['F_L']:.4f} W/m²")
    print(f"  F0  (en x = 0):        {floor['F0']:.4f} W/m²")
    print(
        f"  F_L - F0:              {floor['F_L'] - floor['F0']:.4f} W/m²"
        f"  (calor del cable: {FLOOR_Q_AREA} W/m²)"
    )
    print(f"  u(L) (superficie del suelo): {floor['U'][-1]:.2f} K")
    print(f"  a la cabina:   {100 * floor['F_L'] / FLOOR_Q_AREA:.1f} %")
    print(f"  al regolito:   {100 * -floor['F0'] / FLOOR_Q_AREA:.1f} %")


# --- Visualización ---
def plot_convergence(results):
    """Figura log-log de E∞ y E_L2 frente a h con la referencia h²."""
    hs = np.asarray(results["hs"])
    plt.figure()
    plt.loglog(hs, results["max_errors"], "o-", label=r"$E_\infty$")
    plt.loglog(hs, results["l2_errors"], "s-", label=r"$E_{L^2}$")
    plt.loglog(hs, hs**2, "--", label=r"$h^2$ (referencia)")  # C = 1
    plt.xticks(hs, [f"{h:.2g}" for h in hs])  # marcas en las h del estudio
    plt.minorticks_off()  # sin marcas secundarias (evita el solapamiento)
    plt.xlabel(r"$h$ (m)")
    plt.ylabel(r"error $\|U - u\|$ (K)")
    plt.legend()
    plt.savefig(FIG_DIR / "convergencia_loglog.pdf")
    plt.close()


def plot_manufactured_solution(results):
    """Figura U numérica frente a u exacta en la malla más gruesa."""
    x, U = results["mallas"][0], results["temps"][0]
    malla_fina = uniform_grid(0, L, 500)
    plt.figure()
    plt.plot(malla_fina, u_exact(malla_fina), label=r"$u(x)$ exacta")
    plt.plot(x, U, "o", label=rf"$U_i$ numérica ($N = {x.size}$)")
    plt.vlines(x, 0, U, linestyles="dashed", colors="C1", linewidth=0.8)
    plt.xlabel(r"$x$ (m)")
    plt.ylabel(r"$u$ (K)")
    plt.legend()
    plt.savefig(FIG_DIR / "solucion_manufacturada.pdf")
    plt.close()


def plot_physical_case(x, U):
    """Figura del perfil de temperatura en el suelo del hábitat."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(x, U)
    ax1.axvspan(FLOOR_T_REG, FLOOR_L, alpha=0.2, label="aluminio")
    ax1.set_xlabel(r"$x$ (m)")
    ax1.set_ylabel(r"$u$ (K)")
    ax1.set_title("(a) dominio completo")
    ax1.legend()
    ax2.plot(x, U, "o-")
    ax2.set_xlim(FLOOR_L - 0.02, FLOOR_L)
    ventana = x >= FLOOR_L - 0.02  # True para los nodos que caen en el zoom
    ax2.set_ylim(U[ventana].min() - 0.05, U[ventana].max() + 0.05)
    ax2.axvspan(FLOOR_T_REG, FLOOR_L, alpha=0.2, label="aluminio")
    ax2.set_xticks([FLOOR_L - 0.02, FLOOR_L - 0.01, FLOOR_T_REG, FLOOR_L])
    ax2.set_xticklabels([f"{v:.3f}" for v in ax2.get_xticks()])
    ax2.set_xlabel(r"$x$ (m)")
    ax2.set_ylabel(r"$u$ (K)")
    ax2.set_title("(b) detalle de la interfaz")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "caso_fisico_suelo.pdf")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)

    # 1. caso manufacturado: estudio, tabla y figuras
    results = convergence_study(SIZES)
    print_convergence_table(results)
    plot_convergence(results)
    plot_manufactured_solution(results)

    # 2. caso físico: resolver, residuo, balance, reparto de calor y figura
    floor = physical_case(FLOOR_N)
    print_physical_case(floor)
    plot_physical_case(floor["x"], floor["U"])


if __name__ == "__main__":
    main()
