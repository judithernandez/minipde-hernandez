import numpy as np
import pytest

from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import _check_k_and_q, assemble_diffusion_1d, harmonic_mean


def test_linear_profile_is_exact():
    """k = 1, q = 0 → la solución es una recta: las DF no tienen error de truncamiento."""
    # 1. crear malla, k y q
    x = uniform_grid(0, 1, 5)  # L = 1, 5 nodos
    k = np.ones_like(x)  # k = 1 en todos los nodos
    q = np.zeros_like(x)  # sin fuente

    # 2. ensamblar y resolver
    A, b = assemble_diffusion_1d(x, k, q, u0=100, h_c=1, u_inf=20)
    U = np.linalg.solve(A, b)
    # 3. assert: U ≈ 100 − 40·x en todos los nodos
    assert np.allclose(U, 100 - 40 * x)


def test_boundary_rows():
    """Fila 0 = Dirichlet; última fila = Robin con media celda."""
    x = uniform_grid(0, 1, 5)  # h = 0.25
    h = x[1] - x[0]
    k = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # k variable: así se comprueba también k_half
    q = np.ones_like(x)
    u0, h_c, u_inf = 7.0, 2.0, 3.0  # valores "raros" para que no coincidan por casualidad

    A, b = assemble_diffusion_1d(x, k, q, u0, h_c, u_inf)

    # Dirichlet (fila 0): 1·U0 = u0
    # la fila 0 de A es [1, 0, 0, 0, 0]
    assert np.allclose(A[0], [1, 0, 0, 0, 0])
    # b[0] vale u0
    assert np.isclose(b[0], u0)

    # Robin (última fila): −k_{N−½}·U_{N−1} + (k_{N−½} + h_c·h)·U_N = h²·q_N/2 + h_c·h·u∞
    k_last = harmonic_mean(k[-2], k[-1])  # k en la última interfaz (entre 4 y 5)
    # A[-1, -2]
    assert np.isclose(A[-1, -2], -k_last)
    # A[-1, -1]
    assert np.isclose(A[-1, -1], k_last + h_c * h)
    # b[-1]
    assert np.isclose(b[-1], h**2 * q[-1] / 2 + h_c * h * u_inf)


def test_assembly_interior_rows():
    """Filas interiores: stencil conservativo con k en las interfaces (media armónica)."""
    x = uniform_grid(0, 1, 5)
    h = x[1] - x[0]
    k = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # conductividad, depende del material
    q = np.full_like(x, 3.0)  # q = 3 en todos los nodos
    A, b = assemble_diffusion_1d(x, k, q, 0.0, 1.0, 0.0)

    # 1. tamaño: A es n×n y b tiene n elementos
    n = x.size  # n = 5
    assert A.shape == (n, n)
    assert b.shape == (n,)

    # 2. cada fila interior suma 0  (−k_{i−½} + (k_{i−½}+k_{i+½}) − k_{i+½} = 0)
    assert np.allclose(A[1:-1].sum(axis=1), 0)

    # 3. fila i = 2: los vecinos son −(media armónica) de cada interfaz
    assert np.isclose(A[2, 1], -harmonic_mean(k[1], k[2]))
    assert np.isclose(A[2, 3], -harmonic_mean(k[2], k[3]))

    # 4. lado derecho de las filas interiores: h²·q
    assert np.allclose(b[1:-1], h**2 * q[1:-1])


@pytest.mark.parametrize(
    "k,q",
    [
        ([0, 1, 2, 3, 4], [8, 8, 8, 8, 8]),
        ([-1, 1, 2, 3, 4], [8, 8, 8, 8, 8]),
        ([np.inf, 1, 2, 3, 4], [8, 8, 8, 8, 8]),
        ([np.nan, 1, 2, 3, 4], [8, 8, 8, 8, 8]),
        ([2, 2], [8, 8, 8, 8, 8]),
        ([8, 8, 8, 8, 8], [np.inf, 1, 2, 3, 4]),
        ([8, 8, 8, 8, 8], [np.nan, 1, 2, 3, 4]),
        ([8, 8, 8, 8, 8], [2, 2]),
    ],
)
def test_check_k_and_q_incorrect(k, q):
    """Prueba que _check_k_and_q lanza ValueError si k o q no tienen tamaño n, contienen NaN/Inf, o si algún valor de k es menor o igual que 0."""
    n = 5
    with pytest.raises(ValueError):
        _check_k_and_q(n, k, q)


@pytest.mark.parametrize(
    "k,q", [([8, 8, 8, 8, 8], [0, 1, 2, 3, 4]), ([8, 8, 8, 8, 8], [-1, 1, 2, 3, 4])]
)
def test_check_k_and_q_correct(k, q):
    """Prueba que _check_k_and_q devuelve k y q como np.ndarray si son correctos.

    `q` negativo significa que hay extracción de calor, lo cual es físicamente posible.
    `q`= 0 significa que no hay fuente ni sumidero de calor, lo cual también es físicamente posible.
    """
    n = 5
    k_checked, q_checked = _check_k_and_q(n, k, q)
    assert np.allclose(k_checked, k)
    assert np.allclose(q_checked, q)
    assert isinstance(k_checked, np.ndarray)
    assert isinstance(q_checked, np.ndarray)
