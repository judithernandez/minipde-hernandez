import numpy as np
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import assemble_diffusion_1d


def test_linear_profile_is_exact():
    """k = 1, q = 0 → la solución es una recta: las DF no tienen error de truncamiento."""
    # 1. crear malla, k y q
    x = uniform_grid(0, 1, 5)          # L = 1, 5 nodos
    k = np.ones_like(x)                # k = 1 en todos los nodos
    q = np.zeros_like(x)               # sin fuente

    # 2. ensamblar y resolver
    A, b = assemble_diffusion_1d(x, k, q, u0=100, h_c=1, u_inf=20)
    U = np.linalg.solve(A, b)
    # 3. assert: U ≈ 100 − 40·x en todos los nodos
    assert np.allclose(U,100 - 40 * x) 
    
    
from minipde.models.diffusion_stationary import harmonic_mean   # ← arriba, con los otros imports


def test_boundary_rows():
    """Fila 0 = Dirichlet; última fila = Robin con media celda."""
    x = uniform_grid(0, 1, 5)                  # h = 0.25
    h = x[1] - x[0]
    k = np.array([1.0, 2.0, 3.0, 4.0, 5.0])    # k variable: así se comprueba también k_half
    q = np.ones_like(x)
    u0, h_c, u_inf = 7.0, 2.0, 3.0             # valores "raros" para que no coincidan por casualidad

    A, b = assemble_diffusion_1d(x, k, q, u0, h_c, u_inf)

    # Dirichlet (fila 0): 1·U0 = u0
    # la fila 0 de A es [1, 0, 0, 0, 0]
    assert np.allclose(A[0], [1, 0, 0, 0, 0])
    # b[0] vale u0
    assert np.isclose(b[0], u0)

    # Robin (última fila): −k_{N−½}·U_{N−1} + (k_{N−½} + h_c·h)·U_N = h²·q_N/2 + h_c·h·u∞
    k_last = harmonic_mean(k[-2], k[-1])       # k en la última interfaz (entre 4 y 5)
    # A[-1, -2]
    assert np.isclose(A[-1, -2], -k_last)
    # A[-1, -1]
    assert np.isclose(A[-1, -1], k_last+h_c*h)
    # b[-1]
    assert np.isclose(b[-1],  h**2*q[-1]/2+h_c*h*u_inf)