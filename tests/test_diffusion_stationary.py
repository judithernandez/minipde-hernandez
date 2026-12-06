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