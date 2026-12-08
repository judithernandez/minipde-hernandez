import numpy as np
import pytest

from minipde.boundary_conditions import check_dirichlet, check_robin


@pytest.mark.parametrize("u0", [np.nan, np.inf])
def test_check_dirichlet_incorrect(u0):
    """Prueba que check_dirichlet lanza ValueError si u0 no es finito.

    Un NaN o un Inf impuesto en la frontera entra directamente en b[0] y se
    propaga a todo el sistema lineal, de modo que la solución completa dejaría
    de tener sentido.
    """
    with pytest.raises(ValueError):
        check_dirichlet(u0)


@pytest.mark.parametrize(
    "h_c,u_inf",
    [
        (np.nan, 20.0),
        (np.inf, 20.0),
        (5.0, np.nan),
        (5.0, np.inf),
        (-1.0, 20.0),
    ],
)
def test_check_robin_incorrect(h_c, u_inf):
    """Prueba que check_robin lanza ValueError si h_c o u_inf no son finitos, o si h_c < 0.

    Cada caso rompe una sola comprobación y deja el otro valor correcto. Con
    h_c < 0 el calor pasaría del fluido frío a la pared caliente, lo que
    invierte el signo físico del flujo convectivo.
    """
    with pytest.raises(ValueError):
        check_robin(h_c, u_inf)


@pytest.mark.parametrize("h_c,u_inf", [(0, 20), (5.0, -np.pi)])
def test_check_robin_correct(h_c, u_inf):
    """Prueba que check_robin devuelve h_c y u_inf como float si son correctos.

    `h_c` = 0 es válido: corresponde a una frontera aislada, es decir una
    condición de Neumann homogénea. `u_inf` negativa también lo es, como en el
    caso manufacturado con u_inf = -pi, porque la temperatura puede ser
    adimensional.
    """
    h_c_checked, u_inf_checked = check_robin(h_c, u_inf)
    assert isinstance(h_c_checked, float)
    assert isinstance(u_inf_checked, float)
    assert np.isclose(h_c_checked, h_c)
    assert np.isclose(u_inf_checked, u_inf)


@pytest.mark.parametrize("u0", [0, -5.0])
def test_check_dirichlet_correct(u0):
    """Prueba que check_dirichlet devuelve u0 como float si es correcto.

    No se exige que u0 sea positivo: en casos manufacturados o adimensionales
    la temperatura impuesta puede valer cero o ser negativa.
    """
    u0_checked = check_dirichlet(u0)
    assert isinstance(u0_checked, float)
    assert np.isclose(u0_checked, u0)
