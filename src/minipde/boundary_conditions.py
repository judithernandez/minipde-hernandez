"""Condiciones de contorno para problemas 1D.

Comprobaciones de los datos de las condiciones de Dirichlet y Robin.
Son independientes del modelo: la forma en que cada condición se
ensambla en el sistema lineal depende de la discretización y se
implementa en el módulo de cada modelo.
"""

import numpy as np


def check_dirichlet(u0):
    """Comprueba el valor impuesto en una condición de Dirichlet.

    El valor debe ser finito. No se exige que sea positivo: en casos
    manufacturados o adimensionales puede valer cero o ser negativo.

    Args:
        u0 (float): valor impuesto de la incógnita en la frontera [K].

    Returns:
        float: u0 convertido a float.

    Raises:
        ValueError: si u0 es NaN o infinito.
    """

    # convertir a float
    u0 = float(u0)

    # comprobar que es finito (mensaje que diga qué falla y por qué)
    if not np.isfinite(u0):
        raise ValueError("Invalid Dirichlet value: must be finite (not NaN or Inf)")

    return u0


def check_robin(h_c, u_inf):
    """Comprueba los datos de una condición de Robin (convección).

    Condición: -k u' = h_c (u - u_inf) en la frontera. h_c debe ser
    finito y no negativo; h_c = 0 es válido y corresponde a una frontera
    aislada (Neumann homogénea). u_inf debe ser finito; no se exige que
    sea positivo.

    Args:
        h_c (float): coeficiente de convección [W/(m²·K)].
        u_inf (float): temperatura del fluido exterior [K].

    Returns:
        tuple[float, float]: h_c y u_inf convertidos a float.

    Raises:
        ValueError: si h_c o u_inf son NaN o infinitos, o si h_c < 0.
    """
    # convertir a float
    h_c = float(h_c)
    u_inf = float(u_inf)

    # comprobar que los dos son finitos
    if not np.isfinite(h_c):
        raise ValueError("Invalid Robin value: h_c must be finite (not NaN or Inf)")

    if not np.isfinite(u_inf):
        raise ValueError("Invalid Robin value: u_inf must be finite (not NaN or Inf)")

    # h_c >= 0: con h_c < 0 el calor pasaría del fluido frío a la pared caliente
    if h_c < 0:
        raise ValueError("Invalid Robin value: h_c must be non-negative (h_c >= 0)")

    return h_c, u_inf
