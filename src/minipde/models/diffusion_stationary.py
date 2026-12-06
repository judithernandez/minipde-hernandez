"""Difusión estacionaria 1D: -(k u')' = q en (0, L).

Condiciones de contorno: Dirichlet en x = 0 y Robin en x = L.
Discretización conservativa con flujos en los puntos medios.
"""

import numpy as np
from minipde.mesh import check_uniform_grid_1d


def harmonic_mean(a, b):
    """Media armónica elemento a elemento: k en las interfaces."""
    # 1
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return 2*a*b/(a+b)


def assemble_diffusion_1d(x, k, q, u0, h_c, u_inf):
    """Ensambla el sistema A·U = b.

    x      : nodos de la malla (uniforme)
    k, q   : arrays con k(x_i) y q(x_i) en cada nodo
    u0     : temperatura fija en x = 0 (Dirichlet)
    h_c    : coeficiente de convección en x = L (Robin)
    u_inf  : temperatura del aire (Robin)
    """
    # 2: validar y h (mensajes que digan qué falla y por qué)
    # TODO: validar k, q (tamaño, k > 0, sin nan) y h_c >= 0
    x, h = check_uniform_grid_1d(x, min_nodes=3)
    # 3: n
    n = x.size
    # 4: k_half
    k = np.asarray(k, float)
    q = np.asarray(q, float)
    k_half = harmonic_mean(k[:-1],k[1:])
    # 5: A = matriz n×n de ceros, b = vector de n ceros
    A = np.zeros((n,n))
    b = np.zeros(n)
    
    # 6: fila 0 → Dirichlet
    A[0, 0] = 1
    b[0] = u0
    
    # 7: filas interiores i = 1 … n-2 (primero con un bucle for)
    for i in range(1, n - 1):
        A[i,i-1] = -k_half[i-1]
        A[i,i] = k_half[i-1] +  k_half[i]
        A[i,i+1] = -k_half[i]
        
        b[i]=h**2 * q[i]
        
    # 8: fila n-1 → Robin
    A[-1, -2] = -k_half[-1]
    A[-1,-1] = k_half[-1]+h_c*h
    b[-1] = q[-1]*h**2/2 + h_c*h*u_inf
    
    return A, b