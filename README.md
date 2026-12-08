# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q

## Ejemplos
```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


### v0.4.1 - Ecuaciones y sistemas no lineales

Se añaden:
- `newton_scalar`: Newton escalar con amortiguación;
- `newton_system`: Newton vectorial con Jacobiano analítico o numérico y búsqueda de Armijo;
- un sistema no lineal 2x2;
- el problema `-u'' + lambda u^3 = f` con solución manufacturada;
- pruebas automáticas y monitorización de residuo, incremento y amortiguación.

Ejecute:
```powershell
python examples/nonlinear_scalar_demo.py
python examples/nonlinear_system_demo.py
python examples/nonlinear_poisson_1d.py
python -m pytest -q
```

## Actividad 1 · Difusión estacionaria con conductividad variable

Autora: Judith Hernández i Ribé. Versión evaluada: etiqueta `actividad1-v1.0`.

Resuelve $-(k\,u')' = q$ en $(0, L)$ con Dirichlet en $x = 0$ y Robin (convección) en
$x = L$, mediante una discretización conservativa con flujos en los puntos medios y media
armónica de $k$ en las interfaces.

### Archivos de la actividad

| Archivo | Contenido |
|---|---|
| `src/minipde/models/diffusion_stationary.py` | Ensamblaje de $A\,U = b$, media armónica, flujos en los extremos y balance global |
| `src/minipde/boundary_conditions.py` | Comprobación de los datos de Dirichlet y Robin |
| `src/minipde/mesh.py` | Malla uniforme y su comprobación |
| `src/minipde/verification.py` | Errores $L^\infty$ y $L^2$, orden observado y residuo |
| `examples/activity1_diffusion.py` | Caso manufacturado (estudio de convergencia) y caso físico (suelo de un hábitat lunar) |
| `tests/test_diffusion_stationary.py`, `tests/test_boundary_conditions.py`, `tests/test_mesh.py` | Tests automatizados |
| `reports/actividad1.pdf` | Informe técnico |

### Reproducir los resultados

Desde la raíz del repositorio, en macOS o Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python examples/activity1_diffusion.py
```

En Windows (PowerShell), la activación es `.venv\Scripts\Activate.ps1`; el resto de órdenes es
igual.

`pytest -q` ejecuta los 50 tests. El script imprime la tabla de convergencia (seis mallas) y
los resultados del caso físico, y guarda las figuras en `figures/` (carpeta generada, no
versionada). Para compilar el informe, después de ejecutar el script:

```bash
latexmk -pdf -cd reports/actividad1.tex
```
