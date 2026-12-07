import numpy as np
import pytest

from minipde.mesh import check_uniform_grid_1d, uniform_grid


def test_grid():
    x = uniform_grid(-1, 2, 7)
    assert x.size == 7 and np.allclose(np.diff(x), 0.5)


@pytest.mark.parametrize("a,b,n", [(0, 1, 1), (1, 0, 5), (1, 1, 5)])
def test_bad_grid(a, b, n):
    with pytest.raises(ValueError):
        uniform_grid(a, b, n)


def test_check_uniform_grid_1d_correct():
    x, h = check_uniform_grid_1d(uniform_grid(0, 1, 5))
    assert x.size == 5 and np.isclose(h, 0.25)


@pytest.mark.parametrize(
    "x", [[[0, 1], [2, 3]], [0.0], [0, np.nan, 1], [0, 0.5, 0.3], [0, 0.1, 0.5]]
)
def test_check_uniform_grid_1d_incorrect(x):
    with pytest.raises(ValueError):
        check_uniform_grid_1d(x)
