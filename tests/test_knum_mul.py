from math import pi

import pytest

from kplot._knum import KNum

e, q, p = KNum(1, 0), KNum(1, pi), KNum(1, 2 * pi)
j = KNum(1, pi / 2)


def close(x, y):
    return (x._r, x._t) == pytest.approx((y._r, y._t))


def test_unit_relations():
    assert close(q * e, q)
    assert close(q * q, p)
    assert close(j * j, q)


def test_distributive():
    a, x, y = KNum(2, 1), KNum(3, 0.5), KNum(1, 2)
    assert close(a * (x + y), a * x + a * y)
    
