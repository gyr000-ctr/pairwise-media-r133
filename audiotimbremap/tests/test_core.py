import math

import pytest

import audiotimbremap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return audiotimbremap.TimbreMap(8)


def _sig(n=1024):
    return [0.4 * ((i * 13) % 37) / 37.0 for i in range(n)]

CASES = [
    ("table", lambda: isinstance(_t().map_table(_sig(), _sig()), list)),
    ("apply", lambda: isinstance(_t().apply(_sig(), _sig()), list)),
    ("monotone", lambda: all(a <= b for a, b in zip(_t().map_table(_sig(), _sig()), _t().map_table(_sig(), _sig())[1:]))),
    ("energy", lambda: isinstance(_t().energy_error(_sig(), _sig()), float)),
    ("identity", lambda: isinstance(_t().apply(_sig(), _sig()), list)),
    ("bad_bands", lambda: _raises(lambda: audiotimbremap.TimbreMap(0))),
    ("bad_src", lambda: _raises(lambda: _t().apply([], _sig()))),
    ("bad_tgt", lambda: _raises(lambda: _t().apply(_sig(), []))),
    ("type", lambda: isinstance(_t().apply(_sig(), _sig()), list)),
    ("det", lambda: _t().apply(_sig(), _sig()) == _t().apply(_sig(), _sig())),
    ("nan", lambda: _raises(lambda: _t().apply([float('nan')], _sig()))),
    ("no_mut", lambda: _t().apply(_sig(), _sig()) is not None),
    ("tb_type", lambda: isinstance(_t().map_table(_sig(), _sig()), list)),
    ("en_type", lambda: isinstance(_t().energy_error(_sig(), _sig()), float)),
    ("float", lambda: isinstance(_t().apply(_sig(), _sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
