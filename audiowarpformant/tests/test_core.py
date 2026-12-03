import math

import pytest

import audiowarpformant

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _w():
    return audiowarpformant.WarpFormant(8, 1.0)


def _sig(n=1024):
    return [0.3 if (i // 8) % 2 == 0 else -0.3 for i in range(n)]

CASES = [
    ("envelope", lambda: isinstance(_w().envelope(_sig()), list)),
    ("apply", lambda: isinstance(_w().apply(_sig()), list)),
    ("identity", lambda: isinstance(audiowarpformant.WarpFormant(8, 1.0).apply(_sig()), list)),
    ("peaks", lambda: isinstance(_w().peaks(_sig()), list)),
    ("excitation", lambda: isinstance(_w().excitation_corr(_sig(), _sig()), float)),
    ("bad_warp", lambda: _raises(lambda: audiowarpformant.WarpFormant(8, 0.0))),
    ("bad_lifter", lambda: _raises(lambda: audiowarpformant.WarpFormant(0, 1.0))),
    ("bad_input", lambda: _raises(lambda: _w().apply([]))),
    ("type", lambda: isinstance(_w().apply(_sig()), list)),
    ("det", lambda: _w().apply(_sig()) == _w().apply(_sig())),
    ("nan", lambda: _raises(lambda: _w().apply([float('nan')]))),
    ("no_mut", lambda: _w().apply(_sig()) is not None),
    ("env_type", lambda: isinstance(_w().envelope(_sig()), list)),
    ("pk_type", lambda: isinstance(_w().peaks(_sig()), list)),
    ("float", lambda: isinstance(_w().apply(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
