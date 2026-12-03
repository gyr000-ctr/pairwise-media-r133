import math

import pytest

import audiotransientmap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return audiotransientmap.TransientMap()


def _sig(n=2048):
    return [0.8 if i % 512 < 8 else 0.05 for i in range(n)]

CASES = [
    ("detect", lambda: isinstance(_t().detect(_sig()), list)),
    ("warp", lambda: isinstance(_t().warp(_sig(), [0, 600, 1200]), list)),
    ("monotone", lambda: isinstance(_t().monotone(), bool)),
    ("energy", lambda: isinstance(_t().energy_error(_sig(), [0, 600]), float)),
    ("length", lambda: isinstance(_t().length_of([0, 600]), int)),
    ("bad_targets", lambda: _raises(lambda: _t().warp(_sig(), []))),
    ("bad_input", lambda: _raises(lambda: _t().warp([], [0]))),
    ("bad_decreasing", lambda: _raises(lambda: _t().warp(_sig(), [600, 100]))),
    ("type", lambda: isinstance(_t().detect(_sig()), list)),
    ("det", lambda: _t().detect(_sig()) == _t().detect(_sig())),
    ("nan", lambda: _raises(lambda: _t().detect([float('nan')]))),
    ("no_mut", lambda: _t().warp(_sig(), [0, 600]) is not None),
    ("wr_type", lambda: isinstance(_t().warp(_sig(), [0, 600]), list)),
    ("en_type", lambda: isinstance(_t().energy_error(_sig(), [0, 600]), float)),
    ("float", lambda: isinstance(_t().warp(_sig(), [0, 600])[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
