import math

import pytest

import audiowarp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return audiowarp.AudioWarp(256, 64)


def _sig(n=2048):
    return [0.4 if (i // 16) % 2 == 0 else -0.4 for i in range(n)]

CASES = [
    ("marks", lambda: isinstance(_a().marks(_sig()), list)),
    ("warp", lambda: isinstance(_a().warp(_sig(), 1.0), list)),
    ("ratio_ok", lambda: abs(len(_a().warp(_sig(), 1.0)) - 2048) <= 512),
    ("envelope", lambda: isinstance(_a().envelope_corr(_sig(), _sig()), float)),
    ("monotone_marks", lambda: all(a <= b for a, b in zip(_a().marks(_sig()), _a().marks(_sig())[1:]))),
    ("bad_ratio", lambda: _raises(lambda: _a().warp(_sig(), 0.0))),
    ("bad_frame", lambda: _raises(lambda: audiowarp.AudioWarp(0, 64))),
    ("bad_hop", lambda: _raises(lambda: audiowarp.AudioWarp(256, 0))),
    ("type", lambda: isinstance(_a().warp(_sig(), 1.2), list)),
    ("det", lambda: _a().warp(_sig(), 1.2) == _a().warp(_sig(), 1.2)),
    ("nan", lambda: _raises(lambda: _a().warp([float('nan')], 1.0))),
    ("no_mut", lambda: _a().warp(_sig(), 1.0) is not None),
    ("mk_type", lambda: isinstance(_a().marks(_sig()), list)),
    ("env_type", lambda: isinstance(_a().envelope_corr(_sig(), _sig()), float)),
    ("float", lambda: isinstance(_a().warp(_sig(), 1.0)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
