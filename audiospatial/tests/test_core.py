import math

import pytest

import audiospatial

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return audiospatial.Spatial(48000)


def _src():
    return [((1.0, 0.0, 1.0), [0.5] * 256)]

CASES = [
    ("itd", lambda: isinstance(_s().itd(0.0), float)),
    ("ild", lambda: isinstance(_s().ild(0.0), float)),
    ("render", lambda: isinstance(_s().render(_src()), list)),
    ("front", lambda: abs(_s().ild(1.5707963)) < 0.1),
    ("distance", lambda: abs(_s().attenuation(2.0) - 0.5) < 1e-9),
    ("bad_rate", lambda: _raises(lambda: audiospatial.Spatial(0))),
    ("bad_az", lambda: _raises(lambda: _s().itd(float('nan')))),
    ("bad_dist", lambda: _raises(lambda: _s().attenuation(0.0))),
    ("type", lambda: isinstance(_s().itd(0.5), float)),
    ("det", lambda: _s().render(_src()) == _s().render(_src())),
    ("no_mut", lambda: _s().render(_src()) is not None),
    ("itd_type", lambda: isinstance(_s().itd(0.3), float)),
    ("ild_type", lambda: isinstance(_s().ild(0.3), float)),
    ("att_type", lambda: isinstance(_s().attenuation(1.0), float)),
    ("float", lambda: isinstance(_s().render(_src())[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
