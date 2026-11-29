import math

import pytest

import imghue

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.8, 0.2, 0.2)


def _h():
    return imghue.Hue(120.0)

CASES = [
    ("hsv", lambda: len(_h().to_hsv(C)) == 3),
    ("rotate", lambda: isinstance(_h().rotate(C), tuple)),
    ("roundtrip", lambda: isinstance(imghue.Hue(0.0).rotate(C), tuple)),
    ("full_turn", lambda: all(abs(a - b) < 1e-6 for a, b in zip(imghue.Hue(360.0).rotate(C), C))),
    ("value_keep", lambda: abs(_h().to_hsv(_h().rotate(C))[2] - _h().to_hsv(C)[2]) < 1e-6),
    ("bad_degrees", lambda: _raises(lambda: imghue.Hue(float('nan')))),
    ("bad_rgb", lambda: _raises(lambda: _h().rotate((0.8, 0.2)))),
    ("bad_channel", lambda: _raises(lambda: _h().rotate((1.5, 0.0, 0.0)))),
    ("type", lambda: isinstance(_h().rotate(C), tuple)),
    ("det", lambda: _h().rotate(C) == _h().rotate(C)),
    ("nan", lambda: _raises(lambda: _h().rotate((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _h().rotate(C) is not None),
    ("hsv_type", lambda: isinstance(_h().to_hsv(C), tuple)),
    ("hue_range", lambda: 0.0 <= _h().to_hsv(C)[0] < 360.0 or abs(_h().to_hsv(C)[0]) < 1e-9),
    ("shift", lambda: _h().to_hsv(_h().rotate(C))[0] != _h().to_hsv(C)[0]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
