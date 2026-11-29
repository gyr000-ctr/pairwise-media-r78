import math

import pytest

import imgsharpenluma

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.3, 0.5, 0.7)


def _s():
    return imgsharpenluma.SharpenLuma(1, 1.0, 0.2)

CASES = [
    ("split", lambda: len(_s().split(C)) == 2),
    ("apply", lambda: isinstance(_s().apply(C), tuple)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for a, b in zip(imgsharpenluma.SharpenLuma(1, 0.0, 0.2).apply(C), C))),
    ("clamp", lambda: all(0.0 <= v <= 1.0 for v in _s().apply(C))),
    ("hue", lambda: _s().hue_delta(C) <= 0.5),
    ("bad_radius", lambda: _raises(lambda: imgsharpenluma.SharpenLuma(0, 1.0, 0.2))),
    ("bad_amount", lambda: _raises(lambda: imgsharpenluma.SharpenLuma(1, -1.0, 0.2))),
    ("bad_clamp", lambda: _raises(lambda: imgsharpenluma.SharpenLuma(1, 1.0, 2.0))),
    ("type", lambda: isinstance(_s().split(C), tuple)),
    ("det", lambda: _s().apply(C) == _s().apply(C)),
    ("nan", lambda: _raises(lambda: _s().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _s().apply(C) is not None),
    ("hue_type", lambda: isinstance(_s().hue_delta(C), float)),
    ("apply_type", lambda: isinstance(_s().apply(C), tuple)),
    ("float", lambda: isinstance(_s().apply(C)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
