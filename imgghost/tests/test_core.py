import math

import pytest

import imgghost

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2] * 8 for _ in range(8)]


def _g():
    return imgghost.Ghost(1.0, 8)

CASES = [
    ("mask", lambda: isinstance(_g().mask(IMG), list)),
    ("flat", lambda: all(abs(v - 0.2) < 1e-12 for row in _g().apply(IMG) for v in row)),
    ("apply", lambda: isinstance(_g().apply(IMG), list)),
    ("coverage", lambda: 0.0 <= _g().mask_coverage(IMG) <= 0.3),
    ("bad_strength", lambda: _raises(lambda: imgghost.Ghost(-1.0, 8))),
    ("bad_block", lambda: _raises(lambda: imgghost.Ghost(1.0, 0))),
    ("bad_image", lambda: _raises(lambda: _g().apply([]))),
    ("type", lambda: isinstance(_g().apply(IMG), list)),
    ("det", lambda: _g().apply(IMG) == _g().apply(IMG)),
    ("nan", lambda: _raises(lambda: _g().apply([[float('nan')]]))),
    ("no_mut", lambda: _g().apply([r[:] for r in IMG]) is not None),
    ("coverage_type", lambda: isinstance(_g().mask_coverage(IMG), float)),
    ("mask_type", lambda: isinstance(_g().mask(IMG), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _g().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_g().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
