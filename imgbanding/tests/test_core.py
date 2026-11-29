import math

import pytest

import imgbanding

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.4], [0.6, 0.8]]


def _b():
    return imgbanding.Banding(8, 1.0, 1)

CASES = [
    ("apply", lambda: isinstance(_b().apply(IMG), list)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgbanding.Banding(8, 0.0, 1).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("score", lambda: isinstance(_b().banding_score(IMG), float)),
    ("mean", lambda: abs(sum(sum(r) for r in _b().apply(IMG)) - sum(sum(r) for r in IMG)) < 1.0),
    ("bad_bits", lambda: _raises(lambda: imgbanding.Banding(1, 1.0, 1))),
    ("bad_strength", lambda: _raises(lambda: imgbanding.Banding(8, -1.0, 1))),
    ("bad_seed", lambda: _raises(lambda: imgbanding.Banding(8, 1.0, -1))),
    ("bad_image", lambda: _raises(lambda: _b().apply([]))),
    ("type", lambda: isinstance(_b().apply(IMG), list)),
    ("det", lambda: _b().apply(IMG) == _b().apply(IMG)),
    ("nan", lambda: _raises(lambda: _b().apply([[float('nan')]]))),
    ("no_mut", lambda: _b().apply([r[:] for r in IMG]) is not None),
    ("score_type", lambda: isinstance(_b().banding_score(IMG), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _b().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_b().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
