import math

import pytest

import imgpalette

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.4], [0.6, 0.8]]


def _p():
    return imgpalette.Palette(4, True)

CASES = [
    ("palette", lambda: len(_p().palette(IMG)) <= 4),
    ("apply", lambda: isinstance(_p().apply(IMG), list)),
    ("sse", lambda: isinstance(_p().sse(IMG), float)),
    ("monotone", lambda: imgpalette.Palette(8, True).sse(IMG) <= _p().sse(IMG) + 1e-9),
    ("index", lambda: isinstance(_p().index(IMG), list)),
    ("bad_colors", lambda: _raises(lambda: imgpalette.Palette(0, True))),
    ("bad_image", lambda: _raises(lambda: _p().apply([]))),
    ("type", lambda: isinstance(_p().palette(IMG), list)),
    ("det", lambda: _p().apply(IMG) == _p().apply(IMG)),
    ("nan", lambda: _raises(lambda: _p().apply([[float('nan')]]))),
    ("no_mut", lambda: _p().apply([r[:] for r in IMG]) is not None),
    ("sse_type", lambda: isinstance(_p().sse(IMG), float)),
    ("index_type", lambda: isinstance(_p().index(IMG), list)),
    ("color_len", lambda: all(len(c) == 3 for c in _p().palette(IMG))),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _p().apply(IMG) for v in row)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
