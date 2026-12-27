"""A guard for #303's removal of the matvec operand copies (#312).

The f64 `@` copied A element by element before multiplying (matmul copied
both operands the same way; its multiply dominates, so the matvec is where a
copy shows): at n = 4000 a
matvec took 44 ms against 3.4 ms after. A matvec reads A once, as NumPy's
does, so the two are within a small factor; the element-wise copy made it
about 13x. The band is an order of magnitude, as the bench test policy asks
(#293), and the ratio is taken within one run, which cancels machine speed.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import mtl5

pytestmark = pytest.mark.perf


def _best(fn, reps=5):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def test_matvec_reads_its_operands_in_place():
    n = 3000
    rng = np.random.default_rng(0)
    a, x = rng.standard_normal((n, n)), rng.standard_normal(n)
    A, X = mtl5.matrix(a), mtl5.vector(x)
    A @ X  # warm up
    ratio = _best(lambda: A @ X) / _best(lambda: a @ x)
    assert ratio < 6, f"mtl5 matvec is {ratio:.1f}x NumPy's: are the operands copied again?"
