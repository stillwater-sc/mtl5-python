"""A guard for #303's removal of the matvec operand copies (#312).

The f64 `@` copied A element by element before multiplying (matmul copied
both operands the same way; its multiply dominates, so the matvec is where a
copy shows): at n = 4000 a matvec took 44 ms against 3.4 ms after. A matvec
reads A once, so it costs about one pass over A; with the copy it cost
several. The bound sits between the two, and the ratio is taken within one
run, which cancels machine speed (the bench test policy, #293).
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
    # The baseline is a.sum(), one single-threaded pass over A: NumPy's own
    # matvec may use several BLAS threads (local CodeRabbit review). A
    # copy-free matvec takes about 0.4 of it here, the element-wise copy
    # about 3.5.
    ratio = _best(lambda: A @ X) / _best(a.sum)
    assert ratio < 2, f"mtl5 matvec takes {ratio:.1f}x one pass over A: is A copied again?"
