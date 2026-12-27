#!/usr/bin/env python3
"""Precision Showcase — Posit vs IEEE Float for Ill-Conditioned Problems

Demonstrates the tapered precision of posits versus IEEE floats on two
classical numerical analysis stress tests:

  1. Hilbert matrix solve — H_ij = 1/(i+j-1), a notoriously ill-conditioned
     SPD matrix. Even small dimensions lose digits rapidly under any solver.

  2. Harmonic series — sum 1/k for k=1..N, forward and backward. The
     running sum grows past 10 while the terms shrink to 1e-5, so each
     addition rounds away low bits of the term, and how many depends on
     the format's precision near the sum's magnitude.

Both tests run at f32, f64, posit32, and posit64 and report the relative
error against an exact reference. The Hilbert reference is the exact
solution of the system as given, solved in rational arithmetic
(fractions.Fraction, standard library). The harmonic reference is an
mpmath sum, falling back to math.fsum of the float64 terms if mpmath is not
installed.

Every sum is sequential, one term at a time, in every format: `np.cumsum`
accumulates in the array's dtype, and `mtl5.dot` against a ones vector
accumulates the posit terms in order. (`np.sum` would be pairwise, which is
far more accurate than a sequential sum and so not a like-for-like
comparison.)

Usage:
    python precision_showcase.py [--n 8] [--harmonic-terms 100000]
"""

import argparse
import math
from fractions import Fraction

import numpy as np

import mtl5


def hilbert_matrix(n: int) -> np.ndarray:
    """Construct the n x n Hilbert matrix H_ij = 1 / (i + j - 1)."""
    i = np.arange(1, n + 1).reshape(-1, 1)
    j = np.arange(1, n + 1).reshape(1, -1)
    return 1.0 / (i + j - 1.0)


def reference_solution(H: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The exact solution of the system every method is given: H and b as
    rounded to double, solved by Gaussian elimination in rational arithmetic.

    That is not ones(n). With κ(H) ≈ 1.5e10 at n = 8, the rounding of H and b
    moves the solution by 7.0e-8 relative to ones (1.35e-7 in the largest
    component), which would swamp the posit64 error (about 7e-10) if it were
    measured against ones. Every double is an exact Fraction, so the result
    is exact until the final rounding to double.
    """
    n = H.shape[0]
    rows = [[Fraction(float(v)) for v in H[i]] + [Fraction(float(b[i]))] for i in range(n)]
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)  # exact: any nonzero pivot
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(k + 1, n):
            f = rows[i][k] / rows[k][k]
            if f:
                for j in range(k, n + 1):
                    rows[i][j] -= f * rows[k][j]
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (rows[i][n] - sum(rows[i][j] * x[j] for j in range(i + 1, n))) / rows[i][i]
    return np.array([float(v) for v in x])


def hilbert_solve_test(n: int) -> None:
    """Solve the Hilbert system at multiple precisions and compare."""
    print(f"\nHilbert Matrix Solve (n={n})")
    print("=" * 60)

    H_f64 = hilbert_matrix(n)
    cond = np.linalg.cond(H_f64)
    print(f"  Condition number κ(H) ≈ {cond:.2e}")

    # Construct b such that the exact solution is x = ones(n)
    b_f64 = H_f64 @ np.ones(n)
    x_exact = reference_solution(H_f64, b_f64)

    methods = [
        ("f32", lambda H, b: mtl5.solve(H.astype(np.float32), b.astype(np.float32))),
        ("f64", lambda H, b: mtl5.solve(H, b)),
        (
            "posit32",
            lambda H, b: np.array(
                mtl5.solve(mtl5.matrix_posit32(H), mtl5.vector_posit32(b)).to_list()
            ),
        ),
        (
            "posit64",
            lambda H, b: np.array(
                mtl5.solve(mtl5.matrix_posit64(H), mtl5.vector_posit64(b)).to_list()
            ),
        ),
    ]

    print(f"\n  {'precision':<10s}  {'relative error':>16s}  {'max abs error':>16s}")
    print(f"  {'---------':<10s}  {'--------------':>16s}  {'-------------':>16s}")
    # No try/except: a method that fails (a renamed binding, an overload that
    # no longer accepts these types) must fail the script, which is how CI's
    # application lane notices.
    for name, solver in methods:
        x = np.asarray(solver(H_f64, b_f64), dtype=np.float64)
        rel_err = np.linalg.norm(x - x_exact) / max(np.linalg.norm(x_exact), 1e-30)
        max_err = np.max(np.abs(x - x_exact))
        print(f"  {name:<10s}  {rel_err:16.6e}  {max_err:16.6e}")


def harmonic_series_test(n_terms: int) -> dict[str, tuple[float, float]]:
    """Compute the harmonic series at multiple precisions, comparing
    forward (1 + 1/2 + 1/3 + ...) vs backward (1/N + 1/(N-1) + ...) summation.
    Backward summation is the textbook trick for accurate small-value sums:
    the small terms are added while the running sum is still small."""
    print(f"\nHarmonic Series Sum (N={n_terms})")
    print("=" * 60)

    # Build the terms (independent of precision so we measure summation error,
    # not term construction error)
    terms_f64 = 1.0 / np.arange(1, n_terms + 1, dtype=np.float64)

    def reference_sum() -> float:
        try:
            import mpmath

            mpmath.mp.dps = 50
            return float(sum(mpmath.mpf(1) / k for k in range(1, n_terms + 1)))
        except ImportError:
            # math.fsum rounds the exact sum of the float64 terms once. A
            # long double sum was the fallback, but long double is double on
            # MSVC and macOS arm64, where it was 6 ulps off: larger than
            # posit64's own error in the table (#269).
            return math.fsum(terms_f64)

    H_ref = reference_sum()
    print(f"  Reference H_{n_terms} ≈ {H_ref:.15f}")

    print(f"\n  {'precision':<10s}  {'forward rel err':>16s}  {'backward rel err':>16s}")
    print(f"  {'---------':<10s}  {'---------------':>16s}  {'----------------':>16s}")

    def posit_sum(make):
        # dot against ones accumulates the terms in order, one at a time.
        return lambda terms: float(mtl5.dot(make(terms), make(np.ones_like(terms))))

    methods = [
        ("f32", lambda terms: float(np.cumsum(terms.astype(np.float32))[-1])),
        ("f64", lambda terms: float(np.cumsum(terms)[-1])),
        ("posit32", posit_sum(mtl5.vector_posit32)),
        ("posit64", posit_sum(mtl5.vector_posit64)),
    ]

    backward = np.ascontiguousarray(terms_f64[::-1])
    errors = {}
    for name, sum_fn in methods:
        fwd = abs(sum_fn(terms_f64) - H_ref) / H_ref
        bwd = abs(sum_fn(backward) - H_ref) / H_ref
        errors[name] = (fwd, bwd)
        print(f"  {name:<10s}  {fwd:16.4e}  {bwd:16.4e}")
    return errors


def positive_int(text: str) -> int:
    """An argparse type: --harmonic-terms 0 raised IndexError, and --n 0
    LinAlgError, from deep inside the run (#300)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Posit vs IEEE Float precision showcase")
    parser.add_argument("--n", type=positive_int, default=8, help="Hilbert matrix size")
    parser.add_argument(
        "--harmonic-terms",
        type=positive_int,
        default=100_000,
        help="Number of harmonic series terms to sum",
    )
    args = parser.parse_args(argv)

    print(f"MTL5 v{mtl5.__version__} — Precision Showcase")
    print(f"  Backends: {mtl5.backends()}")
    print(f"  Active:   {mtl5.get_backend()}")

    hilbert_solve_test(args.n)
    harmonic = harmonic_series_test(args.harmonic_terms)

    print()
    print("Observations")
    print("=" * 60)
    print("- The Hilbert matrix is ill-conditioned: even small n loses many")
    print("  digits in any precision. Compare relative errors across types.")
    print("- Posits use tapered precision: more bits near 1, fewer at extremes.")
    # The harmonic remarks are drawn from this run's numbers: a short series
    # (--harmonic-terms 2 sums 1 + 0.5 exactly) shows no difference at all.
    (f32_fwd, f32_bwd), (p32_fwd, _) = harmonic["f32"], harmonic["posit32"]
    if p32_fwd < f32_fwd:
        print(f"- posit32's forward harmonic sum is {f32_fwd / max(p32_fwd, 1e-300):.0f}x more")
        print("  accurate than float32's here: near the sum, posit32 has more")
        print("  fraction bits (about 27 near 12, against float32's 23).")
    else:
        print("- In this run posit32's forward harmonic sum is no more accurate")
        print("  than float32's: the series is too short for rounding to differ.")
    if f32_bwd < f32_fwd:
        print("- Summing backward adds the small terms first, while the running")
        print("  sum is small; for float32 it cut the error here by")
        print(f"  {f32_fwd / max(f32_bwd, 1e-300):.0f}x.")
    print("- Both effects matter on KPU hardware where posit arithmetic is")
    print("  native and can replace IEEE operations at lower energy cost.")


if __name__ == "__main__":
    main()
