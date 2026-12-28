"""Index-notation tensor algebra.

`TestContractionDispatch` is the load-bearing part. MTL5's `contract` takes its
index names as compile-time template parameters, so a runtime index string
cannot reach it. The binding enumerates the four rank2×rank2 patterns (the
repeated index sits in one of two positions on each side) and dispatches — which
means the risk is not that contraction is wrong, but that the *dispatch* picks
the wrong one of four correct kernels. Every pattern is therefore checked
against an explicit NumPy reference that distinguishes it from the other three.
"""

from __future__ import annotations

import enum
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import mtl5
import mtl5.tensor as mtt


class _Axis(enum.IntEnum):
    ZERO = 0
    ONE = 1
    TWO = 2


# Deliberately non-symmetric, so transposing either operand changes the answer
# and a mis-dispatch cannot hide.
A = np.arange(1.0, 10.0).reshape(3, 3)
B = ((np.arange(3).reshape(3, 1) + 1) * (np.arange(3) + 2)).astype(float)
X = np.array([1.0, 2.0, 3.0])


class TestContainer:
    @pytest.mark.parametrize("dim", [2, 3, 4])
    @pytest.mark.parametrize("rank", [1, 2])
    def test_round_trip(self, rank, dim):
        a = np.arange(float(dim**rank)).reshape((dim,) * rank)
        np.testing.assert_allclose(mtt.asarray(a).to_numpy(), a)

    def test_shape_and_metadata(self):
        t = mtt.asarray(A)
        assert t.shape == [3, 3]
        assert t.dtype == "f64"
        assert t.size == 9

    def test_element_access(self):
        t = mtt.asarray(A)
        assert t[1, 2] == A[1, 2]
        t[0, 0] = 99.0
        assert t[0, 0] == 99.0

    def test_out_of_range(self):
        t = mtt.asarray(A)
        with pytest.raises(IndexError):
            t[3, 0]

    def test_rank1_takes_a_bare_integer(self):
        # #248: the index was std::array<size_t, 1>, so t[0] did not convert.
        t = mtt.asarray(X)
        assert t[0] == 1.0 and t[(1,)] == 2.0 and t[np.int64(2)] == 3.0
        t[1] = 7.0
        assert t.to_numpy()[1] == 7.0

    @pytest.mark.parametrize("rank", [1, 2, 4])
    def test_a_negative_index_counts_from_the_end(self, rank):
        # #248: it was nanobind's TypeError; now as in NumPy.
        a = np.arange(float(3**rank)).reshape((3,) * rank)
        t = mtt.asarray(a)
        assert t[(-1,) * rank] == a[(-1,) * rank]
        assert t[(-3,) + (0,) * (rank - 1)] == a[(0,) * rank]
        t[(-1,) * rank] = -5.0
        assert t.to_numpy()[(2,) * rank] == -5.0

    @pytest.mark.parametrize("key", [3, -4, (3,), (-4,)], ids=str)
    def test_rank1_out_of_range_is_an_index_error(self, key):
        with pytest.raises(IndexError, match="out of range for dimension 3"):
            mtt.asarray(X)[key]

    def test_the_index_count_must_match_the_rank(self):
        t = mtt.asarray(A)
        with pytest.raises(IndexError, match="takes 2 indices, got 3"):
            t[0, 1, 2]
        with pytest.raises(IndexError, match="takes 2 indices, got 1"):
            t[(0,)]
        with pytest.raises(TypeError, match="tuple of 2 integers"):
            t[0]

    @pytest.mark.parametrize(
        "make",
        [np.int8, np.int32, np.uint8, np.intp, lambda v: _Axis(v)],
        ids=["int8", "int32", "uint8", "intp", "IntEnum"],
    )
    def test_an_integer_that_is_not_a_plain_int_still_indexes(self, make):
        # #254: a plain int skips the bool checks; every other integer type
        # still takes the __index__ path.
        t = mtt.asarray(A)
        assert t[make(1), make(2)] == A[1, 2]
        t[make(2), make(0)] = -9.0
        assert t.to_numpy()[2, 0] == -9.0

    @pytest.mark.parametrize("key", [1.0, True, "0", np.bool_(True), np.bool_(False)], ids=repr)
    def test_an_index_must_be_an_integer(self, key):
        # NumPy's bool has __index__, so t[np.bool_(True)] read component 1
        # (CodeRabbit).
        t = mtt.asarray(X)
        # A NumPy bool must be refused by the type check, not by a later
        # NumPy whose bool __index__ raises: match its own message (#260).
        msg = "not numpy.bool" if isinstance(key, np.bool_) else "tensor indices must be integers"
        with pytest.raises(TypeError, match=msg):
            t[key]
        with pytest.raises(TypeError, match=msg):
            t[key] = 0.0
        np.testing.assert_array_equal(t.to_numpy(), X)

    @pytest.mark.parametrize(
        "stand_in",
        ["None", "_stub_with(bool_=1)", "_stub_with()"],
        ids=["numpy-blocked", "stub-bool_-not-a-type", "stub-without-bool_"],
    )
    def test_numpy_bool_is_refused_whatever_numpy_was_at_the_first_index(self, stand_in, tmp_path):
        # #260: the binding looks numpy.bool_ up in sys.modules at the first
        # index that is not a plain int, and caches it. Without NumPy there it
        # must retry later; a stand-in whose bool_ is not a type must not be
        # cached, or np.bool_(True) would index as component 1. `import mtl5`
        # imports NumPy, so the stand-in replaces it in sys.modules. A fresh
        # process, so the cache starts empty. It runs in tmp_path: `-c` puts the
        # working directory first on sys.path, and the repository's source
        # mtl5/ has no compiled extension when the package is installed.
        code = textwrap.dedent(f"""
            import enum, sys, types
            import numpy as np
            import mtl5.tensor as mtt

            def _stub_with(**attrs):
                m = types.ModuleType("numpy")
                m.__dict__.update(attrs)
                return m

            class Axis(enum.IntEnum):
                ONE = 1

            t = mtt.asarray(np.array([10.0, 20.0, 30.0]))
            real = sys.modules["numpy"]
            sys.modules["numpy"] = {stand_in}
            try:
                assert t[Axis.ONE] == 20.0
                try:
                    t[True]
                except TypeError as e:
                    assert "not bool" in str(e), e
                else:
                    raise AssertionError("t[True] indexed")
            finally:
                sys.modules["numpy"] = real
            for key in (np.bool_(True), np.bool_(False)):
                try:
                    t[key]
                except TypeError as e:
                    assert "not numpy.bool" in str(e), e
                else:
                    raise AssertionError(f"t[{{key!r}}] indexed")
            print("ok")
        """)
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "ok"

    @pytest.mark.parametrize(
        "key", [10**5000, -(10**30), (0, 10**5000)], ids=["huge", "-huge", "pair"]
    )
    def test_an_index_beyond_long_long_is_an_index_error(self, key):
        # str() of a 5000-digit int raises ValueError, which replaced the
        # IndexError while the message was being built (CodeRabbit).
        t = mtt.asarray(X if isinstance(key, int) else A)
        with pytest.raises(IndexError, match="out of range for dimension 3"):
            t[key]

    def test_float32(self):
        assert mtt.asarray(A.astype(np.float32)).dtype == "f32"

    def test_rank_4_round_trip_and_access(self):
        a = np.arange(16.0).reshape(2, 2, 2, 2)
        t = mtt.asarray(a)
        assert t.shape == [2, 2, 2, 2]
        np.testing.assert_array_equal(t.to_numpy(), a)
        assert t[1, 0, 1, 1] == a[1, 0, 1, 1] == t[-1, 0, -1, -1]

    def test_zeros(self):
        z = mtt.zeros(2, 4)
        assert z.shape == [4, 4]
        np.testing.assert_allclose(z.to_numpy(), np.zeros((4, 4)))

    @pytest.mark.parametrize("rank", [1, 2, 4])
    def test_zeros_f32(self, rank):
        z = mtt.zeros(rank, 2, "f32")
        assert z.dtype == "f32" and z.shape == [2] * rank

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((3, 3), "rank must be 1, 2 or 4"),
            ((2, 5), "dim must be 2, 3 or 4"),
            ((2, 3, "f16"), "dtype must be 'f32' or 'f64'"),
        ],
    )
    def test_zeros_rejects(self, args, message):
        with pytest.raises(ValueError, match=message):
            mtt.zeros(*args)

    def test_rank_4_exists_only_as_an_outer_product(self):
        """Nothing takes a rank-4 tensor as input, so it need only be
        constructible as a result — which is why rank 3 is absent entirely."""
        t = mtt.outer(mtt.asarray(A), mtt.asarray(A))
        assert t.shape == [3, 3, 3, 3]


class TestAsarrayValidation:
    def test_ragged_shape_is_refused(self):
        """A tensor has one dimension shared by every index."""
        with pytest.raises(ValueError, match="every extent must be equal"):
            mtt.asarray(np.zeros((3, 4)))

    def test_rank_3_is_refused_with_a_reason(self):
        with pytest.raises(ValueError, match=r"rank must be one of \(1, 2, 4\)"):
            mtt.asarray(np.zeros((3, 3, 3)))

    def test_unsupported_dimension(self):
        with pytest.raises(ValueError, match="dimension must be one of"):
            mtt.asarray(np.zeros((5, 5)))

    def test_integer_dtype_is_refused(self):
        with pytest.raises(TypeError, match="float32 or float64"):
            mtt.asarray(np.eye(3, dtype=np.int64))


class TestContractionDispatch:
    """Four correct kernels; the risk is picking the wrong one. Each reference
    below differs from the other three, so a mis-dispatch fails."""

    @pytest.mark.parametrize(
        ("sa", "sb", "ref"),
        [
            ("ij", "jk", A @ B),
            ("ij", "kj", A @ B.T),
            ("ji", "jk", A.T @ B),
            ("ji", "kj", A.T @ B.T),
        ],
    )
    def test_rank2_rank2(self, sa, sb, ref):
        got = mtt.contract(mtt.asarray(A), sa, mtt.asarray(B), sb).to_numpy()
        np.testing.assert_allclose(got, ref)

    def test_the_four_references_are_all_different(self):
        """Otherwise the parametrisation above would not distinguish them."""
        refs = [A @ B, A @ B.T, A.T @ B, A.T @ B.T]
        for i in range(len(refs)):
            for j in range(i + 1, len(refs)):
                assert not np.allclose(refs[i], refs[j])

    @pytest.mark.parametrize(("sa", "ref"), [("ij", A @ X), ("ji", A.T @ X)])
    def test_rank2_rank1(self, sa, ref):
        got = mtt.contract(mtt.asarray(A), sa, mtt.asarray(X), "j").to_numpy()
        np.testing.assert_allclose(got, ref)

    def test_index_letters_are_arbitrary(self):
        """Only which positions are shared matters, not the letters used."""
        a, b = mtt.asarray(A), mtt.asarray(B)
        np.testing.assert_allclose(
            mtt.contract(a, "pq", b, "qr").to_numpy(),
            mtt.contract(a, "ij", b, "jk").to_numpy(),
        )

    @pytest.mark.parametrize("dim", [2, 3, 4])
    def test_every_dimension(self, dim):
        a = np.arange(1.0, dim * dim + 1).reshape(dim, dim)
        got = mtt.contract(mtt.asarray(a), "ij", mtt.asarray(a), "jk").to_numpy()
        np.testing.assert_allclose(got, a @ a)


class TestContractionRejections:
    def test_no_shared_index(self):
        a, b = mtt.asarray(A), mtt.asarray(B)
        with pytest.raises(ValueError, match="share no index"):
            mtt.contract(a, "ij", b, "kl")

    def test_a_trace_is_named_as_such(self):
        """'ii' also reads as a doubled shared index, so the check order matters
        — 'this is a trace' is the more useful message."""
        a, b = mtt.asarray(A), mtt.asarray(B)
        with pytest.raises(ValueError, match="trace"):
            mtt.contract(a, "ii", b, "ij")

    def test_two_shared_indices(self):
        a, b = mtt.asarray(A), mtt.asarray(B)
        with pytest.raises(ValueError, match="more than one index"):
            mtt.contract(a, "ij", b, "ji")

    def test_index_string_length_must_match_rank(self):
        a = mtt.asarray(A)
        with pytest.raises(ValueError, match="match the ranks"):
            mtt.contract(a, "i", a, "ij")


class TestOuter:
    def test_rank1_gives_rank2(self):
        x = mtt.asarray(X)
        np.testing.assert_allclose(mtt.outer(x, x).to_numpy(), np.outer(X, X))

    def test_rank2_gives_rank4(self):
        a = mtt.asarray(A)
        got = mtt.outer(a, a).to_numpy()
        assert got.shape == (3, 3, 3, 3)
        np.testing.assert_allclose(got, np.einsum("ij,kl->ijkl", A, A))

    def test_outer_is_not_symmetric_in_its_arguments(self):
        x, y = mtt.asarray(X), mtt.asarray(np.array([4.0, 5.0, 6.0]))
        assert not np.allclose(mtt.outer(x, y).to_numpy(), mtt.outer(y, x).to_numpy())


class TestFloat32:
    """Every operation is bound for f32 as for f64, and keeps f32."""

    A32 = A.astype(np.float32)
    X32 = X.astype(np.float32)

    def test_contract(self):
        got = mtt.contract(mtt.asarray(self.A32), "ij", mtt.asarray(self.A32), "jk")
        assert got.dtype == "f32"
        np.testing.assert_allclose(got.to_numpy(), self.A32 @ self.A32)
        got = mtt.contract(mtt.asarray(self.A32), "ji", mtt.asarray(self.X32), "j")
        np.testing.assert_allclose(got.to_numpy(), self.A32.T @ self.X32)

    def test_contract_does_not_mix_precisions(self):
        with pytest.raises(TypeError):
            mtt.contract(mtt.asarray(self.A32), "ij", mtt.asarray(X), "j")

    def test_outer(self):
        got = mtt.outer(mtt.asarray(self.X32), mtt.asarray(self.X32))
        assert got.dtype == "f32"
        np.testing.assert_allclose(got.to_numpy(), np.outer(self.X32, self.X32))
        assert mtt.outer(mtt.asarray(self.A32), mtt.asarray(self.A32)).dtype == "f32"

    def test_metric_operations(self):
        g = mtt.euclidean_metric(3, "f32")
        assert g.dtype == "f32"
        np.testing.assert_array_equal(g.to_numpy(), np.eye(3, dtype=np.float32))
        x, t = mtt.asarray(self.X32), mtt.asarray(self.A32)
        for got in (mtt.lower_index(x, g), mtt.raise_index(x, g)):
            assert got.dtype == "f32"
            np.testing.assert_array_equal(got.to_numpy(), self.X32)
        for fn in (mtt.lower_first, mtt.lower_second, mtt.raise_first, mtt.raise_second):
            got = fn(t, g)
            assert got.dtype == "f32"
            np.testing.assert_array_equal(got.to_numpy(), self.A32)

    def test_symmetric_storage(self):
        S = mtl5._core.tensor.SymmetricTensor_d3_f32()
        S[0, -1] = 2.5
        assert S.dtype == "f32" and S[2, 0] == 2.5
        assert S.to_dense().dtype == "f32"


class TestMetric:
    @pytest.mark.parametrize("dim", [2, 3, 4])
    def test_euclidean_is_the_identity(self, dim):
        np.testing.assert_allclose(mtt.euclidean_metric(dim).to_numpy(), np.eye(dim))

    @pytest.mark.parametrize(
        ("args", "message"),
        [((5,), "dim must be 2, 3 or 4"), ((3, "c64"), "dtype must be 'f32' or 'f64'")],
    )
    def test_euclidean_metric_rejects(self, args, message):
        with pytest.raises(ValueError, match=message):
            mtt.euclidean_metric(*args)

    def test_minkowski_signature(self):
        """Signature (-, +, +, +): the time component flips sign."""
        g = mtt.minkowski_metric().to_numpy()
        np.testing.assert_allclose(np.diag(g), [-1.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(g, np.diag(np.diag(g)))

    def test_lowering_with_euclidean_changes_nothing(self):
        x = mtt.asarray(X)
        got = mtt.lower_index(x, mtt.euclidean_metric(3)).to_numpy()
        np.testing.assert_allclose(got, X)

    def test_lowering_with_minkowski_flips_the_time_component(self):
        v = np.array([1.0, 2.0, 3.0, 4.0])
        got = mtt.lower_index(mtt.asarray(v), mtt.minkowski_metric()).to_numpy()
        np.testing.assert_allclose(got, [-1.0, 2.0, 3.0, 4.0])

    def test_raise_then_lower_is_the_identity_for_minkowski(self):
        """The Minkowski metric is its own inverse, so applying it twice returns
        the original — which is what makes raise/lower inverse operations."""
        v = np.array([1.0, 2.0, 3.0, 4.0])
        g = mtt.minkowski_metric()
        once = mtt.lower_index(mtt.asarray(v), g)
        twice = mtt.raise_index(once, g).to_numpy()
        np.testing.assert_allclose(twice, v)

    def test_raising_contracts_the_inverse_metric_on_its_own_index(self):
        """With Euclidean and Minkowski metrics (their own inverses, diagonal)
        raise could not be told from lower, nor raise_first from raise_second
        (#319). A symmetric metric that is not diagonal tells them apart."""
        g_inv = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
        G = mtt.asarray(g_inv)
        v = np.array([1.0, 2.0, 3.0])
        t = np.arange(1.0, 10.0).reshape(3, 3)
        np.testing.assert_allclose(mtt.raise_index(mtt.asarray(v), G).to_numpy(), g_inv @ v)
        np.testing.assert_allclose(mtt.raise_first(mtt.asarray(t), G).to_numpy(), g_inv @ t)
        np.testing.assert_allclose(mtt.raise_second(mtt.asarray(t), G).to_numpy(), t @ g_inv)
        assert not np.allclose(g_inv @ t, t @ g_inv)

    def test_a_big_endian_array_is_converted(self):
        """'>f8' is float64 by name but matched no binding: nanobind's
        overload dump (#319). It is converted to native order, as mtl5.io
        does (#299)."""
        a = np.arange(9.0).reshape(3, 3)
        np.testing.assert_array_equal(mtt.asarray(a.astype(">f8")).to_numpy(), a)
        assert mtt.asarray(a.astype(">f4")).to_numpy().dtype == np.float32

    def test_rank2_index_operations(self):
        g = mtt.minkowski_metric()
        t = np.arange(16.0).reshape(4, 4)
        eta = np.diag([-1.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(mtt.lower_first(mtt.asarray(t), g).to_numpy(), eta @ t)
        np.testing.assert_allclose(mtt.lower_second(mtt.asarray(t), g).to_numpy(), t @ eta)


class TestProperties:
    def test_symmetric(self):
        sym = np.array([[0.0, 1, 2], [1, 0, 3], [2, 3, 0]])
        assert mtt.is_symmetric(mtt.asarray(sym))
        assert not mtt.is_symmetric(mtt.asarray(A))

    def test_antisymmetric(self):
        asym = np.array([[0.0, 1, 2], [-1, 0, 3], [-2, -3, 0]])
        assert mtt.is_antisymmetric(mtt.asarray(asym))
        assert not mtt.is_antisymmetric(mtt.asarray(A))

    def test_antisymmetry_requires_a_vanishing_diagonal(self):
        near = np.array([[1.0, 1, 2], [-1, 0, 3], [-2, -3, 0]])
        assert not mtt.is_antisymmetric(mtt.asarray(near))

    def test_tolerance(self):
        almost = np.array([[0.0, 1, 2], [1 + 1e-9, 0, 3], [2, 3, 0]])
        assert not mtt.is_symmetric(mtt.asarray(almost))
        assert mtt.is_symmetric(mtt.asarray(almost), tol=1e-6)

    @pytest.mark.parametrize("fn", [mtt.is_symmetric, mtt.is_antisymmetric])
    @pytest.mark.parametrize("tol", [-1.0, np.nan])
    def test_a_negative_or_nan_tol_is_refused(self, fn, tol):
        # #248: either one made every tensor fail the test.
        with pytest.raises(ValueError, match="tol must be >= 0"):
            fn(mtt.asarray(np.zeros((3, 3))), tol)

    @pytest.mark.parametrize("fn", [mtt.is_symmetric, mtt.is_antisymmetric])
    @pytest.mark.parametrize("tol", [1e300, float(np.finfo(np.float32).max) * 2.0, np.inf])
    def test_a_tol_beyond_float32_range_on_a_float32_tensor(self, fn, tol):
        # #254: a tol beyond float's range becomes infinity, so every finite
        # tensor passes. A pin, not a regression test: the old direct cast
        # gave infinity too under IEC 559, and no sanitizer flags it (#260).
        # The clamp makes the result independent of the implementation.
        a = np.array([[0.0, 1.0, -2.0], [3.0, 0.0, 4.0], [5.0, -6.0, 0.0]], dtype=np.float32)
        t = mtt.asarray(a)
        assert type(t).__name__.endswith("_f32")
        assert fn(t, tol)
        n = a.copy()
        n[0, 1] = np.nan
        assert not fn(mtt.asarray(n), tol)

    @pytest.mark.parametrize("fn", [mtt.is_symmetric, mtt.is_antisymmetric])
    def test_a_tol_of_float32_max_stays_finite(self, fn):
        # #260: the clamp is tol > max, not >=. At max, an infinite component
        # against a finite one still fails; just above max, tol is infinity
        # and inf <= inf passes.
        top = float(np.finfo(np.float32).max)
        a = np.array([[0.0, np.inf], [0.0, 0.0]], dtype=np.float32)
        assert not fn(mtt.asarray(a), top)
        assert fn(mtt.asarray(a), top * 2.0)

    def test_a_tol_within_float32_range_is_not_widened(self):
        # The clamp applies only beyond float's range.
        a = np.array([[0.0, 1.0], [1.5, 0.0]], dtype=np.float32)
        assert not mtt.is_symmetric(mtt.asarray(a), 0.25)
        assert mtt.is_symmetric(mtt.asarray(a), 0.5)

    def test_a_nan_component_fails_at_any_tol(self):
        n = np.zeros((3, 3))
        n[0, 1] = np.nan
        assert not mtt.is_symmetric(mtt.asarray(n), tol=1e300)
        assert not mtt.is_antisymmetric(mtt.asarray(n), tol=1e300)


class TestSymmetricStorage:
    def test_packed_size(self):
        """D(D+1)/2 stored against D^2 logical — the point of the type."""
        core = mtl5._core.tensor
        for dim, stored in ((2, 3), (3, 6), (4, 10)):
            S = getattr(core, f"SymmetricTensor_d{dim}_f64")()
            assert S.num_stored == stored
            assert S.dimension == dim

    def test_writing_one_triangle_sets_both(self):
        S = mtl5._core.tensor.SymmetricTensor_d3_f64()
        S[0, 1] = 5.0
        assert S[1, 0] == 5.0

    def test_to_dense_is_symmetric(self):
        S = mtl5._core.tensor.SymmetricTensor_d3_f64()
        S[0, 1] = 5.0
        S[0, 2] = -2.0
        dense = S.to_dense().to_numpy()
        np.testing.assert_allclose(dense, dense.T)
        assert dense[1, 0] == 5.0

    def test_out_of_range(self):
        S = mtl5._core.tensor.SymmetricTensor_d3_f64()
        with pytest.raises(IndexError):
            S[3, 0]
        with pytest.raises(IndexError):
            S[0, -4]

    def test_a_negative_index_counts_from_the_end(self):
        S = mtl5._core.tensor.SymmetricTensor_d3_f64()
        S[-1, 0] = 4.0
        assert S[0, 2] == 4.0


class TestTheDocstringExamplesRun:
    """The module docstring shipped with a `lower_index(x_3d, minkowski_metric())`
    call, which cannot work — the metric is 4-D. Caught in review rather than by
    the suite, so the examples are executed here."""

    def test_module_docstring_examples(self):
        A_ = mtt.asarray(np.arange(9.0).reshape(3, 3))
        x_ = mtt.asarray(np.array([1.0, 2.0, 3.0]))
        mtt.contract(A_, "ij", x_, "j")
        mtt.contract(A_, "ji", x_, "j")
        mtt.lower_index(x_, mtt.euclidean_metric(3))

        v = mtt.asarray(np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_allclose(
            mtt.lower_index(v, mtt.minkowski_metric()).to_numpy(), [-1.0, 2, 3, 4]
        )

    def test_a_metric_of_the_wrong_dimension_is_refused(self):
        x_ = mtt.asarray(np.array([1.0, 2.0, 3.0]))
        with pytest.raises(TypeError):
            mtt.lower_index(x_, mtt.minkowski_metric())


class TestPublicSurface:
    def test_tensor_is_exported(self):
        assert "tensor" in mtl5.__all__
        assert hasattr(mtl5, "tensor")

    def test_ranks_and_dimensions_are_reported(self):
        assert mtt.ranks() == [1, 2, 4]
        assert mtt.dimensions() == [2, 3, 4]

    def test_all_names_resolve(self):
        for name in mtt.__all__:
            assert hasattr(mtt, name), f"mtl5.tensor.{name} missing"


# --- #299 --------------------------------------------------------------------


class TestGaps299:
    def test_rank2_rank1_index_string_length(self):
        """The rank-2 x rank-1 overload's check (mtl5_tensor.cpp) was never run."""
        a, x = mtt.asarray(A), mtt.asarray(X)
        with pytest.raises(ValueError, match="match the ranks"):
            mtt.contract(a, "ij", x, "jk")
        with pytest.raises(ValueError, match="match the ranks"):
            mtt.contract(a, "i", x, "i")

    @pytest.mark.parametrize(
        ("sa", "sb", "ref"), [("ij", "kj", A @ B.T), ("ji", "jk", A.T @ B), ("ji", "kj", A.T @ B.T)]
    )
    def test_float32_contract_every_pattern(self, sa, sb, ref):
        a32, b32 = A.astype(np.float32), B.astype(np.float32)
        got = mtt.contract(mtt.asarray(a32), sa, mtt.asarray(b32), sb)
        assert got.dtype == "f32"
        np.testing.assert_allclose(got.to_numpy(), ref.astype(np.float32), rtol=1e-6)

    def test_float32_is_symmetric_tolerance(self):
        """tol is clamped to float32's range rather than overflowing the cast."""
        t = mtt.asarray(np.array([[1.0, 2.0, 0], [2.001, 1.0, 0], [0, 0, 1.0]], np.float32))
        assert not mtt.is_symmetric(t)
        assert mtt.is_symmetric(t, 0.01)
        assert mtt.is_symmetric(t, 1e300)  # beyond float32's max: clamped, still a tolerance
        with pytest.raises(ValueError, match="tol must be >= 0"):
            mtt.is_symmetric(t, -1.0)

    def test_to_numpy_does_not_alias(self):
        t = mtt.asarray(A.copy())
        out = t.to_numpy()
        out[0, 0] = 1e9
        assert t.to_numpy()[0, 0] == A[0, 0]

    @pytest.mark.parametrize("dim", [2, 4])
    def test_symmetric_tensor_every_pair(self, dim):
        """sym2_index was reached at D=3 only."""
        S = getattr(mtl5._core.tensor, f"SymmetricTensor_d{dim}_f64")()
        ref = np.zeros((dim, dim))
        for i in range(dim):
            for j in range(i, dim):
                S[i, j] = ref[i, j] = ref[j, i] = 10 * i + j + 1
        for i in range(dim):
            for j in range(dim):
                assert S[i, j] == ref[i, j]
        np.testing.assert_array_equal(S.to_dense().to_numpy(), ref)
