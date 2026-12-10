"""Alternative sparse storage formats: COO and ELL, plus native transpose-SpMV.

The reference matrix is deliberately **non-symmetric**. A symmetric one would
make `A @ x` and `A.T @ x` agree, so an orientation mistake in any of these
formats would pass unnoticed — which is exactly the bug that makes CSC
unbindable here (see TestNoCSC).
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5
import mtl5.sparse as ms

# Only the tests that convert to or from scipy need it: COO, ELL and CSR are
# MTL5 containers, so their own tests run without scipy (#274).
try:
    import scipy.sparse as sp
except ImportError:
    sp = None

needs_scipy = pytest.mark.skipif(sp is None, reason="needs scipy")

# A = [[1,2,0],[0,3,4],[5,0,6]]        A @ x = [5, 18, 23]
# x = [1,2,3]                          A.T @ x = [16, 8, 26]
DENSE = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]])
X = np.array([1.0, 2.0, 3.0])
ROW = [0, 0, 1, 1, 2, 2]
COL = [0, 1, 1, 2, 0, 2]
VAL = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

DTYPES = [(np.float32, "f32", 1e-6), (np.float64, "f64", 1e-12)]


@pytest.fixture(params=DTYPES, ids=[d[1] for d in DTYPES])
def dtype(request):
    return request.param


# DENSE in CSR form, built without scipy.
INDPTR = [0, 2, 4, 6]
INDICES = COL
CSR_VAL = VAL


def csr(np_dt=np.float64):
    return ms.csr_matrix(np.array(CSR_VAL, dtype=np_dt), INDICES, INDPTR, (3, 3))


def ell(np_dt=np.float64):
    return ms.ell_matrix(csr(np_dt))


def dense_of(A):
    """A's entries as a NumPy array, read element by element (no scipy)."""
    r, c = A.shape
    return np.array([[A[i, j] for j in range(c)] for i in range(r)])


class TestCOO:
    def test_construction_and_shape(self, dtype):
        np_dt, suffix, _ = dtype
        C = ms.coo_matrix(ROW, COL, np.array(VAL, dtype=np_dt), (3, 3))
        assert C.shape == (3, 3)
        assert C.nnz == 6
        assert C.dtype == suffix
        assert "SparseMatrixCOO" in repr(C)

    def test_matvec(self, dtype):
        np_dt, _, tol = dtype
        C = ms.coo_matrix(ROW, COL, np.array(VAL, dtype=np_dt), (3, 3))
        np.testing.assert_allclose(C.matvec(X.astype(np_dt)).to_numpy(), DENSE @ X, rtol=tol)

    @needs_scipy
    def test_round_trip_through_scipy(self, dtype):
        np_dt, _, _ = dtype
        C = ms.coo_matrix(ROW, COL, np.array(VAL, dtype=np_dt), (3, 3))
        back = ms.to_scipy(C)
        assert back.format == "coo", "a COO round trip must not silently compress"
        np.testing.assert_allclose(back.toarray(), DENSE)

    def test_element_access(self):
        C = ms.coo_matrix(ROW, COL, VAL, (3, 3))
        assert C[2, 0] == 5.0
        assert C[0, 2] == 0.0, "an absent entry reads as zero, not an error"

    def test_insert_appends(self):
        C = ms.coo_matrix([0], [0], [1.0], (2, 2))
        C.insert(1, 1, 7.0)
        assert C.nnz == 2
        assert C[1, 1] == 7.0

    def test_sort(self):
        C = ms.coo_matrix([2, 0, 1], [0, 1, 1], [5.0, 2.0, 3.0], (3, 3))
        assert not C.is_sorted
        C.sort()
        assert C.is_sorted
        row, _, _ = C.to_coo_arrays()
        np.testing.assert_array_equal(row, [0, 1, 2])

    def test_to_coo_arrays(self):
        C = ms.coo_matrix(ROW, COL, VAL, (3, 3))
        row, col, data = C.to_coo_arrays()
        np.testing.assert_array_equal(row, ROW)
        np.testing.assert_array_equal(col, COL)
        np.testing.assert_allclose(data, VAL)

    @needs_scipy
    def test_tocsr(self):
        C = ms.coo_matrix(ROW, COL, VAL, (3, 3))
        np.testing.assert_allclose(ms.to_scipy(C.tocsr()).toarray(), DENSE)

    def test_out_of_range_construction_raises(self):
        """coordinate2D only asserts, which is a no-op in a release build, so
        an out-of-range index would be stored and surface later as a wrong
        answer. The binding checks up front instead."""
        with pytest.raises(IndexError, match="row index 5"):
            ms.coo_matrix([5], [0], [1.0], (2, 2))
        with pytest.raises(IndexError, match="column index 9"):
            ms.coo_matrix([0], [9], [1.0], (2, 2))

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            ms.coo_matrix([0, 1], [0], [1.0], (2, 2))

    def test_insert_out_of_range_raises(self):
        C = ms.coo_matrix([0], [0], [1.0], (2, 2))
        with pytest.raises(IndexError):
            C.insert(5, 0, 1.0)


class TestCOODuplicates:
    """Duplicates accumulate rather than overwrite, matching
    scipy.sparse.coo_matrix. They stay separate until tocsr() folds them."""

    def test_duplicates_sum_on_read(self):
        C = ms.coo_matrix([0, 0], [0, 0], [1.0, 2.0], (2, 2))
        assert C.nnz == 2, "both triplets are still stored"
        assert C[0, 0] == 3.0, "reading sums them"

    @needs_scipy
    def test_tocsr_folds_them(self):
        C = ms.coo_matrix([0, 0], [0, 0], [1.0, 2.0], (2, 2))
        compressed = C.tocsr()
        assert compressed.nnz == 1
        assert ms.to_scipy(compressed).toarray()[0, 0] == 3.0

    @needs_scipy
    def test_matches_scipy(self):
        C = ms.coo_matrix([0, 0], [0, 0], [1.0, 2.0], (2, 2))
        reference = sp.coo_matrix(([1.0, 2.0], ([0, 0], [0, 0])), shape=(2, 2))
        assert C.nnz == reference.nnz
        np.testing.assert_allclose(ms.to_scipy(C).toarray(), reference.toarray())

    @needs_scipy
    def test_round_trip_preserves_duplicates(self):
        C = ms.coo_matrix([0, 0], [0, 0], [1.0, 2.0], (2, 2))
        assert ms.to_scipy(C).nnz == 2, "the round trip must not sum them early"


@needs_scipy
class TestELL:
    def test_from_csr(self, dtype):
        np_dt, suffix, _ = dtype
        E = ms.ell_matrix(sp.csr_matrix(DENSE.astype(np_dt)))
        assert E.shape == (3, 3)
        assert E.dtype == suffix
        assert E.max_width == 2, "the widest row has two entries"
        assert E.nnz == 6
        assert "SparseMatrixELL" in repr(E)

    def test_matvec(self, dtype):
        np_dt, _, tol = dtype
        E = ms.ell_matrix(sp.csr_matrix(DENSE.astype(np_dt)))
        np.testing.assert_allclose(E.matvec(X.astype(np_dt)).to_numpy(), DENSE @ X, rtol=tol)

    def test_round_trip(self):
        E = ms.ell_matrix(sp.csr_matrix(DENSE))
        np.testing.assert_allclose(ms.to_scipy(E).toarray(), DENSE)

    def test_accepts_an_mtl5_matrix_too(self):
        E = ms.ell_matrix(csr())
        np.testing.assert_allclose(ms.to_scipy(E).toarray(), DENSE)

    def test_element_access(self):
        E = ms.ell_matrix(sp.csr_matrix(DENSE))
        assert E[2, 0] == 5.0
        assert E[0, 2] == 0.0

    def test_to_ell_arrays_uses_minus_one_for_padding(self):
        """ell_matrix's own sentinel is size_type(-1), which would arrive in
        NumPy as a huge positive index. The binding maps it to -1."""
        ragged = sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 0.0]]))
        E = ms.ell_matrix(ragged)
        indices, data = E.to_ell_arrays()
        assert indices.shape == (2, 2)
        assert indices.min() == -1, "padding is -1"
        assert data[1, 1] == 0.0, "padded data slots are zero"

    def test_padding_ratio_is_zero_for_uniform_rows(self):
        E = ms.ell_matrix(sp.csr_matrix(DENSE))
        assert E.padding_ratio == pytest.approx(0.0)
        assert E.stored == E.nnz

    def test_padding_ratio_exposes_a_bad_fit(self):
        """One long row forces every other row to carry empty slots. This is
        the number that says 'use CSR instead', so it has to be right."""
        ragged = np.zeros((4, 4))
        ragged[0, :] = 1.0  # a full row
        ragged[1:, 0] = [2.0, 3.0, 4.0]  # one entry each
        E = ms.ell_matrix(sp.csr_matrix(ragged))
        assert E.max_width == 4
        assert E.nnz == 7
        assert E.stored == 16
        assert E.padding_ratio == pytest.approx(9 / 16)

    def test_empty_matrix_padding_ratio_is_defined(self):
        E = ms.ell_matrix(sp.csr_matrix(np.zeros((3, 3))))
        assert E.padding_ratio == 0.0

    def test_the_two_ratios_quoted_in_the_readme(self):
        """The README uses these to say when ELL is worth it. Pin them so the
        advice cannot drift away from what the code does."""
        laplacian = ms.ell_matrix(mtl5.generators.laplacian_2d(32, 32))
        assert laplacian.padding_ratio == pytest.approx(0.025, abs=5e-4)

        n = 200
        arrow = sp.lil_matrix((n, n))
        arrow.setdiag(1.0)
        arrow[0, :] = 1.0
        arrow[:, 0] = 1.0
        assert ms.ell_matrix(arrow.tocsr()).padding_ratio == pytest.approx(0.985, abs=5e-4)


class TestTransposeSpMV:
    """`rmatvec` uses MTL5's transpose view rather than a scipy round trip.
    Checked against a non-symmetric matrix so a no-op transpose would fail."""

    def test_rmatvec(self, dtype):
        np_dt, _, tol = dtype
        M = csr(np_dt)
        np.testing.assert_allclose(M.rmatvec(X.astype(np_dt)).to_numpy(), DENSE.T @ X, rtol=tol)

    def test_rmatvec_differs_from_matvec(self):
        M = csr()
        assert not np.allclose(M.matvec(X).to_numpy(), M.rmatvec(X).to_numpy())

    @needs_scipy
    def test_non_square(self):
        """The shapes have to swap, which a symmetric test would never catch."""
        rect = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])
        M = ms.from_scipy(sp.csr_matrix(rect))
        z = np.array([1.0, 2.0])
        out = M.rmatvec(z).to_numpy()
        assert len(out) == 3
        np.testing.assert_allclose(out, rect.T @ z)

    def test_accepts_a_vector_view(self):
        M = csr()
        np.testing.assert_allclose(M.rmatvec(mtl5.vector(X)).to_numpy(), DENSE.T @ X)

    @needs_scipy
    def test_length_mismatch_raises(self):
        M = ms.from_scipy(sp.csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])))
        with pytest.raises(ValueError, match="num_rows"):
            M.rmatvec(np.ones(3))

    @needs_scipy
    def test_linear_operator_uses_it(self):
        M = csr()
        lo = ms.as_linear_operator(M)
        np.testing.assert_allclose(lo @ X, DENSE @ X)
        np.testing.assert_allclose(lo.T @ X, DENSE.T @ X)

    @needs_scipy
    def test_tocoo(self):
        C = csr().tocoo()
        assert C.nnz == 6
        assert C.is_sorted
        np.testing.assert_allclose(ms.to_scipy(C).toarray(), DENSE)


@needs_scipy
class TestNoCSC:
    """MTL5's compressed2D takes tag::col_major but ignores it — the inserter,
    element access and mult all treat the storage as row-major. There is
    therefore no CSC container to bind, and scipy CSC input is converted.
    """

    def test_csc_input_becomes_csr(self):
        M = ms.from_scipy(sp.csc_matrix(DENSE))
        assert "SparseMatrix_f64" in repr(M)
        np.testing.assert_allclose(ms.to_scipy(M).toarray(), DENSE)

    def test_no_csc_class_is_exported(self):
        """If MTL5 ever implements col_major and a CSC binding lands, this
        should fail and be replaced by real CSC coverage."""
        assert not [n for n in ms.__all__ if "CSC" in n.upper()]


class TestPublicSurface:
    def test_new_names_are_exported(self):
        for name in (
            "SparseMatrixCOO_f32",
            "SparseMatrixCOO_f64",
            "SparseMatrixELL_f32",
            "SparseMatrixELL_f64",
            "coo_matrix",
            "ell_matrix",
        ):
            assert name in ms.__all__, f"{name} missing from mtl5.sparse.__all__"
            assert hasattr(ms, name)

    def test_dtype_is_rejected_clearly(self):
        with pytest.raises(TypeError, match="float32, float64"):
            ms.coo_matrix([0], [0], np.array([1], dtype=np.int64), (2, 2))


class TestCSRValidation:
    """The CSR constructor checks its arrays, as scipy's check_format() does
    (#274). Before, an out-of-range column index was stored, and matvec read
    past the end of x: csr_matrix([1, 2], [0, 9], [0, 1, 2], (2, 2)) @ [1, 1]
    returned [1.0, 1.38e-309]."""

    @pytest.mark.parametrize(
        "indices, indptr, match",
        [
            ([0, 9], [0, 1, 2], "column index 9 at position 1 is out of range for 2 columns"),
            ([0, 2], [0, 1, 2], "column index 2 at position 1"),
            ([-1, 0], [0, 1, 2], "column index -1 at position 0"),
            ([0, 1], [0, 1, 1], r"indptr\[-1\] = 1 must equal the number of entries, 2"),
            ([0, 1], [0, 1, 3], r"indptr\[-1\] = 3"),
            ([0, 1], [0, 2, 1], r"non-decreasing, but indptr\[2\] = 1 < indptr\[1\] = 2"),
            ([0, 1], [1, 1, 2], r"indptr\[0\] must be 0, got 1"),
        ],
    )
    def test_invalid_arrays_raise(self, indices, indptr, match):
        with pytest.raises(ValueError, match=match):
            ms.csr_matrix(np.array([1.0, 2.0]), indices, indptr, (2, 2))

    def test_wrong_indptr_length_raises(self):
        with pytest.raises(ValueError, match="nrows \\+ 1"):
            ms.csr_matrix(np.array([1.0, 2.0]), [0, 1], [0, 2], (2, 2))

    def test_a_valid_matrix_is_unchanged(self, dtype):
        np_dt, _, tol = dtype
        A = csr(np_dt)
        np.testing.assert_allclose(A.matvec(X.astype(np_dt)).to_numpy(), DENSE @ X, rtol=tol)
        indptr, indices, data = A.to_csr_arrays()
        np.testing.assert_array_equal(indptr, INDPTR)
        np.testing.assert_array_equal(indices, INDICES)
        np.testing.assert_allclose(data, CSR_VAL)

    def test_empty_rows_and_an_empty_matrix(self):
        A = ms.csr_matrix(np.array([7.0]), [1], [0, 0, 1, 1], (3, 2))
        np.testing.assert_allclose(A.matvec(np.array([1.0, 2.0])).to_numpy(), [0.0, 14.0, 0.0])
        E = ms.csr_matrix(np.array([], dtype=np.float64), [], [0, 0, 0], (2, 2))
        assert E.nnz == 0
        np.testing.assert_allclose(E.matvec(np.ones(2)).to_numpy(), [0.0, 0.0])

    def test_an_unsorted_row_is_sorted(self):
        """MTL5's element access is a binary search within the row, so it needs
        sorted rows. scipy allows unsorted ones; they are sorted on the way in."""
        # Row 0 holds (1, 2.0), (0, 1.0); row 2 holds (2, 6.0), (0, 5.0).
        A = ms.csr_matrix(
            np.array([2.0, 1.0, 3.0, 4.0, 6.0, 5.0]), [1, 0, 1, 2, 2, 0], INDPTR, (3, 3)
        )
        _, indices, data = A.to_csr_arrays()
        np.testing.assert_array_equal(indices, INDICES)
        np.testing.assert_allclose(data, CSR_VAL)
        np.testing.assert_allclose(A.matvec(X).to_numpy(), DENSE @ X)
        np.testing.assert_allclose(dense_of(A.tocoo()), DENSE)

    def test_repeated_columns_are_summed(self):
        """As scipy's sum_duplicates() does, in input order."""
        A = ms.csr_matrix(np.array([1.0, 2.0, 3.0, 4.0]), [0, 1, 0, 1], [0, 3, 4], (2, 2))
        assert A.nnz == 3
        indptr, indices, data = A.to_csr_arrays()
        np.testing.assert_array_equal(indptr, [0, 2, 3])
        np.testing.assert_array_equal(indices, [0, 1, 1])
        np.testing.assert_allclose(data, [4.0, 2.0, 4.0])

    @needs_scipy
    def test_unsorted_scipy_input(self):
        U = sp.csr_matrix(
            (
                np.array([2.0, 1.0, 4.0, 3.0, 6.0, 5.0]),
                np.array([1, 0, 2, 1, 2, 0]),
                np.array(INDPTR),
            ),
            shape=(3, 3),
        )
        assert not U.has_sorted_indices
        M = ms.from_scipy(U)
        np.testing.assert_array_equal(M.to_csr_arrays()[1], INDICES)
        np.testing.assert_allclose(ms.to_scipy(M).toarray(), DENSE)

    @needs_scipy
    def test_duplicate_scipy_input(self):
        D = sp.csr_matrix(
            (np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2)
        )
        assert not D.has_canonical_format
        M = ms.from_scipy(D)
        assert M.nnz == 2
        np.testing.assert_allclose(ms.to_scipy(M).toarray(), D.toarray())

    @needs_scipy
    def test_read_only_scipy_input(self):
        S = sp.csr_matrix(DENSE)
        for a in (S.data, S.indices, S.indptr):
            a.setflags(write=False)
        np.testing.assert_allclose(ms.from_scipy(S).matvec(X).to_numpy(), DENSE @ X)

    @needs_scipy
    @pytest.mark.parametrize("dt", [np.int64, np.int32, bool])
    def test_integer_and_bool_scipy_input_is_refused(self, dt):
        with pytest.raises(TypeError, match="Supported: float32, float64"):
            ms.from_scipy(sp.csr_matrix(DENSE.astype(dt)))


class TestCOOAndELLIndexing:
    """COO and ELL follow the shared index rule (#274): negative indices count
    from the end, bools are refused, and an IndexError names the index and the
    axis. Before, C[-1, 0] raised TypeError and C[5, 0] an empty IndexError."""

    def coo(self):
        return ms.coo_matrix(ROW, COL, VAL, (3, 3))

    @pytest.mark.parametrize("make", ["coo", "ell"])
    def test_negative_indices_read_from_the_end(self, make):
        A = self.coo() if make == "coo" else ell()
        assert A[-1, 0] == 5.0
        assert A[0, -2] == 2.0
        assert A[-3, -3] == 1.0
        np.testing.assert_allclose(dense_of(A), DENSE)

    @pytest.mark.parametrize("make", ["coo", "ell"])
    @pytest.mark.parametrize(
        "key, match",
        [
            ((3, 0), "index 3 out of range for axis 0 with size 3"),
            ((-4, 0), "index -4 out of range for axis 0 with size 3"),
            ((0, 3), "index 3 out of range for axis 1 with size 3"),
        ],
    )
    def test_out_of_range_names_the_axis(self, make, key, match):
        A = self.coo() if make == "coo" else ell()
        with pytest.raises(IndexError, match=match):
            A[key]

    @pytest.mark.parametrize("make", ["coo", "ell"])
    @pytest.mark.parametrize(
        "key, match",
        [
            ((True, 0), "not bool"),
            ((0, np.bool_(True)), "not numpy.bool"),
            ((0, 1.5), "not float"),
            ((0,), "tuple of two integers"),
        ],
    )
    def test_bad_keys_are_type_errors(self, make, key, match):
        A = self.coo() if make == "coo" else ell()
        with pytest.raises(TypeError, match=match):
            A[key]

    def test_numpy_integers_are_accepted(self):
        assert self.coo()[np.int64(2), np.int32(0)] == 5.0

    def test_insert_takes_negative_indices(self):
        C = ms.coo_matrix([0], [0], [1.0], (2, 3))
        C.insert(-1, -1, 7.0)
        assert C[1, 2] == 7.0
        row, col, _ = C.to_coo_arrays()
        np.testing.assert_array_equal(row, [0, 1])
        np.testing.assert_array_equal(col, [0, 2])

    def test_insert_out_of_range_names_the_axis(self):
        C = ms.coo_matrix([0], [0], [1.0], (2, 3))
        with pytest.raises(IndexError, match="index 2 out of range for axis 0 with size 2"):
            C.insert(2, 0, 1.0)
        with pytest.raises(IndexError, match="index -4 out of range for axis 1 with size 3"):
            C.insert(0, -4, 1.0)
        with pytest.raises(TypeError, match="not bool"):
            C.insert(True, 0, 1.0)
        assert C.nnz == 1, "a refused insert stores nothing"


class TestCOOAndELLTranspose:
    """COO and ELL have rmatvec too, so a LinearOperator over them has a
    transpose (#274). Before, as_linear_operator(coo).rmatvec raised
    AttributeError, which broke scipy's lsqr, lsmr and .H."""

    RECT = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])  # non-square, so shapes swap

    def make(self, kind, np_dt=np.float64, rect=False):
        if rect:
            A = ms.csr_matrix(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np_dt), [0, 1, 1, 2], [0, 2, 4], (2, 3)
            )
        else:
            A = csr(np_dt)
        return A.tocoo() if kind == "coo" else ms.ell_matrix(A)

    @pytest.mark.parametrize("kind", ["coo", "ell"])
    def test_rmatvec(self, kind, dtype):
        np_dt, _, tol = dtype
        A = self.make(kind, np_dt)
        got = A.rmatvec(X.astype(np_dt)).to_numpy()
        assert got.dtype == np_dt
        np.testing.assert_allclose(got, DENSE.T @ X, rtol=tol)
        np.testing.assert_allclose(
            A.rmatvec(mtl5.vector(X.astype(np_dt))).to_numpy(), DENSE.T @ X, rtol=tol
        )

    @pytest.mark.parametrize("kind", ["coo", "ell"])
    def test_non_square(self, kind):
        A = self.make(kind, rect=True)
        z = np.array([1.0, 2.0])
        out = A.rmatvec(z).to_numpy()
        assert out.shape == (3,)
        np.testing.assert_allclose(out, self.RECT.T @ z)

    def test_coo_duplicates_are_summed(self):
        C = ms.coo_matrix([0, 0, 1], [1, 1, 0], [1.0, 2.0, 5.0], (2, 2))
        np.testing.assert_allclose(C.rmatvec(np.array([1.0, 10.0])).to_numpy(), [50.0, 3.0])

    def test_ell_padding_is_skipped(self):
        # Row 1 has one entry, so ELL pads it; the padded slot must not count.
        E = ms.ell_matrix(ms.csr_matrix(np.array([1.0, 2.0, 3.0]), [0, 1, 1], [0, 2, 3], (2, 2)))
        assert E.padding_ratio > 0
        np.testing.assert_allclose(E.rmatvec(np.array([1.0, 10.0])).to_numpy(), [1.0, 32.0])

    @pytest.mark.parametrize("kind", ["coo", "ell"])
    def test_length_mismatch_raises(self, kind):
        A = self.make(kind, rect=True)
        with pytest.raises(ValueError, match="num_rows"):
            A.rmatvec(np.ones(3))
        with pytest.raises(ValueError, match="num_rows"):
            A.rmatvec(mtl5.vector(np.ones(3)))

    @pytest.mark.parametrize("kind", ["coo", "ell"])
    def test_empty(self, kind):
        A = ms.csr_matrix(np.array([], dtype=np.float64), [], [0, 0, 0], (2, 3))
        A = A.tocoo() if kind == "coo" else ms.ell_matrix(A)
        np.testing.assert_allclose(A.rmatvec(np.ones(2)).to_numpy(), np.zeros(3))

    @needs_scipy
    @pytest.mark.parametrize("kind", ["coo", "ell"])
    def test_linear_operator_transpose_and_lsqr(self, kind):
        from scipy.sparse.linalg import lsqr

        A = self.make(kind, rect=True)
        lo = ms.as_linear_operator(A)
        z = np.array([1.0, 2.0])
        np.testing.assert_allclose(lo.T @ z, self.RECT.T @ z)
        np.testing.assert_allclose(lo.H @ z, self.RECT.T @ z)
        b = np.array([3.0, 5.0])
        x = lsqr(lo, b, atol=1e-14, btol=1e-14)[0]
        np.testing.assert_allclose(x, np.linalg.lstsq(self.RECT, b, rcond=None)[0], atol=1e-10)
