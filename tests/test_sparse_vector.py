"""MTL5's sparse vector: sorted (index, value) pairs (MTL5 example 9A).

``mtl5.sparse.sparse_vector`` and the ``SparseVector_f32`` / ``_f64`` classes
bind ``mtl::vec::sparse_vector``: insert, read, accumulate through
``vec_inserter`` with ``update_plus``, ``crop``, and a dot product with a
dense vector over the stored entries only.
"""

import numpy as np
import pytest

import mtl5.sparse as ms


def test_inserts_in_any_order_are_stored_sorted():
    v = ms.sparse_vector(10)
    assert (v.size, v.nnz, len(v), v.shape) == (10, 0, 10, (10,))
    v.insert(7, 3.14)
    v.insert(2, 1.41)
    v.insert(5, 2.72)
    assert v.items() == [(2, 1.41), (5, 2.72), (7, 3.14)]
    assert v.indices.tolist() == [2, 5, 7]
    assert v.indices.dtype == np.int64
    np.testing.assert_array_equal(v.values, [1.41, 2.72, 3.14])


def test_reads():
    v = ms.sparse_vector(10, [2, 7], [1.5, -2.0])
    assert v[2] == 1.5 and v[3] == 0.0 and v[-3] == -2.0
    assert 2 in v and 3 not in v and -3 in v and 99 not in v
    with pytest.raises(IndexError, match="index 10 out of range .* size 10"):
        v[10]
    with pytest.raises(IndexError):
        v[-11]


def test_insert_overwrites_and_add_accumulates():
    v = ms.sparse_vector(4)
    v[1] = 2.0
    v.insert(1, 5.0)
    assert v.items() == [(1, 5.0)]
    v.add(1, 1.0)
    v.add(3, 4.0)  # absent: stored
    assert v.items() == [(1, 6.0), (3, 4.0)]


def test_word_counts():
    # The C++ example's inserter with update_plus.
    words = [1, 3, 1, 5, 3, 3]
    counts = ms.sparse_vector(8, words, np.ones(len(words)), accumulate=True)
    assert counts.items() == [(1, 2.0), (3, 3.0), (5, 1.0)]
    counts.accumulate(np.array([5, 7]), np.array([2.0, 1.0]))
    assert counts.items() == [(1, 2.0), (3, 3.0), (5, 3.0), (7, 1.0)]


def test_without_accumulate_the_last_value_stays():
    v = ms.sparse_vector(4, [2, 2], [1.0, 9.0])
    assert v.items() == [(2, 9.0)]


def test_a_bad_batch_changes_nothing():
    v = ms.sparse_vector(5, [0], [1.0])
    with pytest.raises(IndexError, match="index 5"):
        v.accumulate(np.array([1, 5]), np.array([1.0, 1.0]))
    assert v.items() == [(0, 1.0)]
    with pytest.raises(ValueError, match="same length"):
        v.accumulate(np.array([1]), np.array([1.0, 2.0]))
    with pytest.raises(IndexError, match="index 5"):
        ms.sparse_vector(5, [1, 5], [1.0, 1.0])
    with pytest.raises(ValueError, match="both"):
        ms.sparse_vector(5, [1])


def test_crop():
    # The C++ example's thresholding.
    v = ms.sparse_vector(20, [0, 3, 7, 10, 15, 18], [5.0, 0.001, -3.2, 0.0005, 8.1, -0.0001])
    v.crop(0.01)
    assert v.items() == [(0, 5.0), (7, -3.2), (15, 8.1)]
    v.crop(3.2)  # |x| < threshold goes: -3.2 stays
    assert v.indices.tolist() == [0, 7, 15]
    with pytest.raises(ValueError, match=">= 0"):
        v.crop(-1.0)
    with pytest.raises(ValueError):
        v.crop(float("nan"))


def test_a_stored_zero():
    v = ms.sparse_vector(3, [1], [0.0])
    assert v.nnz == 1 and 1 in v
    v.crop(1e-300)
    assert v.nnz == 0


def test_dot_with_a_dense_vector():
    n = 1000
    v = ms.sparse_vector(n, [10, 100, 500, 750, 999], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert v.dot(np.ones(n)) == 15.0
    x = np.random.default_rng(0).standard_normal(n)
    assert v.dot(x) == pytest.approx(v.to_numpy() @ x, rel=1e-15)
    with pytest.raises(ValueError, match="length 3, the sparse one size 1000"):
        v.dot(np.ones(3))


def test_to_numpy_and_nbytes():
    v = ms.sparse_vector(6, [4, 1], [2.0, 3.0])
    np.testing.assert_array_equal(v.to_numpy(), [0, 3, 0, 0, 2, 0])
    assert v.nbytes == 2 * (8 + 8)
    assert ms.sparse_vector(6, [4], [1.0], dtype="f32").nbytes == 8 + 4


def test_clear_keeps_the_size():
    v = ms.sparse_vector(6, [4, 1], [2.0, 3.0])
    v.clear()
    assert (v.size, v.nnz) == (6, 0)


def test_f32():
    v = ms.sparse_vector(4, [0, 2], [1.5, 2.5], dtype="f32")
    assert isinstance(v, ms.SparseVector_f32) and v.dtype == "f32"
    assert v.values.dtype == np.float32
    assert v.dot(np.ones(4, np.float32)) == 4.0
    with pytest.raises(TypeError, match="dtype"):
        ms.sparse_vector(4, dtype="f16")


def test_repr():
    assert repr(ms.sparse_vector(10, [1], [1.0])) == "mtl5.sparse.SparseVector_f64(size=10, nnz=1)"


def test_indices_are_checked_before_int64():
    # A uint64 2**64 - 1 must not wrap to -1, the last entry.
    huge = np.array([2**64 - 1], dtype=np.uint64)
    for accumulate in (False, True):
        with pytest.raises(IndexError, match="index 18446744073709551615 out of range"):
            ms.sparse_vector(5, huge, [7.0], accumulate=accumulate)
    ok = ms.sparse_vector(5, np.array([4, 0], dtype=np.uint64), [1.0, 2.0])
    assert ok.items() == [(0, 2.0), (4, 1.0)]
    assert ms.sparse_vector(5, np.array([-1], dtype=np.int8), [3.0]).items() == [(4, 3.0)]


def test_indices_must_be_integers():
    # 2.7 would truncate to 2 without a word.
    with pytest.raises(TypeError, match="integers, not float64"):
        ms.sparse_vector(5, [2.7], [1.0])
    with pytest.raises(TypeError, match="integers, not bool"):
        ms.sparse_vector(5, np.array([True]), [1.0])
    assert ms.sparse_vector(5, [], []).nnz == 0


def test_accumulate_takes_only_int64_indices():
    # Converted implicitly, a uint64 2**64 - 1 would wrap to -1 and 1.9 to 1.
    v = ms.sparse_vector(5)
    with pytest.raises(TypeError):
        v.accumulate(np.array([1, 2**64 - 1], dtype=np.uint64), np.ones(2))
    with pytest.raises(TypeError):
        v.accumulate(np.array([1.9]), np.ones(1))
    assert v.nnz == 0
    v.accumulate(np.array([1, -1], dtype=np.int64), np.ones(2))
    assert v.items() == [(1, 1.0), (4, 1.0)]


def test_a_size_beyond_int64_is_refused():
    with pytest.raises(ValueError, match="exceeds the int64 index range"):
        ms.SparseVector_f64(2**63)
    v = ms.SparseVector_f64(2**63 - 1)
    v.insert(0, 1.0)
    assert v[0] == 1.0 and v[-1] == 0.0


def _reference(size, indices, values, accumulate):
    """What the build means, entry by entry in input order."""
    out = {}
    for i, x in zip(indices, values):
        i = i + size if i < 0 else i
        out[i] = out.get(i, 0.0) + x if accumulate else x
    return sorted(out.items())


@pytest.mark.parametrize("accumulate", [False, True])
def test_unsorted_and_negative_repeats(accumulate):
    """#223: the build now sorts before inserting (it was O(k^2) for unsorted
    input), so check that the repeat rules survived the sort: the last value
    kept, or the values summed, with a negative index meeting its positive
    twin."""
    idx = [5, -2, 0, 3, 5, 8, -10, 3, 0, -5]
    val = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    v = ms.sparse_vector(10, idx, val, accumulate=accumulate)
    assert v.items() == _reference(10, idx, val, accumulate)


@pytest.mark.parametrize("accumulate", [False, True])
def test_a_large_random_build_matches_the_reference(accumulate):
    rng = np.random.default_rng(7)
    n, k = 500, 5000
    idx = rng.integers(-n, n, k)
    val = rng.standard_normal(k)
    v = ms.sparse_vector(n, idx, val, accumulate=accumulate)
    ref = _reference(n, idx.tolist(), val.tolist(), accumulate)
    assert v.indices.tolist() == [i for i, _ in ref]
    np.testing.assert_allclose(v.values, [x for _, x in ref], rtol=1e-12)


def test_repeats_are_summed_in_input_order():
    """Floating addition does not reassociate: 1e16 - 1e16 + 1 is 1, while
    1e16 + 1 - 1e16 is 0. Index 2 is reached once through -8, between other
    entries, so the sort must keep each index's values in input order."""
    v = ms.sparse_vector(10, [2, 5, -8, 0, 2], [1e16, 3.0, -1e16, 7.0, 1.0], accumulate=True)
    assert v.items() == [(0, 7.0), (2, 1.0), (5, 3.0)]


def test_the_last_negative_zero_is_kept():
    v = ms.sparse_vector(4, [1, 1], [3.0, -0.0])
    assert v.items() == [(1, 0.0)] and np.signbit(v.values[0])


def test_size_zero():
    v = ms.sparse_vector(0)
    assert (v.size, v.nnz) == (0, 0)
    v = ms.sparse_vector(0, [], [])
    assert v.nnz == 0
    with pytest.raises(IndexError):
        ms.sparse_vector(0, [0], [1.0])


def test_f32_dot_with_a_float64_vector():
    v = ms.sparse_vector(4, [0, 2], [1.5, 2.5], dtype="f32")
    assert v.dot(np.ones(4, np.float64)) == pytest.approx(4.0)


def _best_time(f, repeat=5):
    import time

    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


@pytest.mark.perf
@pytest.mark.parametrize("accumulate", [False, True])
def test_an_unsorted_build_stays_near_linear(accumulate):
    """#223: each entry was inserted into the sorted storage as it came, so an
    unsorted build of k entries was O(k^2); it now sorts first (#226). Ten
    times the entries must cost about ten times as much, not a hundred: the
    band's ceiling of 40 is 4x above n log n and 2.5x below quadratic. Measured
    at 10.5x (k = 1e4: 1.9 ms, 1e5: 20 ms)."""
    rng = np.random.default_rng(0)

    def build(k):
        idx = rng.permutation(10 * k)[:k]
        vals = np.ones(k)
        return lambda: ms.sparse_vector(10 * k, idx, vals, accumulate=accumulate)

    small, large = build(10**4), build(10**5)
    ratio = _best_time(large) / _best_time(small)
    assert ratio < 40, f"a 10x larger unsorted build took {ratio:.1f}x as long"


@pytest.mark.parametrize("dtype, np_dt", [("f32", np.float32), ("f64", np.float64)])
class TestEveryOperationInBothPrecisions:
    """SparseVector_f32 runs the same code as _f64 with a different element
    type; until #274 it was tested in a few lines only."""

    def test_insert_read_and_negative_indices(self, dtype, np_dt):
        v = ms.sparse_vector(6, dtype=dtype)
        v.insert(4, 1.25)
        v[-5] = 2.5
        assert v.items() == [(1, 2.5), (4, 1.25)]
        assert v[-2] == 1.25 and v[0] == 0.0
        assert -5 in v and 0 not in v
        with pytest.raises(IndexError, match="index 6 out of range"):
            v[6]
        with pytest.raises(IndexError, match="index -7 out of range"):
            v.insert(-7, 1.0)

    def test_add_and_accumulate(self, dtype, np_dt):
        v = ms.sparse_vector(
            8, [1, 3, 1], np.array([1.0, 2.0, 0.5], dtype=np_dt), dtype=dtype, accumulate=True
        )
        assert v.items() == [(1, 1.5), (3, 2.0)]
        v.add(-1, 4.0)
        v.accumulate(np.array([3, 7]), np.array([1.0, 1.0], dtype=np_dt))
        assert v.items() == [(1, 1.5), (3, 3.0), (7, 5.0)]

    def test_values_keep_the_element_type(self, dtype, np_dt):
        v = ms.sparse_vector(4, [0, 2], [0.1, 0.2], dtype=dtype)
        assert v.values.dtype == np_dt
        assert v.to_numpy().dtype == np_dt
        np.testing.assert_array_equal(v.values, np.array([0.1, 0.2], dtype=np_dt))
        np.testing.assert_array_equal(v.indices, [0, 2])

    def test_crop_and_clear(self, dtype, np_dt):
        v = ms.sparse_vector(5, [0, 2, 4], [1.0, 1e-3, -2.0], dtype=dtype)
        v.crop(1e-2)
        assert v.indices.tolist() == [0, 4]
        v.clear()
        assert (v.size, v.nnz) == (5, 0)

    def test_dot(self, dtype, np_dt):
        n = 300
        idx = np.arange(0, n, 7)
        val = np.linspace(-1.0, 1.0, idx.size).astype(np_dt)
        v = ms.sparse_vector(n, idx, val, dtype=dtype)
        x = np.random.default_rng(3).standard_normal(n).astype(np_dt)
        ref = float(val.astype(np.float64) @ x[idx].astype(np.float64))
        rtol = 1e-5 if dtype == "f32" else 1e-14
        assert v.dot(x) == pytest.approx(ref, rel=rtol)

    def test_a_bad_batch_changes_nothing(self, dtype, np_dt):
        v = ms.sparse_vector(5, [0], [1.0], dtype=dtype)
        with pytest.raises(IndexError, match="index 5"):
            v.accumulate(np.array([1, 5]), np.array([1.0, 1.0], dtype=np_dt))
        assert v.items() == [(0, 1.0)]
