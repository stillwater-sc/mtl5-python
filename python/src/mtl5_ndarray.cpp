// mtl5-python -- the N-dimensional array layer (mtl/array).
//
// `mtl::array::ndarray<T, N, Order>` carries its rank as a template parameter,
// so a binding has to fix the ranks up front. Ranks 1-4 are instantiated for
// float32 and float64; `mtl5.array.asarray` dispatches on the input's ndim and
// refuses rank 5+ rather than silently flattening.
//
// Two things differ from a direct pass-through of the upstream calls.
//
// **reshape.** `ndarray::reshape` used to guard on `is_contiguous()` -- meaning
// "contiguous in *either* C or F order" -- and then build the result using the
// array's own `Order`, so a transposed C-order array passed the guard and was
// read back with the wrong strides:
// `[[1,2,3],[4,5,6]].transpose().reshape(6)` returned `[1,2,3,4,5,6]` where
// NumPy gives `[1,4,2,5,3,6]`, with nothing raised. Filed as
// stillwater-sc/mtl5#359 and fixed upstream: it now tests contiguity in the
// array's own order and throws on the case it cannot alias.
//
// This binding still does not call it, for a different reason. Throwing is the
// right answer for a C++ caller but not NumPy's contract, where reshape never
// errors -- it returns a view when the layout allows and a copy when it does
// not. So `reshape` here checks own-order contiguity, aliases when that holds
// and materialises a logical-order copy otherwise.
//
// **Slicing.** `mtl::array::slice` derives the result rank at compile time from
// the argument *types* (`count_kept_dims<Args...>`), so a Python caller, whose
// index tuple is a runtime value, cannot reach it without instantiating every
// combination of {int, range, all} over every rank -- 3^N per rank per dtype.
// `__getitem__` instead computes the sliced shape, strides and base offset and
// builds the view through ndarray's (pointer, shape, strides) constructor,
// which is the same primitive `slice` is built on.
//
// Lifetime: a method that returns a view keeps the array it borrows from alive,
// so the parent cannot be collected first. `asarray` and the `as_ndarray`
// converters do that with nb::keep_alive<0, 1>, the declarative form.
//
// `__getitem__`, `reshape` and `ravel` cannot: each returns a view on one path
// and a copy (or, for a fully-integer index, a scalar) on another, while the
// annotation applies to every return of a `.def`. Pinning a large parent array
// to an independent copy of itself is a memory-retention bug, so those three
// call `keep_view_alive` on exactly the aliasing paths. See its comment below --
// that split is the reason the port to nanobind 3 was not a one-line rename.

#include "mtl5_index.hpp"
#include "mtl5_types.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <mtl/array/broadcast.hpp>
#include <mtl/array/ndarray.hpp>
#include <mtl/array/operations.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nb::literals;

namespace {

namespace ma = mtl::array;

/// Tie `patient`'s lifetime to `nurse`: the patient cannot be collected while
/// the nurse is alive. Used where we hand back a VIEW that aliases another
/// array's memory, so the buffer cannot be freed out from under it.
///
/// Spelled here rather than at the call sites because nanobind moved it. 2.x
/// exposed a free `nb::detail::keep_alive(nurse, patient)`; 3.x routes the same
/// operation through a backend slot that has to be handed this extension's
/// context pointer. `NB_CTX` resolves to that pointer in extension code (it is
/// only unavailable inside nanobind's own build, under NB_BUILD), so the 3.x
/// form is usable directly -- it just cannot be spelled the old way.
///
/// Both branches are still nanobind-internal API. The alternative is the public
/// `nb::keep_alive<Nurse, Patient>` annotation, which does NOT fit here: it
/// applies unconditionally to every return of a `.def`, and all three callers
/// below return a view on one path and a copy (or a scalar) on another. Pinning
/// the parent to a copy would be a silent memory-retention regression -- a
/// large source array held alive by an independent copy of it -- so the
/// conditional, per-path call is the behaviour to preserve, not an accident.
inline void keep_view_alive(nb::handle nurse, nb::handle patient) {
#if defined(NB_VERSION_MAJOR) && NB_VERSION_MAJOR >= 3
    NB_CALL(keep_alive_py)(NB_CTX, nurse.ptr(), patient.ptr());
#else
    nb::detail::keep_alive(nurse.ptr(), patient.ptr());
#endif
}

/// An ndarray plus, when it borrows NumPy memory, the object owning it.
///
/// `owner` defaults to a NULL handle rather than `nb::none()`. That matters:
/// `copy`, the arithmetic operators and the axis reductions all construct an
/// NDArrayView inside a `nogil` scope, and `nb::none()` would incref Py_None
/// with the GIL released -- a data race on any interpreter that refcounts it
/// (CPython < 3.12, and free-threaded builds). A NULL handle touches nothing:
/// nanobind's copy path is Py_XINCREF, which is a no-op on null.
template <typename T, std::size_t N>
struct NDArrayView {
    ma::ndarray<T, N> arr;
    nb::object owner;   // NULL when this array owns its memory

    NDArrayView() = default;
    explicit NDArrayView(ma::ndarray<T, N> a, nb::object o = nb::object())
        : arr(std::move(a)), owner(std::move(o)) {}

    bool is_view() const { return arr.is_view() || owner.is_valid(); }
};

template <std::size_t N>
ma::shape<N> shape_from(const std::vector<std::size_t>& v) {
    if (v.size() != N)
        throw nb::value_error(
            ("shape must have " + std::to_string(N) + " entries").c_str());
    ma::shape<N> sh;
    for (std::size_t i = 0; i < N; ++i) sh[i] = v[i];
    return sh;
}

template <typename T, std::size_t N>
std::vector<std::size_t> shape_vec(const ma::ndarray<T, N>& a) {
    std::vector<std::size_t> out(N);
    for (std::size_t i = 0; i < N; ++i) out[i] = a.extent(i);
    return out;
}

/// Whether the elements are packed without gaps in C order (`c_order`) or F
/// order, by NumPy's rule: the stride of an extent-1 axis is never used, so it
/// does not count, and an empty array is contiguous (#268). Comparing every
/// stride, as before, copied an array whose only odd stride sat on an extent-1
/// axis, such as a[:, None] or a[0:1].
template <typename T, std::size_t N>
bool is_packed(const ma::ndarray<T, N>& a, bool c_order) {
    const auto& sh = a.get_shape();
    const auto& st = a.get_strides();
    for (std::size_t d = 0; d < N; ++d)
        if (sh[d] == 0) return true;
    std::size_t expected = 1;
    for (std::size_t k = 0; k < N; ++k) {
        const std::size_t d = c_order ? N - 1 - k : k;
        if (sh[d] != 1 && st[d] != expected) return false;
        expected *= sh[d];
    }
    return true;
}

/// Contiguity in the array's OWN order. `ndarray::is_contiguous()` answers the
/// weaker "in either order", which is what makes its reshape unsound.
template <typename T, std::size_t N>
bool is_c_contiguous(const ma::ndarray<T, N>& a) {
    return is_packed(a, true);
}

/// a * b for two extents, or a ValueError when it does not fit in size_t.
inline std::size_t checked_extent_product(std::size_t a, std::size_t b,
                                          const char* who = "reshape") {
    if (b != 0 && a > static_cast<std::size_t>(-1) / b)
        throw nb::value_error(
            (std::string(who) + ": the shape's size does not fit in size_t").c_str());
    return a * b;
}

/// Visit every element in logical (C) order, passing its memory offset.
template <typename T, std::size_t N, typename F>
void each_offset(const ma::ndarray<T, N>& a, F&& f) {
    const auto& sh = a.get_shape();
    const auto& st = a.get_strides();
    std::array<std::size_t, N> idx{};
    const std::size_t total = a.size();
    for (std::size_t k = 0; k < total; ++k) {
        std::size_t off = 0;
        for (std::size_t d = 0; d < N; ++d) off += idx[d] * st[d];
        f(off);
        for (std::size_t d = N; d-- > 0;) {
            if (++idx[d] < sh[d]) break;
            idx[d] = 0;
        }
    }
}

/// The sum of the elements, accumulated in double. A float32 array summed in
/// float32, one element at a time, loses digits with every term: 10^7 entries
/// of 0.1f gave 1087937, not 1e6 (#301). NumPy's float32 sum is pairwise.
template <typename T, std::size_t N>
double wide_sum(const ma::ndarray<T, N>& a) {
    const T* p = a.data();
    double s = 0.0;
    each_offset(a, [&](std::size_t off) { s += static_cast<double>(p[off]); });
    return s;
}

/// min or max, NaN if any element is NaN, as NumPy gives. ma::min/ma::max
/// seed from the first element and compare with < or >, which a NaN never
/// satisfies, so the answer depended on where the NaN sat (#301).
template <bool Max, typename T, std::size_t N>
T nan_extreme(const ma::ndarray<T, N>& a) {
    const T* p = a.data();
    bool first = true, nan = false;
    T best{};
    each_offset(a, [&](std::size_t off) {
        if (nan) return;
        const T x = p[off];
        if (x != x) {
            nan = true;
            best = x;
        } else if (first || (Max ? x > best : x < best)) {
            best = x;
            first = false;
        }
    });
    return best;
}

/// A fresh C-contiguous array holding the elements in logical order.
template <typename T, std::size_t N>
ma::ndarray<T, N> dense_copy(const ma::ndarray<T, N>& a) {
    ma::ndarray<T, N> out(a.get_shape());
    const T* src = a.data();
    T* dst = out.data();
    std::size_t k = 0;
    each_offset(a, [&](std::size_t off) { dst[k++] = src[off]; });
    return out;
}

/// The view an index expression selects: a base offset, plus the extent and
/// stride of each axis of the result. A rank of 0 means every axis was indexed
/// by an integer, and the result is a scalar.
struct KeyView {
    std::size_t base = 0;
    std::size_t rank = 0;
    std::array<std::size_t, 4> shape{};
    std::array<std::size_t, 4> strides{};
};

/// Resolve a Python index against an array of the given extents and strides,
/// as NumPy does for basic indexing. Each entry of a tuple key (or the key
/// itself) is one of:
///   - an integer: picks one position and drops the axis; negative counts from
///     the end. bool and numpy.bool are refused, as tensor indexing refuses
///     them (#254): NumPy reads them as a mask, not as 0 and 1;
///   - a slice: keeps the axis (positive steps only: MTL5 strides are
///     unsigned);
///   - None: adds an axis of extent 1 to the result (#268);
///   - `...`: as many full slices as the other entries leave axes (#268).
/// Axes the key does not reach are kept whole. The result's rank must be at
/// most 4, the highest rank instantiated.
template <std::size_t N>
KeyView resolve_key(nb::handle key, const std::array<std::size_t, N>& extents,
                    const std::array<std::size_t, N>& strides) {
    std::vector<nb::handle> items;
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) items.push_back(h);
    } else {
        items.push_back(key);
    }

    std::size_t consuming = 0, ellipses = 0;
    for (nb::handle h : items) {
        if (h.ptr() == Py_Ellipsis) ++ellipses;
        else if (!h.is_none()) ++consuming;
    }
    if (ellipses > 1)
        throw nb::index_error("an index can only have a single ellipsis ('...')");
    if (consuming > N)
        throw nb::index_error(("too many indices for array: array is " + std::to_string(N) +
                               "-dimensional, but " + std::to_string(consuming) +
                               " were indexed").c_str());

    KeyView out;
    auto keep = [&](std::size_t extent, std::size_t stride) {
        if (out.rank == 4)
            throw nb::index_error(
                "the index would give an array of rank 5 or more; NDArray supports "
                "ranks 1 through 4");
        out.shape[out.rank] = extent;
        out.strides[out.rank] = stride;
        ++out.rank;
    };
    std::size_t d = 0;  // the next axis of the source array
    for (nb::handle it : items) {
        if (it.ptr() == Py_Ellipsis) {
            for (std::size_t k = 0; k < N - consuming; ++k, ++d) keep(extents[d], strides[d]);
        } else if (it.is_none()) {
            keep(1, 0);  // stride 0, as NumPy gives a new axis
        } else if (PySlice_Check(it.ptr())) {
            auto [start, stop, step, count] = nb::borrow<nb::slice>(it).compute(extents[d]);
            if (step <= 0)
                throw nb::value_error(
                    "negative or zero slice steps are not supported -- MTL5 "
                    "strides are unsigned; use .copy() and slice in NumPy");
            out.base += static_cast<std::size_t>(start) * strides[d];
            keep(static_cast<std::size_t>(count), strides[d] * static_cast<std::size_t>(step));
            ++d;
        } else {
            const std::size_t ext = extents[d];
            const std::size_t i = mtl5py::py_index(
                it, ext, "array indices must be integers, slices, None or ...",
                [d, ext] {
                    return "axis " + std::to_string(d) + " with size " + std::to_string(ext);
                });
            out.base += i * strides[d];
            ++d;
        }
    }
    for (; d < N; ++d) keep(extents[d], strides[d]);  // implicit trailing ':'
    return out;
}

/// Visit the memory offset of every element of a runtime-rank view, in logical
/// (C) order.
template <typename F>
void each_key_offset(const KeyView& kv, F&& f) {
    std::size_t total = 1;
    for (std::size_t d = 0; d < kv.rank; ++d) total *= kv.shape[d];
    std::array<std::size_t, 4> idx{};
    for (std::size_t k = 0; k < total; ++k) {
        std::size_t off = kv.base;
        for (std::size_t d = 0; d < kv.rank; ++d) off += idx[d] * kv.strides[d];
        f(off);
        for (std::size_t d = kv.rank; d-- > 0;) {
            if (++idx[d] < kv.shape[d]) break;
            idx[d] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
template <typename T, std::size_t N>
void register_ndarray(nb::module_& m) {
    using NV = NDArrayView<T, N>;
    const std::string name =
        "NDArray_" + std::to_string(N) + "d_" + type_suffix<T>();

    auto cls = nb::class_<NV>(m, name.c_str());

    cls.def_prop_ro("ndim", [](const NV&) { return N; })
        .def_prop_ro("shape", [](const NV& v) { return shape_vec(v.arr); })
        .def_prop_ro("strides", [](const NV& v) {
            std::vector<std::size_t> out(N);
            for (std::size_t i = 0; i < N; ++i) out[i] = v.arr.get_strides()[i];
            return out;
        }, "Strides in ELEMENTS, which is how MTL5 holds them. NumPy's .strides "
           "is in bytes; the two differ by itemsize.")
        .def_prop_ro("size", [](const NV& v) { return v.arr.size(); })
        .def_prop_ro("dtype", [](const NV&) { return type_suffix<T>(); })
        .def_prop_ro("is_view", [](const NV& v) { return v.is_view(); })
        .def_prop_ro("is_c_contiguous", [](const NV& v) { return is_c_contiguous(v.arr); })
        .def_prop_ro("is_f_contiguous", [](const NV& v) {
            return is_packed(v.arr, false);
        })
        .def("__len__", [](const NV& v) { return v.arr.extent(0); })

        .def("to_numpy", [](nb::handle self) {
            // Zero-copy, strides included, so a transposed or sliced view maps
            // onto NumPy without materialising. nanobind's strides are in
            // elements, matching MTL5's.
            NV& v = nb::cast<NV&>(self);
            std::size_t shape[N];
            int64_t strides[N];
            for (std::size_t i = 0; i < N; ++i) {
                shape[i] = v.arr.extent(i);
                strides[i] = static_cast<int64_t>(v.arr.get_strides()[i]);
            }
            return nb::ndarray<nb::numpy, T, nb::ndim<N>>(
                v.arr.data(), N, shape, self, strides);
        }, "Zero-copy NumPy view, strides included")

        .def("copy", [](const NV& v) {
            nogil guard;
            return NV(dense_copy(v.arr));
        }, "An owning, C-contiguous copy in logical element order")

        .def("fill", [](NV& v, T val) {
            nogil guard;
            T* p = v.arr.data();
            each_offset(v.arr, [&](std::size_t off) { p[off] = val; });
        }, "value"_a, "Set every element, honouring strides")

        // -- whole-array reductions -----------------------------------------
        .def("sum", [](const NV& v) { nogil guard; return wide_sum(v.arr); },
             "The sum of the elements, accumulated in double")
        .def("prod", [](const NV& v) { nogil guard; return ma::prod(v.arr); })
        .def("mean", [](const NV& v) {
            if (v.arr.size() == 0) throw nb::value_error("mean of an empty array");
            nogil guard;
            return wide_sum(v.arr) / static_cast<double>(v.arr.size());
        }, "The mean of the elements, accumulated in double")
        .def("min", [](const NV& v) {
            if (v.arr.size() == 0) throw nb::value_error("min of an empty array");
            nogil guard;
            return nan_extreme<false>(v.arr);
        }, "The smallest element; NaN if any element is NaN, as in NumPy")
        .def("max", [](const NV& v) {
            if (v.arr.size() == 0) throw nb::value_error("max of an empty array");
            nogil guard;
            return nan_extreme<true>(v.arr);
        }, "The largest element; NaN if any element is NaN, as in NumPy")

        // -- elementwise -----------------------------------------------------
        // Same-rank broadcasting only: an extent of 1 stretches, but NumPy's
        // rank promotion does not, because broadcast_shape takes two shape<N>
        // of equal N. Reshape the operand first if you need that.
        .def("__add__", [](const NV& a, const NV& b) {
            nogil guard; return NV((a.arr + b.arr).eval());
        })
        .def("__sub__", [](const NV& a, const NV& b) {
            nogil guard; return NV((a.arr - b.arr).eval());
        })
        .def("__mul__", [](const NV& a, const NV& b) {
            nogil guard; return NV((a.arr * b.arr).eval());
        })
        .def("__truediv__", [](const NV& a, const NV& b) {
            nogil guard; return NV((a.arr / b.arr).eval());
        })

        .def("__repr__", [](const NV& v) {
            std::ostringstream os;
            os << "mtl5.array.NDArray_" << N << "d_" << type_suffix<T>() << "(shape=(";
            for (std::size_t i = 0; i < N; ++i) {
                if (i) os << ", ";
                os << v.arr.extent(i);
            }
            if (N == 1) os << ",";
            os << ")" << (v.is_view() ? ", view" : "") << ")";
            return os.str();
        });

    // -- transpose (a view: shape and strides reversed) ----------------------
    cls.def("transpose", [](NV& v) { return NV(v.arr.transpose(), v.owner); },
            nb::keep_alive<0, 1>(), "Reverse the axes. Returns a view.");
    cls.def_prop_ro("T", [](NV& v) { return NV(v.arr.transpose(), v.owner); },
                    nb::keep_alive<0, 1>(), "Reverse the axes. Returns a view.");

    // -- element / slice access ---------------------------------------------
    // Both resolve the key through resolve_key, so they accept the same keys.
    cls.def("__setitem__", [](NV& v, nb::handle key, T val) {
        std::array<std::size_t, N> extents{}, strides{};
        for (std::size_t d = 0; d < N; ++d) {
            extents[d] = v.arr.extent(d);
            strides[d] = v.arr.get_strides()[d];
        }
        // A list of integers was the only key before #268 (a[[i, j]] = x); it
        // keeps that meaning, one element, rather than NumPy's fancy indexing.
        // So it must give one integer per axis: as a tuple, a[[1]] would keep
        // the trailing axes and fill a whole row.
        nb::object k = nb::borrow(key);
        if (PyList_Check(key.ptr())) {
            if (static_cast<std::size_t>(PyList_GET_SIZE(key.ptr())) != N)
                throw nb::index_error("assignment through a list needs one index per axis");
            for (Py_ssize_t i = 0; i < PyList_GET_SIZE(key.ptr()); ++i) {
                PyObject* it = PyList_GET_ITEM(key.ptr(), i);
                if (it == Py_None || it == Py_Ellipsis || PySlice_Check(it))
                    throw nb::type_error(
                        "a list key takes integers only; use a tuple for slices, "
                        "None or ...");
            }
            k = nb::steal(PyList_AsTuple(key.ptr()));
            if (!k.is_valid()) throw nb::python_error();
        }
        const KeyView kv = resolve_key<N>(k, extents, strides);
        T* p = v.arr.data();
        // A slice, None or ... selects several elements; the value is written
        // to each, as NumPy broadcasts a scalar.
        each_key_offset(kv, [&](std::size_t off) { p[off] = val; });
    }, "key"_a.none(), "value"_a,  // .none(): nanobind refuses None otherwise
       "Assign a scalar to the element or elements the key selects. The key is "
       "the same as for indexing: integers, slices, None and ...");

    cls.def("__getitem__", [](nb::handle self, nb::handle key) -> nb::object {
        NV& v = nb::cast<NV&>(self);
        std::array<std::size_t, N> extents{}, strides{};
        for (std::size_t d = 0; d < N; ++d) {
            extents[d] = v.arr.extent(d);
            strides[d] = v.arr.get_strides()[d];
        }
        const KeyView kv = resolve_key<N>(key, extents, strides);
        T* ptr = const_cast<T*>(v.arr.data()) + kv.base;

        // Every axis indexed by an integer: a scalar, as in NumPy. NumPy gives
        // a 0-d array for a[0, ...]; there is no rank-0 NDArray, so that is a
        // scalar here too.
        if (kv.rank == 0) return nb::cast(*ptr);

        // Otherwise a view whose rank is known only at runtime, so dispatch
        // over the instantiated ranks.
        auto build = [&](auto tag) -> nb::object {
            constexpr std::size_t M = decltype(tag)::value;
            ma::shape<M> sh;
            std::array<std::size_t, M> st{};
            for (std::size_t j = 0; j < M; ++j) {
                sh[j] = kv.shape[j];
                st[j] = kv.strides[j];
            }
            NDArrayView<T, M> out(ma::ndarray<T, M>(ptr, sh, st), v.owner);
            nb::object o = nb::cast(std::move(out));
            keep_view_alive(o, self);
            return o;
        };
        switch (kv.rank) {
            case 1: return build(std::integral_constant<std::size_t, 1>{});
            case 2: return build(std::integral_constant<std::size_t, 2>{});
            case 3: return build(std::integral_constant<std::size_t, 3>{});
            default: return build(std::integral_constant<std::size_t, 4>{});
        }
    }, "key"_a.none(),
       "Index with integers, slices, None and ... (NumPy's basic indexing). An "
       "integer drops its axis, a slice keeps it, None adds an axis of extent 1, "
       "and ... stands for the axes the rest of the key leaves out. The result "
       "is a view, never a copy, or a scalar when every axis is indexed by an "
       "integer. Negative steps are not supported (MTL5 strides are unsigned), "
       "and bool keys are refused: NumPy reads them as masks.");

    // -- reshape / ravel / flatten -------------------------------------------
    cls.def("reshape", [](nb::handle self, const std::vector<Py_ssize_t>& req) -> nb::object {
        NV& v = nb::cast<NV&>(self);
        // One extent may be -1, inferred from the size, as in NumPy (#268).
        std::vector<std::size_t> want(req.size());
        std::size_t known = 1, unknown_at = req.size();
        for (std::size_t i = 0; i < req.size(); ++i) {
            if (req[i] == -1) {
                if (unknown_at != req.size())
                    throw nb::value_error("can only specify one unknown dimension");
                unknown_at = i;
            } else if (req[i] < 0) {
                throw nb::value_error("negative dimensions not allowed");
            } else {
                want[i] = static_cast<std::size_t>(req[i]);
                known = checked_extent_product(known, want[i]);
            }
        }
        if (unknown_at != req.size()) {
            if (known == 0 || v.arr.size() % known != 0)
                throw nb::value_error(
                    ("cannot reshape an array of size " + std::to_string(v.arr.size()) +
                     " into the requested shape").c_str());
            want[unknown_at] = v.arr.size() / known;
        }
        // The size check below multiplies the extents unchecked (shape's
        // total_size), so a product that wraps could match the size and give a
        // view whose extents reach past the buffer: an empty array reshaped
        // to [2**62, 4]. The nonzero extents must multiply without overflow.
        std::size_t nonzero = 1;
        for (std::size_t e : want)
            if (e != 0) nonzero = checked_extent_product(nonzero, e);
        auto build = [&](auto tag) -> nb::object {
            constexpr std::size_t M = decltype(tag)::value;
            const auto sh = shape_from<M>(want);
            if (sh.total_size() != v.arr.size())
                throw nb::value_error(
                    ("cannot reshape an array of size " + std::to_string(v.arr.size()) +
                     " into the requested shape").c_str());
            if (is_c_contiguous(v.arr)) {
                NDArrayView<T, M> out(
                    ma::ndarray<T, M>(const_cast<T*>(v.arr.data()), sh), v.owner);
                nb::object o = nb::cast(std::move(out));
                keep_view_alive(o, self);
                return o;
            }
            // Not contiguous in its own order: copy into logical order, once,
            // straight into the result (#268). This is where ndarray::reshape
            // would have returned raw memory order instead -- see the file
            // header.
            NDArrayView<T, M> out{ma::ndarray<T, M>(sh)};
            {
                nogil guard;
                const T* src = v.arr.data();
                T* dst = out.arr.data();
                std::size_t k = 0;
                each_offset(v.arr, [&](std::size_t off) { dst[k++] = src[off]; });
            }
            return nb::cast(std::move(out));
        };
        switch (want.size()) {
            case 1: return build(std::integral_constant<std::size_t, 1>{});
            case 2: return build(std::integral_constant<std::size_t, 2>{});
            case 3: return build(std::integral_constant<std::size_t, 3>{});
            case 4: return build(std::integral_constant<std::size_t, 4>{});
            default: throw nb::value_error("reshape supports ranks 1 through 4");
        }
    }, "shape"_a,
       "Reshape to any rank in 1..4; one extent may be -1, inferred from the "
       "size. A view when the array is C-contiguous, a copy otherwise -- as "
       "NumPy does.");

    // `ravel` and `flatten` split NumPy's two behaviours: ravel returns a view
    // when it can, flatten always copies. Both walk in logical order.
    //
    // MTL5's own `flatten` once shared the reshape defect above -- it walked
    // elements through `for_each_element`, whose fast path triggered on
    // `is_contiguous()` (either order) and then indexed raw memory, so on an
    // F-contiguous array it produced memory order. That was part of
    // stillwater-sc/mtl5#359 and is fixed upstream; these stay as they are
    // because ravel's view-when-possible behaviour has no upstream equivalent.
    cls.def("ravel", [](nb::handle self) {
        NV& v = nb::cast<NV&>(self);
        if (is_c_contiguous(v.arr)) {
            ma::shape<1> sh;
            sh[0] = v.arr.size();
            NDArrayView<T, 1> out(
                ma::ndarray<T, 1>(const_cast<T*>(v.arr.data()), sh), v.owner);
            nb::object o = nb::cast(std::move(out));
            keep_view_alive(o, self);
            return o;
        }
        ma::shape<1> sh;
        sh[0] = v.arr.size();
        NDArrayView<T, 1> out{ma::ndarray<T, 1>(sh)};
        const T* src = v.arr.data();
        T* dst = out.arr.data();
        std::size_t k = 0;
        each_offset(v.arr, [&](std::size_t off) { dst[k++] = src[off]; });
        return nb::cast(std::move(out));
    }, "Flatten to rank 1, returning a view when the array is C-contiguous and "
       "a copy otherwise -- NumPy's ravel.");

    cls.def("flatten", [](const NV& v) {
        ma::shape<1> sh;
        sh[0] = v.arr.size();
        NDArrayView<T, 1> out{ma::ndarray<T, 1>(sh)};
        {
            nogil guard;
            const T* src = v.arr.data();
            T* dst = out.arr.data();
            std::size_t k = 0;
            each_offset(v.arr, [&](std::size_t off) { dst[k++] = src[off]; });
        }
        return out;
    }, "Flatten to rank 1. Always a copy, as NumPy's flatten is.");

    // -- axis reductions (rank >= 2; the result would otherwise be rank 0) ---
    if constexpr (N >= 2) {
        cls.def("sum_axis", [](const NV& v, std::size_t axis) {
            if (axis >= N) throw nb::value_error("axis out of range");
            nogil guard;
            return NDArrayView<T, N - 1>(ma::sum_axis(v.arr, axis));
        }, "axis"_a, "Sum along one axis, giving a rank N-1 array");

        cls.def("mean_axis", [](const NV& v, std::size_t axis) {
            if (axis >= N) throw nb::value_error("axis out of range");
            if (v.arr.extent(axis) == 0)
                throw nb::value_error("mean along a zero-length axis is undefined");
            nogil guard;
            return NDArrayView<T, N - 1>(ma::mean_axis(v.arr, axis));
        }, "axis"_a, "Mean along one axis, giving a rank N-1 array");
    }

    // -- zero-copy factory from NumPy ---------------------------------------
    // Any strided layout is accepted, so a NumPy transpose or slice comes
    // through without a copy.
    // .noconvert() is load-bearing, not a nicety. Without it nanobind's second
    // pass converts, and because the float overloads are registered first an
    // int64 array silently became a float32 array -- while still reporting
    // is_view=True, since the view is of the converted temporary. That breaks
    // both the dtype and the zero-copy contract at once. Requiring an exact
    // match makes anything else a TypeError.
    m.def("asarray", [](nb::ndarray<T, nb::ndim<N>, nb::device::cpu> a) {
        ma::shape<N> sh;
        std::array<std::size_t, N> st{};
        for (std::size_t i = 0; i < N; ++i) {
            sh[i] = a.shape(i);
            const int64_t s = a.stride(i);
            if (s < 0)
                throw nb::value_error(
                    "negative strides are not supported -- pass "
                    "np.ascontiguousarray(a) instead");
            st[i] = static_cast<std::size_t>(s);
        }
        return NDArrayView<T, N>(ma::ndarray<T, N>(a.data(), sh, st), nb::cast(a));
    }, nb::arg("a").noconvert(),
       "Zero-copy MTL5 ndarray view of a NumPy array (any strided layout).\n\n"
       "The dtype must match exactly -- float32 for an f32 array, float64 for "
       "an f64 one. Anything else raises TypeError rather than converting, "
       "because a converted array would be a view of a temporary and neither "
       "zero-copy nor the dtype you asked for.\n\n"
       "The array must also be writable: the view aliases it, so a read-only "
       "NumPy array raises TypeError. Pass a.copy() if that is what you have.");

    m.def("asarray", [](nb::ndarray<const T, nb::ndim<N>, nb::device::cpu>) -> NDArrayView<T, N> {
        refuse_read_only("array.asarray", nullptr);
    }, nb::arg("a").noconvert());
}

// ---------------------------------------------------------------------------
// zeros(shape, dtype) -- one entry point, dispatching on len(shape).
// ---------------------------------------------------------------------------
template <typename T>
nb::object zeros_for(const std::vector<std::size_t>& want) {
    // The element count and its byte size must fit in size_t: unchecked,
    // [2**40, 2**40] wrapped to a size of 0 that reported its full shape, and
    // the first index past it crashed the process (#301).
    std::size_t count = 1;
    for (std::size_t e : want) count = checked_extent_product(count, e, "zeros");
    checked_extent_product(count, sizeof(T), "zeros");
    auto build = [&](auto tag) -> nb::object {
        constexpr std::size_t M = decltype(tag)::value;
        return nb::cast(NDArrayView<T, M>(ma::ndarray<T, M>(shape_from<M>(want))));
    };
    switch (want.size()) {
        case 1: return build(std::integral_constant<std::size_t, 1>{});
        case 2: return build(std::integral_constant<std::size_t, 2>{});
        case 3: return build(std::integral_constant<std::size_t, 3>{});
        case 4: return build(std::integral_constant<std::size_t, 4>{});
        default: throw nb::value_error("zeros supports ranks 1 through 4");
    }
}

// ---------------------------------------------------------------------------
// Interop with the dense containers. This is what earns the layer its place
// here: it makes a DenseMatrix sliceable along either axis without a copy.
// ---------------------------------------------------------------------------
template <typename T>
void register_interop(nb::module_& m) {
    m.def("as_ndarray", [](MatrixView<T>& mv) {
        ma::shape<2> sh;
        sh[0] = mv.mat.num_rows();
        sh[1] = mv.mat.num_cols();
        return NDArrayView<T, 2>(ma::ndarray<T, 2>(mv.mat.data(), sh));
    }, "A"_a, nb::keep_alive<0, 1>(),
       "Zero-copy rank-2 ndarray view of a DenseMatrix");

    m.def("as_ndarray", [](VectorView<T>& vv) {
        ma::shape<1> sh;
        sh[0] = vv.vec.size();
        return NDArrayView<T, 1>(ma::ndarray<T, 1>(vv.vec.data(), sh));
    }, "x"_a, nb::keep_alive<0, 1>(),
       "Zero-copy rank-1 ndarray view of a DenseVector");

    m.def("as_matrix", [](const NDArrayView<T, 2>& v) {
        mtl::mat::dense2D<T> out(v.arr.extent(0), v.arr.extent(1));
        {
            nogil guard;
            const T* src = v.arr.data();
            T* dst = out.data();
            std::size_t k = 0;
            each_offset(v.arr, [&](std::size_t off) { dst[k++] = src[off]; });
        }
        return MatrixView<T>(std::move(out));
    }, "a"_a, "Copy a rank-2 ndarray into a DenseMatrix (strides honoured)");

    m.def("as_vector", [](const NDArrayView<T, 1>& v) {
        mtl::vec::dense_vector<T> out(v.arr.size());
        {
            nogil guard;
            const T* src = v.arr.data();
            T* dst = out.data();
            std::size_t k = 0;
            each_offset(v.arr, [&](std::size_t off) { dst[k++] = src[off]; });
        }
        return VectorView<T>(std::move(out));
    }, "a"_a, "Copy a rank-1 ndarray into a DenseVector (strides honoured)");
}

}  // namespace

// ===========================================================================
void register_ndarray_layer(nb::module_& m) {
    nb::module_ arr = m.def_submodule(
        "array", "N-dimensional arrays (mtl/array), ranks 1-4");

    register_ndarray<float, 1>(arr);
    register_ndarray<float, 2>(arr);
    register_ndarray<float, 3>(arr);
    register_ndarray<float, 4>(arr);
    register_ndarray<double, 1>(arr);
    register_ndarray<double, 2>(arr);
    register_ndarray<double, 3>(arr);
    register_ndarray<double, 4>(arr);

    register_interop<float>(arr);
    register_interop<double>(arr);

    arr.def("zeros", [](const std::vector<std::size_t>& shape,
                        const std::string& dtype) {
        if (dtype == "f64") return zeros_for<double>(shape);
        if (dtype == "f32") return zeros_for<float>(shape);
        throw nb::value_error(
            "dtype must be 'f32' or 'f64' -- the array layer is instantiated "
            "for the native floating-point types only");
    }, "shape"_a, "dtype"_a = "f64", "A zero-filled owning array, rank 1-4");
}
