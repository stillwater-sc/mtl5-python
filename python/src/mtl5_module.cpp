#include "mtl5_index.hpp"
#include "mtl5_types.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>

#include <mtl/operation/norms.hpp>
#include <mtl/operation/dot.hpp>
#include <mtl/operation/operators.hpp>
#include <mtl/operation/lu.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/mat/coordinate2D.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/trans.hpp>
#include <mtl/operation/inv.hpp>
#include <mtl/mat/compressed2D.hpp>

// Iterative solvers and preconditioners
#include <mtl/itl/krylov/cg.hpp>
#include <mtl/itl/krylov/gmres.hpp>
#include <mtl/itl/krylov/bicgstab.hpp>
#include <mtl/itl/iteration/basic_iteration.hpp>
#include <mtl/itl/pc/identity.hpp>
#include <mtl/itl/pc/ilu_0.hpp>
#include <mtl/itl/pc/ic_0.hpp>

// On-node thread pool (#221). Note this is mtl::detail — MTL5 has no public
// accessor for the pool yet, so the thread-count bindings reach into detail.
// Switch to the public API when one lands upstream.
#include <mtl/detail/thread_pool.hpp>

// CPU / OS / compiler identity, and build_isa_list() (MTL5 #443). Installed by
// MTL5's `install(DIRECTORY include/mtl)`, so it is available on both the
// FetchContent and the find_package build paths.
//
// Its sibling <mtl/build_info.hpp> (MTL5 git commit / dirty / cxx_flags) is
// deliberately NOT used here: it is CMake-generated into MTL5's binary dir and
// is not in MTL5's install() list, so including it would compile under
// FetchContent and fail against an installed MTL5. What it uniquely offers is
// MTL5's own git state, which for a released wheel is just the pinned tag that
// is already in CMakeLists.txt. The one field of it worth having -- Release vs
// Debug -- is in compiler_info::build_type below.
#include <mtl/util/system_info.hpp>
// quad_dot_native_support / has_native_quad_dot_v, for build_info() (#96).
// Defined whether or not Highway is on: without it every pairing reads as
// emulated, which is the truth for that build.
#include <mtl/simd/batch.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <limits>
#include <type_traits>
#include <cstdlib>
#include <thread>
#include <vector>
#include <stdexcept>
#include <sstream>
#include <string>

using namespace nb::literals;

// Portable setenv — MSVC has no POSIX setenv.
inline void mtl5py_setenv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

// ===========================================================================
// Registration for native types (float, double, int32_t, int64_t)
// ===========================================================================
template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_vector(nb::module_& m) {
    using VV = VectorView<T>;
    std::string name = std::string("DenseVector_") + type_suffix<T>();

    nb::class_<VV>(m, name.c_str())
        .def("__len__", [](const VV& vv) { return vv.vec.size(); })
        // A Python index, so -1 is the last entry (#268): see mtl5_index.hpp.
        .def("__getitem__", [](const VV& vv, nb::handle i) -> T {
            return vv.vec[mtl5py::vector_index(i, vv.vec.size())];
        })
        .def("__setitem__", [](VV& vv, nb::handle i, T val) {
            vv.vec[mtl5py::vector_index(i, vv.vec.size())] = val;
        })
        .def_prop_ro("dtype", [](const VV&) { return type_suffix<T>(); })
        .def_prop_ro("device", [](const VV& vv) { return vv.device_name; })
        .def_prop_ro("is_view", [](const VV& vv) { return vv.is_view(); })
        .def("to_numpy", [](nb::handle self) {
            // Zero-copy: return a NumPy array that shares memory with this vector.
            // Use nb::handle to get the actual Python wrapper object as the
            // keep-alive owner — nb::cast(vv) on a C++ reference creates a
            // separate copy whose data() differs from the source, causing
            // use-after-free on chained calls like solve(b).to_numpy().
            VV& vv = nb::cast<VV&>(self);
            std::size_t shape[1] = { vv.vec.size() };
            return nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                vv.vec.data(), 1, shape, self);
        }, "Return a zero-copy NumPy array view of this vector")
        .def("copy", [](const VV& vv) {
            auto owned = mtl::vec::dense_vector<T>(vv.vec.size());
            {
                nogil guard;
                for (std::size_t i = 0; i < vv.vec.size(); ++i)
                    owned[i] = vv.vec[i];
            }
            return VV(std::move(owned));
        }, "Return an owning copy of this vector")
        .def("to", [](const VV& vv, const std::string& device) {
            if (device != "cpu")
                throw std::runtime_error(
                    "Device '" + device + "' not available. "
                    "Currently supported: 'cpu'. KPU support coming soon.");
            // CPU → CPU: return a copy (future: device transfer)
            auto owned = mtl::vec::dense_vector<T>(vv.vec.size());
            {
                nogil guard;
                for (std::size_t i = 0; i < vv.vec.size(); ++i)
                    owned[i] = vv.vec[i];
            }
            return VV(std::move(owned));
        }, "device"_a, "Transfer vector to device (currently: 'cpu' only)")
        .def("__repr__", [](const VV& vv) {
            std::ostringstream os;
            os << "mtl5.DenseVector_" << type_suffix<T>() << "([";
            for (std::size_t i = 0; i < vv.vec.size(); ++i) {
                if (i) os << ", ";
                if (i >= 6 && vv.vec.size() > 8) { os << "..."; break; }
                os << vv.vec[i];
            }
            os << "], size=" << vv.vec.size()
               << ", device='" << vv.device_name << "'"
               << (vv.is_view() ? ", view" : "") << ")";
            return os.str();
        });
}

/// The DenseMatrix_<T> class: storage, indexing, conversion. NO arithmetic --
/// `__matmul__` is registered separately by register_native_matrix_matmul, so a
/// type can carry data without also advertising a product it cannot compute
/// correctly. Returns the class so the caller can add that back.
template <typename T>
    requires std::is_arithmetic_v<T>
nb::class_<MatrixView<T>> register_native_matrix(nb::module_& m) {
    using MV = MatrixView<T>;
    std::string name = std::string("DenseMatrix_") + type_suffix<T>();

    return nb::class_<MV>(m, name.c_str())
        .def_prop_ro("num_rows", [](const MV& mv) { return mv.mat.num_rows(); })
        .def_prop_ro("num_cols", [](const MV& mv) { return mv.mat.num_cols(); })
        .def_prop_ro("shape", [](const MV& mv) {
            return std::pair<std::size_t, std::size_t>(mv.mat.num_rows(), mv.mat.num_cols());
        })
        .def_prop_ro("dtype", [](const MV&) { return type_suffix<T>(); })
        .def_prop_ro("device", [](const MV& mv) { return mv.device_name; })
        .def_prop_ro("is_view", [](const MV& mv) { return mv.is_view(); })
        .def("__getitem__", [](const MV& mv, nb::handle key) -> T {
            const auto [i, j] = mtl5py::matrix_index(key, mv.mat.num_rows(), mv.mat.num_cols());
            return mv.mat(i, j);
        })
        .def("__setitem__", [](MV& mv, nb::handle key, T val) {
            const auto [i, j] = mtl5py::matrix_index(key, mv.mat.num_rows(), mv.mat.num_cols());
            mv.mat(i, j) = val;
        })
        .def("to_numpy", [](nb::handle self) {
            // Use nb::handle for keep-alive — see VectorView::to_numpy comment.
            MV& mv = nb::cast<MV&>(self);
            std::size_t shape[2] = { mv.mat.num_rows(), mv.mat.num_cols() };
            return nb::ndarray<nb::numpy, T, nb::ndim<2>>(
                mv.mat.data(), 2, shape, self);
        }, "Return a zero-copy NumPy array view of this matrix")
        .def_prop_ro("T", [](const MV& mv) {
            std::size_t r = mv.mat.num_rows(), c = mv.mat.num_cols();
            mtl::mat::dense2D<T> AT(c, r);
            {
                nogil guard;
                for (std::size_t i = 0; i < r; ++i)
                    for (std::size_t j = 0; j < c; ++j)
                        AT(j, i) = mv.mat(i, j);
            }
            return MV(std::move(AT));
        })
        .def("copy", [](const MV& mv) {
            auto owned = mtl::mat::dense2D<T>(mv.mat.num_rows(), mv.mat.num_cols());
            {
                nogil guard;
                for (std::size_t r = 0; r < mv.mat.num_rows(); ++r)
                    for (std::size_t c = 0; c < mv.mat.num_cols(); ++c)
                        owned(r, c) = mv.mat(r, c);
            }
            return MV(std::move(owned));
        }, "Return an owning copy of this matrix")
        .def("to", [](const MV& mv, const std::string& device) {
            if (device != "cpu")
                throw std::runtime_error(
                    "Device '" + device + "' not available. "
                    "Currently supported: 'cpu'. KPU support coming soon.");
            auto owned = mtl::mat::dense2D<T>(mv.mat.num_rows(), mv.mat.num_cols());
            {
                nogil guard;
                for (std::size_t r = 0; r < mv.mat.num_rows(); ++r)
                    for (std::size_t c = 0; c < mv.mat.num_cols(); ++c)
                        owned(r, c) = mv.mat(r, c);
            }
            return MV(std::move(owned));
        }, "device"_a, "Transfer matrix to device (currently: 'cpu' only)")
        .def("__repr__", [](const MV& mv) {
            std::ostringstream os;
            os << "mtl5.DenseMatrix_" << type_suffix<T>()
               << "(shape=(" << mv.mat.num_rows() << ", " << mv.mat.num_cols() << ")"
               << ", device='" << mv.device_name << "'"
               << (mv.is_view() ? ", view" : "") << ")";
            return os.str();
        });
}

// ---------------------------------------------------------------------------
// Zero-copy vector() factory — creates a view borrowing NumPy memory
// ---------------------------------------------------------------------------
template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_vector_factory(nb::module_& m) {
    // Zero-copy: borrow memory from the NumPy array
    m.def("vector", [](nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu> a) {
        return VectorView<T>(a.shape(0), a.data(), nb::cast(a));
    }, nb::arg("a").noconvert(),
       "Create a zero-copy MTL5 vector view of a 1-D NumPy array.\n\n"
       "The dtype must match a registered one exactly and the array must be\n"
       "C-contiguous. Anything else raises TypeError rather than converting,\n"
       "because a converted array is a view of a temporary: neither zero-copy\n"
       "nor the dtype you asked for. A float64 slice such as a[::2] used to\n"
       "come back as a float32 vector reporting is_view=True. Pass\n"
       "np.ascontiguousarray(a), or a.astype(...), to say so deliberately.");

    m.def("vector", [](nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>) -> VectorView<T> {
        refuse_read_only("vector", "vector_copy");
    }, nb::arg("a").noconvert());

    // Explicit copy variant
    m.def("vector_copy", [](nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> a) {
        const std::size_t n = a.shape(0);
        const T* src = a.data();
        auto v = mtl::vec::dense_vector<T>(n);
        {
            nogil guard;
            for (std::size_t i = 0; i < n; ++i)
                v[i] = src[i];
        }
        return VectorView<T>(std::move(v));
    }, nb::arg("a").noconvert(),
       "Create an owning MTL5 vector (copies data from a NumPy array).\n\n"
       "Exact dtype and C-contiguity are required here too: this copies the\n"
       "data but not the TYPE, so a silent conversion would still hand back a\n"
       "vector of the wrong precision.");
}

// ---------------------------------------------------------------------------
// Integer accumulation for the i32/i64 dot, norm and matmul (#301)
//
// MTL5 accumulates in the element type, and i32/i64 wrap there: norm of one
// int64 2**40 gave 0.0, and three int32 50000s dotted to -1089934592. So the
// integer forms accumulate wider: dot and matmul sum the exact products in a
// signed 128-bit integer, and norm sums in double. A dot or matmul that would
// not fit even there raises OverflowError instead of wrapping, and a matmul
// entry that does not fit the element type raises too.
//
// The 128-bit sum is written out by hand because MSVC has no __int128.
// ---------------------------------------------------------------------------
class ExactIntSum {
public:
    void add_product(std::int64_t a, std::int64_t b) {
        const bool negative = (a < 0) != (b < 0);
        const std::uint64_t ua = magnitude(a), ub = magnitude(b);
        // 64 x 64 -> 128 unsigned, from 32-bit halves. |a|, |b| <= 2^63, so
        // the product is at most 2^126 and fits the signed range.
        const std::uint64_t a0 = ua & 0xffffffffu, a1 = ua >> 32;
        const std::uint64_t b0 = ub & 0xffffffffu, b1 = ub >> 32;
        const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        const std::uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
        std::uint64_t lo = (mid << 32) | (p00 & 0xffffffffu);
        std::uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        if (negative) {  // two's complement negation of hi:lo
            lo = ~lo + 1;
            hi = ~hi + (lo == 0 ? 1 : 0);
        }
        add(lo, hi);
    }

    /// The exact sum is outside the signed 128-bit range. Partial sums may
    /// leave it and come back: hi:lo is exact modulo 2^128, so only the net
    /// count of wraps says whether the final sum fits.
    bool overflowed() const { return wraps_ != 0; }

    /// The sum as an int64, if it fits.
    bool to_int64(std::int64_t& out) const {
        const bool fits = (hi_ == 0 && (lo_ >> 63) == 0) ||
                          (hi_ == ~std::uint64_t{0} && (lo_ >> 63) == 1);
        if (fits) out = static_cast<std::int64_t>(lo_);
        return fits;
    }

    /// The sum, rounded to double once (round to nearest, ties to even). The
    /// 128-bit magnitude is cut to its top 64 bits with a sticky bit for the
    /// rest: those 64 bits hold at least 11 below double's 53, so the one
    /// rounding of that uint64 to double is the correct rounding of the whole
    /// sum. hi * 2^64 + lo rounded twice, 1 ulp off in about 1 of 300 sums
    /// past int64 (#312).
    double to_double() const {
        std::int64_t v;
        if (to_int64(v)) return static_cast<double>(v);
        const bool negative = (hi_ >> 63) != 0;
        std::uint64_t lo = lo_, hi = hi_;
        if (negative) {  // magnitude of the two's complement value
            lo = ~lo + 1;
            hi = ~hi + (lo == 0 ? 1 : 0);
        }
        // With hi == 0 the magnitude is in [2^63, 2^64): one uint64 rounding.
        int shift = 0;
        std::uint64_t top = lo;
        if (hi != 0) {
            shift = 64 - std::countl_zero(hi);   // bits of hi in use, 1..64
            top = shift == 64 ? hi : (hi << (64 - shift)) | (lo >> shift);
            const std::uint64_t rest = shift == 64 ? lo : (lo << (64 - shift));
            if (rest != 0) top |= 1;              // sticky
        }
        const double mag = std::ldexp(static_cast<double>(top), shift);
        return negative ? -mag : mag;
    }

private:
    static std::uint64_t magnitude(std::int64_t x) {
        return x < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(x)
                     : static_cast<std::uint64_t>(x);
    }

    void add(std::uint64_t lo, std::uint64_t hi) {
        const std::uint64_t new_lo = lo_ + lo;
        const std::uint64_t carry = new_lo < lo_ ? 1 : 0;
        const std::uint64_t new_hi = hi_ + hi + carry;
        // Signed overflow: both operands of one sign, the sum of the other.
        // Counted, not flagged: later terms can bring the sum back in range.
        const bool sa = (hi_ >> 63) != 0, sb = (hi >> 63) != 0, sr = (new_hi >> 63) != 0;
        if (sa == sb && sr != sa) wraps_ += sa ? -1 : 1;
        lo_ = new_lo;
        hi_ = new_hi;
    }

    std::uint64_t lo_ = 0, hi_ = 0;
    std::int64_t wraps_ = 0;  // net wraps past +2^127 (+1) or below -2^127 (-1)
};

/// Magnitude of an integer as uint64, safe for INT64_MIN.
template <typename T>
    requires std::is_integral_v<T>
std::uint64_t int_magnitude(T x) {
    const auto v = static_cast<std::int64_t>(x);
    return v < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(v) : static_cast<std::uint64_t>(v);
}

template <typename T>
    requires std::is_integral_v<T>
std::uint64_t max_magnitude(const T* p, std::size_t n) {
    std::uint64_t m = 0;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, int_magnitude(p[i]));
    return m;
}

/// True when k products, each at most ma * mb in magnitude, and every partial
/// sum of them fit int64: then a plain int64 loop is exact and the 128-bit
/// accumulator is not needed (#312). Bounded below 2^62 in double, a factor of
/// 2 of headroom that covers the bound's own rounding.
inline bool int64_sum_is_exact(std::uint64_t ma, std::uint64_t mb, std::size_t k) {
    return static_cast<double>(ma) * static_cast<double>(mb) * static_cast<double>(k) <
           0x1p62;
}

/// The exact dot product of n integers, as a double, rounded once. When the
/// magnitude bound allows, the sum runs in plain int64 (as fast as NumPy's);
/// otherwise in the 128-bit ExactIntSum.
template <typename T>
    requires std::is_integral_v<T>
double exact_int_dot(const T* a, const T* b, std::size_t n) {
    if (int64_sum_is_exact(max_magnitude(a, n), max_magnitude(b, n), n)) {
        std::int64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i)
            acc += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        return static_cast<double>(acc);
    }
    ExactIntSum s;
    for (std::size_t i = 0; i < n; ++i)
        s.add_product(static_cast<std::int64_t>(a[i]), static_cast<std::int64_t>(b[i]));
    if (s.overflowed())
        throw std::overflow_error("dot: the exact sum of the products overflows 128 bits");
    return s.to_double();
}

/// The 1-, 2- or infinity norm of n integers, accumulated in double.
template <typename T>
    requires std::is_integral_v<T>
double int_norm(const T* x, std::size_t n, int ord) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::fabs(static_cast<double>(x[i]));
        if (ord == 1) acc += v;
        else if (ord == 2) acc += v * v;
        else acc = std::max(acc, v);
    }
    return ord == 2 ? std::sqrt(acc) : acc;
}

[[noreturn]] inline void throw_matmul_entry_overflow(const char* suffix) {
    throw std::overflow_error(
        std::string("matmul: an entry of the product does not fit in ") + suffix +
        "; cast the operands to a wider type first");
}

/// C = A B for integer matrices, each entry summed exactly; an entry that does
/// not fit T raises OverflowError rather than wrapping.
///
/// When max|A| * max|B| * k bounds every partial sum below 2^62, the whole
/// product runs in plain int64 in i-k-j order, which the compiler vectorizes:
/// about NumPy's speed, where the 128-bit accumulator per product was about
/// 20x slower (#312). Otherwise each entry takes the 128-bit ExactIntSum.
template <typename T>
    requires std::is_integral_v<T>
mtl::mat::dense2D<T> exact_int_matmul(const mtl::mat::dense2D<T>& A,
                                      const mtl::mat::dense2D<T>& B) {
    const std::size_t m = A.num_rows(), k = A.num_cols(), n = B.num_cols();
    mtl::mat::dense2D<T> C(m, n);
    // An empty product needs no buffer: k can be huge in a (0, k) x (k, 0)
    // product of zero-size operands.
    if (m == 0 || n == 0) return C;
    constexpr auto lo = static_cast<std::int64_t>(std::numeric_limits<T>::min());
    constexpr auto hi = static_cast<std::int64_t>(std::numeric_limits<T>::max());

    std::uint64_t ma = 0, mb = 0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < k; ++p) ma = std::max(ma, int_magnitude(A(i, p)));
    for (std::size_t p = 0; p < k; ++p)
        for (std::size_t j = 0; j < n; ++j) mb = std::max(mb, int_magnitude(B(p, j)));

    if (int64_sum_is_exact(ma, mb, k)) {
        // B's entries are widened in the multiply loop, not copied: a widened
        // copy of all of B doubled an i32 operand's memory (local CodeRabbit
        // review). Only one row of C is held in int64.
        // Rows of B are read through a pointer, which the compiler vectorizes:
        // a dense2D<T> is row-major and its rows contiguous (mtl5.matrix views
        // only C-contiguous arrays). The B(p, j) fallback for other layouts
        // could not be reached, and is gone (#319).
        std::vector<std::int64_t> crow(n);
        for (std::size_t i = 0; i < m; ++i) {
            std::fill(crow.begin(), crow.end(), std::int64_t{0});
            for (std::size_t p = 0; p < k; ++p) {
                const auto a = static_cast<std::int64_t>(A(i, p));
                if (a == 0) continue;
                const T* b = &B(p, 0);
                for (std::size_t j = 0; j < n; ++j)
                    crow[j] += a * static_cast<std::int64_t>(b[j]);
            }
            for (std::size_t j = 0; j < n; ++j) {
                if (crow[j] < lo || crow[j] > hi) throw_matmul_entry_overflow(type_suffix<T>());
                C(i, j) = static_cast<T>(crow[j]);
            }
        }
        return C;
    }

    std::vector<T> col(k);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t p = 0; p < k; ++p) col[p] = B(p, j);
        for (std::size_t i = 0; i < m; ++i) {
            ExactIntSum s;
            for (std::size_t p = 0; p < k; ++p)
                s.add_product(static_cast<std::int64_t>(A(i, p)),
                              static_cast<std::int64_t>(col[p]));
            std::int64_t v;
            if (s.overflowed() || !s.to_int64(v) || v < lo || v > hi)
                throw_matmul_entry_overflow(type_suffix<T>());
            C(i, j) = static_cast<T>(v);
        }
    }
    return C;
}

// ---------------------------------------------------------------------------
// Zero-copy matrix() factory — creates a view borrowing NumPy memory
// ---------------------------------------------------------------------------
/// The matrix products. Split out of register_native_matrix because they
/// accumulate in the ELEMENT type: on an 8- or 16-bit operand that overflows
/// almost immediately (a 2x2 of 100s gives 32 where the answer is 20000), so the
/// narrow integer types get the container without it. mtl5.mixed is where an
/// int32 accumulator will make these meaningful for them. i32 and i64 take the
/// exact path, exact_int_matmul, instead.
template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_matrix_matmul(nb::class_<MatrixView<T>>& cls) {
    using MV = MatrixView<T>;
    cls
        .def("__matmul__", [](const MV& A, const MV& B) {
            if (A.mat.num_cols() != B.mat.num_rows())
                throw std::invalid_argument("matmul: A.num_cols != B.num_rows");
            if constexpr (std::is_integral_v<T>) {
                nogil guard;
                return MV(exact_int_matmul(A.mat, B.mat));
            }
            mtl::mat::dense2D<T> C(A.mat.num_rows(), B.mat.num_cols());
            {
                nogil guard;  // mult only reads A and B: no copies (#301)
                mtl::mult(A.mat, B.mat, C);
            }
            return MV(std::move(C));
        })
        .def("__matmul__", [](const MV& A, const VectorView<T>& x) {
            if (A.mat.num_cols() != x.vec.size())
                throw std::invalid_argument("matmul: A.num_cols != len(x)");
            mtl::vec::dense_vector<T> y(A.mat.num_rows());
            if constexpr (std::is_integral_v<T>) {
                nogil guard;
                const std::size_t n = x.vec.size();
                mtl::mat::dense2D<T> X(n, 1);
                for (std::size_t i = 0; i < n; ++i) X(i, 0) = x.vec[i];
                const auto Y = exact_int_matmul(A.mat, X);
                for (std::size_t i = 0; i < A.mat.num_rows(); ++i) y[i] = Y(i, 0);
                return VectorView<T>(std::move(y));
            }
            {
                nogil guard;  // mult only reads A and x: no copies (#301)
                mtl::mult(A.mat, x.vec, y);
            }
            return VectorView<T>(std::move(y));
        });
}

template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_matrix_factory(nb::module_& m) {
    // Zero-copy: borrow memory from the NumPy array
    m.def("matrix", [](nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu> a) {
        return MatrixView<T>(a.shape(0), a.shape(1), a.data(), nb::cast(a));
    }, nb::arg("a").noconvert(),
       "Create a zero-copy MTL5 matrix view of a 2-D NumPy array.\n\n"
       "The dtype must match a registered one exactly and the array must be\n"
       "C-contiguous. Anything else raises TypeError rather than converting,\n"
       "because a converted array is a view of a temporary: neither zero-copy\n"
       "nor the dtype you asked for. A float64 slice such as a[::2] used to\n"
       "come back as a float32 matrix reporting is_view=True. Pass\n"
       "np.ascontiguousarray(a), or a.astype(...), to say so deliberately.");

    m.def("matrix", [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>) -> MatrixView<T> {
        refuse_read_only("matrix", "matrix_copy");
    }, nb::arg("a").noconvert());

    // Explicit copy variant
    m.def("matrix_copy", [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> a) {
        const std::size_t rows = a.shape(0), cols = a.shape(1);
        const T* src = a.data();
        auto M = mtl::mat::dense2D<T>(rows, cols);
        {
            nogil guard;
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t c = 0; c < cols; ++c)
                    M(r, c) = src[r * cols + c];
        }
        return MatrixView<T>(std::move(M));
    }, nb::arg("a").noconvert(),
       "Create an owning MTL5 matrix (copies data from a NumPy array).\n\n"
       "Exact dtype and C-contiguity are required here too: this copies the\n"
       "data but not the TYPE, so a silent conversion would still hand back a\n"
       "matrix of the wrong precision.");
}

// ---------------------------------------------------------------------------
// Norm/dot overloads for native VectorView<T>
// ---------------------------------------------------------------------------
template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_norm_overload(nb::module_& m) {
    // Overload on ndarray (direct NumPy pass-through)
    m.def("norm", [](nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> a,
                     int ord) -> double {
        if (ord != 1 && ord != 2 && ord != -1)
            throw std::invalid_argument("ord must be 1, 2, or -1 (infinity)");
        const std::size_t n = a.shape(0);
        T* data = const_cast<T*>(a.data());
        nogil guard;
        if constexpr (std::is_integral_v<T>) return int_norm(data, n, ord);
        auto v = mtl::vec::dense_vector<T>(n, data);
        if (ord == 1) return static_cast<double>(mtl::one_norm(v));
        if (ord == 2) return static_cast<double>(mtl::two_norm(v));
        return static_cast<double>(mtl::infinity_norm(v));
    }, nb::arg("x").noconvert(), "ord"_a = 2);

    // Overload on VectorView<T>
    m.def("norm", [](const VectorView<T>& vv, int ord) -> double {
        if (ord != 1 && ord != 2 && ord != -1)
            throw std::invalid_argument("ord must be 1, 2, or -1 (infinity)");
        nogil guard;
        if constexpr (std::is_integral_v<T>)
            return int_norm(vv.vec.data(), vv.vec.size(), ord);
        if (ord == 1) return static_cast<double>(mtl::one_norm(vv.vec));
        if (ord == 2) return static_cast<double>(mtl::two_norm(vv.vec));
        return static_cast<double>(mtl::infinity_norm(vv.vec));
    }, "x"_a, "ord"_a = 2);
}

// Matrix norms for real f32/f64 matrices, with the complex overloads' semantics
// (mtl5_complex.cpp). ord = 2 is the Frobenius norm, as MTL5's matrix two_norm
// is, not NumPy's spectral norm: that is mtl5.svdvals(A)[0].
template <typename T>
    requires std::is_floating_point_v<T>
void register_native_matrix_norms(nb::module_& m) {
    m.def("norm", [](const MatrixView<T>& A, int ord) -> double {
        if (ord != 1 && ord != 2 && ord != -1)
            throw std::invalid_argument("ord must be 1, 2, or -1 (infinity)");
        nogil guard;
        if (ord == 1) return static_cast<double>(mtl::one_norm(A.mat));
        if (ord == 2) return static_cast<double>(mtl::frobenius_norm(A.mat));
        return static_cast<double>(mtl::infinity_norm(A.mat));
    }, "A"_a, "ord"_a = 2,
       "Matrix norm. 1 = max column sum, 2 = Frobenius, -1 = max row sum.\n\n"
       "ord=2 is the Frobenius norm, np.linalg.norm(A, 'fro'), not NumPy's\n"
       "np.linalg.norm(A, 2), the spectral norm. For that, use mtl5.svdvals(A)[0].");

    m.def("frobenius_norm", [](const MatrixView<T>& A) -> double {
        nogil guard;
        return static_cast<double>(mtl::frobenius_norm(A.mat));
    }, "A"_a, "Frobenius norm, sqrt(sum a_ij^2).");
}

template <typename T>
    requires std::is_arithmetic_v<T>
void register_native_dot_overload(nb::module_& m) {
    // ndarray overload
    m.def("dot", [](nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> a,
                    nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b) -> double {
        if (a.shape(0) != b.shape(0))
            throw std::invalid_argument("vectors must have the same length");
        const std::size_t n = a.shape(0);
        T* ap = const_cast<T*>(a.data());
        T* bp = const_cast<T*>(b.data());
        nogil guard;
        if constexpr (std::is_integral_v<T>) return exact_int_dot(ap, bp, n);
        auto va = mtl::vec::dense_vector<T>(n, ap);
        auto vb = mtl::vec::dense_vector<T>(n, bp);
        return static_cast<double>(mtl::dot(va, vb));
    }, nb::arg("a").noconvert(), nb::arg("b").noconvert());

    // VectorView overload
    m.def("dot", [](const VectorView<T>& a, const VectorView<T>& b) -> double {
        if (a.vec.size() != b.vec.size())
            throw std::invalid_argument("vectors must have the same length");
        nogil guard;
        if constexpr (std::is_integral_v<T>)
            return exact_int_dot(a.vec.data(), b.vec.data(), a.vec.size());
        return static_cast<double>(mtl::dot(a.vec, b.vec));
    }, "a"_a, "b"_a);
}

// ---------------------------------------------------------------------------
// Solve for native types — accepts both ndarray and VectorView/MatrixView
//
// The ndarray arguments of solve, matmul, det, inv, lu and cholesky are
// `noconvert` (#152). Otherwise nanobind's second, converting pass hands an
// integer, float16 or non-contiguous array to the first overload that accepts
// a cast, the float32 one, and a float64 array came back in single precision.
// mtl5/__init__.py checks the input first: any layout goes to C order with
// the dtype kept, and an integer or float16 array is refused with the cast to
// make, as the factorizations refuse it.
// ---------------------------------------------------------------------------
template <typename T>
    requires std::is_floating_point_v<T>
void register_native_solve(nb::module_& m) {
    // ndarray overload (existing behavior)
    m.def("solve", [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np,
                      nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b_np) {
        std::size_t n = A_np.shape(0);
        if (A_np.shape(1) != n)
            throw std::invalid_argument("A must be square");
        if (b_np.shape(0) != n)
            throw std::invalid_argument("b length must match A dimensions");

        const T* src_A = A_np.data();
        const T* src_b = b_np.data();
        T* buf = new T[n];
        try {
            nogil guard;
            auto A = mtl::mat::dense2D<T>(n, n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c)
                    A(r, c) = src_A[r * n + c];

            auto b = mtl::vec::dense_vector<T>(n);
            for (std::size_t i = 0; i < n; ++i)
                b[i] = src_b[i];

            std::vector<std::size_t> pivot;
            int info = mtl::lu_factor(A, pivot);
            if (info != 0)
                throw_singular("solve", info);

            auto x = mtl::vec::dense_vector<T>(n);
            mtl::lu_solve(A, pivot, x, b);
            for (std::size_t i = 0; i < n; ++i)
                buf[i] = x[i];
        } catch (...) {
            delete[] buf;   // no capsule owns it yet
            throw;
        }

        std::size_t shape[1] = { n };
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<T*>(p); });
        return nb::ndarray<nb::numpy, T, nb::ndim<1>>(buf, 1, shape, owner);
    }, nb::arg("A").noconvert(), nb::arg("b").noconvert());

    // VectorView/MatrixView overload
    m.def("solve", [](const MatrixView<T>& A_mv, const VectorView<T>& b_vv) {
        std::size_t n = A_mv.mat.num_rows();
        if (A_mv.mat.num_cols() != n)
            throw std::invalid_argument("A must be square");
        if (b_vv.vec.size() != n)
            throw std::invalid_argument("b length must match A dimensions");

        auto x = mtl::vec::dense_vector<T>(n);
        {
            nogil guard;
            auto A = mtl::mat::dense2D<T>(n, n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c)
                    A(r, c) = A_mv.mat(r, c);

            auto b = mtl::vec::dense_vector<T>(n);
            for (std::size_t i = 0; i < n; ++i)
                b[i] = b_vv.vec[i];

            std::vector<std::size_t> pivot;
            int info = mtl::lu_factor(A, pivot);
            if (info != 0)
                throw_singular("solve", info);

            mtl::lu_solve(A, pivot, x, b);
        }
        return VectorView<T>(std::move(x));
    }, "A"_a, "b"_a);
}

// ===========================================================================
// decode_to_double — the to_numpy copy of a container's n contiguous elements
// ===========================================================================
// The elements are copied as they are with the GIL held, and only that private
// copy is converted with it released. Converting the container's own storage
// without the GIL raced with __setitem__ from another thread, which takes the
// GIL to write: undefined behaviour, not just a mixed snapshot (CodeRabbit on
// #294). The copy is a plain element copy, cheap beside the conversion (1e7
// posit32: tens of ms against about 1.8 s), and the result is a consistent
// snapshot. The caller owns the returned buffer (delete[]).
template <typename T>
double* decode_to_double(const T* src, std::size_t n) {
    std::vector<T> snapshot(src, src + n);
    double* buf = new double[n];
    nogil guard;
    for (std::size_t i = 0; i < n; ++i)
        buf[i] = static_cast<double>(snapshot[i]);
    return buf;
}

// ===========================================================================
// LUFactor<T> — wraps an LU factorization (LU matrix + pivot vector)
// Returned by mtl5.lu(A); supports .solve(b) for repeated solves.
// ===========================================================================
template <typename T>
struct LUFactor {
    mtl::mat::dense2D<T> LU;
    std::vector<std::size_t> pivot;
    std::size_t n;

    LUFactor(const mtl::mat::dense2D<T>& A)
        : LU(A.num_rows(), A.num_cols()), n(A.num_rows())
    {
        // Copy A into LU (lu_factor is in-place)
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c)
                LU(r, c) = A(r, c);
        int info = mtl::lu_factor(LU, pivot);
        if (info != 0) throw_singular("lu", info);
    }
    // From a copy the caller already made (an ndarray's), which is factored in
    // place rather than copied again (#302).
    explicit LUFactor(mtl::mat::dense2D<T>&& A) : LU(std::move(A)), n(LU.num_rows()) {
        int info = mtl::lu_factor(LU, pivot);
        if (info != 0) throw_singular("lu", info);
    }
};

// ===========================================================================
// CholeskyFactor<T> — wraps a Cholesky factorization (lower triangular L)
// Returned by mtl5.cholesky(A); supports .solve(b) for repeated SPD solves.
// ===========================================================================
template <typename T>
struct CholeskyFactor {
    mtl::mat::dense2D<T> L;
    std::size_t n;

    CholeskyFactor(const mtl::mat::dense2D<T>& A)
        : L(A.num_rows(), A.num_cols()), n(A.num_rows())
    {
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c)
                L(r, c) = A(r, c);
        factor();
    }
    explicit CholeskyFactor(mtl::mat::dense2D<T>&& A) : L(std::move(A)), n(L.num_rows()) {
        factor();
    }

private:
    void factor() {
        int info = mtl::cholesky_factor(L);
        if (info != 0)
            throw std::runtime_error(
                "cholesky: matrix is not symmetric positive definite "
                "(failure at row " + std::to_string(info - 1) + ")");
    }
};

// ---------------------------------------------------------------------------
// Helpers to copy a MatrixView/ndarray into an owning dense2D
// ---------------------------------------------------------------------------
template <typename T>
mtl::mat::dense2D<T> copy_to_dense(const MatrixView<T>& mv) {
    std::size_t r = mv.mat.num_rows(), c = mv.mat.num_cols();
    mtl::mat::dense2D<T> out(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            out(i, j) = mv.mat(i, j);
    return out;
}

template <typename T>
mtl::mat::dense2D<T> copy_ndarray_to_dense(
    nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> a)
{
    std::size_t r = a.shape(0), c = a.shape(1);
    mtl::mat::dense2D<T> out(r, c);
    const T* src = a.data();
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            out(i, j) = src[i * c + j];
    return out;
}

// ---------------------------------------------------------------------------
// register_native_dense_ops<T> — matmul, transpose, det, inv, lu, cholesky
// ---------------------------------------------------------------------------
template <typename T>
    requires std::is_floating_point_v<T>
void register_native_dense_ops(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;
    using MV  = MatrixView<T>;
    using VV  = VectorView<T>;

    // -- matmul (matrix × matrix) -----------------------------------------
    m.def("matmul", [](const MV& A_mv, const MV& B_mv) {
        if (A_mv.mat.num_cols() != B_mv.mat.num_rows())
            throw std::invalid_argument(
                "matmul: A.num_cols must equal B.num_rows");
        Mat C(A_mv.mat.num_rows(), B_mv.mat.num_cols());
        {
            // mult reads A and B and writes the fresh C, so it takes the
            // operands as they are. Copying them first cost a full matrix
            // per call (#301).
            nogil guard;
            mtl::mult(A_mv.mat, B_mv.mat, C);
        }
        return MV(std::move(C));
    }, "A"_a, "B"_a, "Matrix-matrix multiplication: C = A @ B");

    // matmul accepting ndarray inputs
    m.def("matmul",
          [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np,
             nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> B_np) {
        if (A_np.shape(1) != B_np.shape(0))
            throw std::invalid_argument(
                "matmul: A.num_cols must equal B.num_rows");
        Mat C(A_np.shape(0), B_np.shape(1));
        {
            nogil guard;
            // Views of the C-contiguous arrays: mult only reads them.
            const Mat A(A_np.shape(0), A_np.shape(1), const_cast<T*>(A_np.data()));
            const Mat B(B_np.shape(0), B_np.shape(1), const_cast<T*>(B_np.data()));
            mtl::mult(A, B, C);
        }
        return MV(std::move(C));
    }, nb::arg("A").noconvert(), nb::arg("B").noconvert());

    // matrix-vector multiplication
    m.def("matvec", [](const MV& A_mv, const VV& x_vv) {
        if (A_mv.mat.num_cols() != x_vv.vec.size())
            throw std::invalid_argument(
                "matvec: A.num_cols must equal len(x)");
        Vec y(A_mv.mat.num_rows());
        {
            // No copy of A or x: mult only reads them (#301). At n = 4000 the
            // copy was most of the call's time and a matrix of extra memory.
            nogil guard;
            mtl::mult(A_mv.mat, x_vv.vec, y);
        }
        return VV(std::move(y));
    }, "A"_a, "x"_a, "Matrix-vector multiplication: y = A @ x");

    // -- transpose (out-of-place copy for now) ----------------------------
    m.def("transpose", [](const MV& A_mv) {
        std::size_t r = A_mv.mat.num_rows(), c = A_mv.mat.num_cols();
        Mat AT(c, r);
        {
            nogil guard;
            for (std::size_t i = 0; i < r; ++i)
                for (std::size_t j = 0; j < c; ++j)
                    AT(j, i) = A_mv.mat(i, j);
        }
        return MV(std::move(AT));
    }, "A"_a, "Return the transpose of A");

    // -- det (via LU factorization) ---------------------------------------
    auto compute_det = [](Mat&& LU) -> double {
        std::size_t n = LU.num_rows();
        std::vector<std::size_t> pivot;
        int info = mtl::lu_factor(LU, pivot);
        if (info != 0) {
            // lu_factor stops at a zero pivot and at a NaN one alike. NumPy
            // (LAPACK getrf) stops only at an exact zero, and gives 0.0 there;
            // past a NaN pivot it carries on, and the product is NaN. So the
            // failing pivot decides: NaN gives NaN, zero gives 0.0 (#268).
            const double p = static_cast<double>(LU(info - 1, info - 1));
            return p != p ? std::numeric_limits<double>::quiet_NaN() : 0.0;
        }
        double d = 1.0;
        std::size_t swaps = 0;
        for (std::size_t i = 0; i < n; ++i) {
            d *= static_cast<double>(LU(i, i));
            if (pivot[i] != i) ++swaps;
        }
        if (swaps % 2 == 1) d = -d;
        return d;
    };

    m.def("det", [compute_det](const MV& A_mv) -> double {
        if (A_mv.mat.num_cols() != A_mv.mat.num_rows())
            throw std::invalid_argument("det: A must be square");
        nogil guard;
        return compute_det(copy_to_dense(A_mv));
    }, "A"_a, "Compute determinant via LU factorization");

    m.def("det",
          [compute_det](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np)
          -> double {
        if (A_np.shape(0) != A_np.shape(1))
            throw std::invalid_argument("det: A must be square");
        nogil guard;
        return compute_det(copy_ndarray_to_dense<T>(A_np));
    }, nb::arg("A").noconvert());

    // -- inv (matrix inverse) ---------------------------------------------
    m.def("inv", [](const MV& A_mv) {
        if (A_mv.mat.num_cols() != A_mv.mat.num_rows())
            throw std::invalid_argument("inv: A must be square");
        // Built in the lambda's return value: no n x n allocation to throw away.
        Mat Ainv = [&] {
            nogil guard;
            return mtl::inv(copy_to_dense(A_mv));
        }();
        return MV(std::move(Ainv));
    }, "A"_a, "Compute matrix inverse via LU factorization");

    m.def("inv",
          [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np) {
        if (A_np.shape(0) != A_np.shape(1))
            throw std::invalid_argument("inv: A must be square");
        Mat Ainv = [&] {
            nogil guard;
            return mtl::inv(copy_ndarray_to_dense<T>(A_np));
        }();
        return MV(std::move(Ainv));
    }, nb::arg("A").noconvert());

    // -- LU factorization object ------------------------------------------
    using LUF = LUFactor<T>;
    std::string lu_name = std::string("LUFactor_") + type_suffix<T>();
    nb::class_<LUF>(m, lu_name.c_str())
        .def("solve", [](const LUF& self, const VV& b_vv) {
            if (b_vv.vec.size() != self.n)
                throw std::invalid_argument("LU.solve: dimension mismatch");
            Vec x(self.n);
            {
                nogil guard;
                Vec b(self.n);
                for (std::size_t i = 0; i < self.n; ++i) b[i] = b_vv.vec[i];
                mtl::lu_solve(self.LU, self.pivot, x, b);
            }
            return VV(std::move(x));
        }, "b"_a, "Solve LUx = b for the previously factored A")
        .def("solve",
             [](const LUF& self,
                nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b_np) {
            if (b_np.shape(0) != self.n)
                throw std::invalid_argument("LU.solve: dimension mismatch");
            const T* bp = b_np.data();
            Vec x(self.n);
            {
                nogil guard;
                Vec b(self.n);
                for (std::size_t i = 0; i < self.n; ++i) b[i] = bp[i];
                mtl::lu_solve(self.LU, self.pivot, x, b);
            }
            return VV(std::move(x));
        }, nb::arg("b").noconvert())   // a b of another dtype is refused (#312)
        .def_prop_ro("n", [](const LUF& self) { return self.n; })
        .def_prop_ro("L", [](const LUF& self) {
            return MV(lower_factor(self.LU, true));
        }, "The unit lower triangular factor L of A[perm] = L U, as a new matrix")
        .def_prop_ro("U", [](const LUF& self) {
            return MV(upper_factor(self.LU));
        }, "The upper triangular factor U of A[perm] = L U, as a new matrix")
        .def_prop_ro("pivots", [](const LUF& self) { return perm_array(self.pivot); },
                     nb::rv_policy::move,
           "The row interchanges, LAPACK's ipiv numbered from 0: step k swapped "
           "row k with row pivots[k]")
        .def_prop_ro("perm", [](const LUF& self) {
            return perm_array(lu_row_permutation(self.pivot));
        }, nb::rv_policy::move, "The row permutation p[new] = old of partial pivoting: A[perm] == L @ U")
        .def("__repr__", [](const LUF& self) {
            return std::string("mtl5.LUFactor_") + type_suffix<T>() +
                   "(n=" + std::to_string(self.n) + ")";
        });

    m.def("lu", [](const MV& A_mv) {
        if (A_mv.mat.num_cols() != A_mv.mat.num_rows())
            throw std::invalid_argument("lu: A must be square");
        nogil guard;
        return LUF(A_mv.mat);
    }, "A"_a, "Return LU factorization of A");

    m.def("lu",
          [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np) {
        if (A_np.shape(0) != A_np.shape(1))
            throw std::invalid_argument("lu: A must be square");
        nogil guard;
        return LUF(copy_ndarray_to_dense<T>(A_np));
    }, nb::arg("A").noconvert());

    // -- Cholesky factorization object ------------------------------------
    using CF = CholeskyFactor<T>;
    std::string ch_name = std::string("CholeskyFactor_") + type_suffix<T>();
    nb::class_<CF>(m, ch_name.c_str())
        .def("solve", [](const CF& self, const VV& b_vv) {
            if (b_vv.vec.size() != self.n)
                throw std::invalid_argument("cholesky.solve: dimension mismatch");
            Vec x(self.n);
            {
                nogil guard;
                Vec b(self.n);
                for (std::size_t i = 0; i < self.n; ++i) b[i] = b_vv.vec[i];
                mtl::cholesky_solve(self.L, x, b);
            }
            return VV(std::move(x));
        }, "b"_a, "Solve A·x = b using the Cholesky factor")
        .def("solve",
             [](const CF& self,
                nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b_np) {
            if (b_np.shape(0) != self.n)
                throw std::invalid_argument("cholesky.solve: dimension mismatch");
            const T* bp = b_np.data();
            Vec x(self.n);
            {
                nogil guard;
                Vec b(self.n);
                for (std::size_t i = 0; i < self.n; ++i) b[i] = bp[i];
                mtl::cholesky_solve(self.L, x, b);
            }
            return VV(std::move(x));
        }, nb::arg("b").noconvert())   // a b of another dtype is refused (#312)
        .def_prop_ro("n", [](const CF& self) { return self.n; })
        .def_prop_ro("L", [](const CF& self) {
            return MV(lower_factor(self.L, false));
        }, "The lower triangular factor L of A = L L^T, as a new matrix")
        .def("__repr__", [](const CF& self) {
            return std::string("mtl5.CholeskyFactor_") + type_suffix<T>() +
                   "(n=" + std::to_string(self.n) + ")";
        });

    m.def("cholesky", [](const MV& A_mv) {
        if (A_mv.mat.num_cols() != A_mv.mat.num_rows())
            throw std::invalid_argument("cholesky: A must be square");
        nogil guard;
        return CF(A_mv.mat);
    }, "A"_a, "Return Cholesky factorization of an SPD matrix A");

    m.def("cholesky",
          [](nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> A_np) {
        if (A_np.shape(0) != A_np.shape(1))
            throw std::invalid_argument("cholesky: A must be square");
        nogil guard;
        return CF(copy_ndarray_to_dense<T>(A_np));
    }, nb::arg("A").noconvert());
}

// ===========================================================================
// Bit-level transport for universal_dtypes interop (#14)
//
// universal_dtypes registers these number systems as real NumPy dtypes, but
// nanobind cannot take a custom dtype, so an ndarray[posit16] crosses as its
// raw bits: Python views it as uint16, and this side copies those bits into a
// dense_vector<posit16>. The way back is the same copy in reverse.
//
// WHY A COPY OF THE BITS, and not a reinterpreting view of NumPy's buffer.
// The two packages need not be built on the same Universal: each pin moves on
// its own schedule, and a build that finds an installed Universal uses that one
// instead. Both pin v5.18.0 today (universal_dtypes from 3.0.0). What two
// Universal versions agree on is the ENCODING -- the posit standard, the lns
// and takum formats -- not the C++ object layout, and the encoding is what
// crosses here. The copy is one pass over the data, which is nothing next to
// emulated arithmetic.
//
// One encoding did change: Universal v5.15.0 gave cfloat IEEE-754's +-inf
// (universal#1895), so fp16's 0x7c00 is NaN before it and +inf after. The
// Python side (mtl5/_universal_interop.py) refuses fp16 transport between
// builds on opposite sides of v5.15.0.
//
// The bits go in by memcpy into the object representation, which is only the
// encoding if the type is trivially copyable, exactly as wide as its word(s),
// and stored low limb first on a little-endian host. The first two are checked
// at compile time; the test suite checks the rest exhaustively, every 8- and
// 16-bit pattern decoded by universal_dtypes against the same pattern here.
//
// The cascades are not bit formats: dd/td/qd are 2/3/4 doubles, and their word
// is double. universal_dtypes stores them the same way.
// ===========================================================================
template <typename T> struct bits_word {
    using type = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                 std::conditional_t<sizeof(T) == 2, std::uint16_t,
                 std::conditional_t<sizeof(T) == 4, std::uint32_t,
                 std::conditional_t<sizeof(T) == 8, std::uint64_t, void>>>>;
};
template <> struct bits_word<dd_cascade> { using type = double; };
template <> struct bits_word<td_cascade> { using type = double; };
template <> struct bits_word<qd_cascade> { using type = double; };
template <typename T> using bits_word_t = typename bits_word<T>::type;

/// Words per element: 1 for a bit format, 2/3/4 doubles for a cascade.
template <typename T>
inline constexpr std::size_t bits_words_v = sizeof(T) / sizeof(bits_word_t<T>);

template <typename T>
void check_bit_transport() {
    using W = bits_word_t<T>;
    static_assert(!std::is_void_v<W>, "no storage word for this element width");
    static_assert(std::is_trivially_copyable_v<T>,
                  "bit transport copies the object representation; the type must "
                  "be trivially copyable for that to be its value");
    static_assert(sizeof(T) == bits_words_v<T> * sizeof(W),
                  "padding in the element would be copied as if it were bits");
    if constexpr (std::endian::native != std::endian::little)
        throw std::runtime_error(
            "universal_dtypes bit transport assumes a little-endian host");
}

// ===========================================================================
// Registration for Universal types (fp8, fp16, posit, etc.)
// These always copy (no NumPy dtype), but get device stubs
// ===========================================================================
// What a Universal container says of its float64 boundary (#302). Element
// access, to_numpy() and np.asarray() go through float64; for a type wider
// than float64, the cascades and posit64, that drops digits with no word of it
// unless the docstring says so.
template <typename T>
constexpr bool wider_than_double_v =
    std::numeric_limits<T>::digits > std::numeric_limits<double>::digits;

/// The types that have a universal_dtypes NumPy dtype, and so a to_universal()
/// method (_universal_interop.SUPPORTED): every Universal type bound here but
/// fp8 and cfloat32 (#312).
template <typename T>
constexpr bool has_universal_dtype_v =
    !std::is_same_v<T, fp8> && !std::is_same_v<T, cfloat32>;

template <typename T>
std::string universal_doc(const char* kind) {
    std::string d = std::string("A dense ") + kind + " of " + type_suffix<T>() +
        ". NumPy has no dtype for it, so element access, to_numpy() and "
        "np.asarray() give float64 values";
    if constexpr (wider_than_double_v<T>)
        d += ", which keep only float64's 53 bits of this type's " +
             std::to_string(std::numeric_limits<T>::digits) + " bits";
    d += ". copy() duplicates it bit for bit";
    if constexpr (has_universal_dtype_v<T>)
        d += ", and its to_universal() method gives a bit-exact universal_dtypes "
             "array (with universal_dtypes installed)";
    d += ".";
    return d;
}

template <typename T>
std::string universal_to_numpy_doc() {
    std::string d = "Return a NumPy float64 array: each value is rounded to float64";
    if constexpr (wider_than_double_v<T>)
        d += ", which drops the digits of this type beyond float64's 53 bits";
    if constexpr (has_universal_dtype_v<T>)
        d += ". For the encodings themselves, bit for bit, use to_universal()";
    d += ".";
    return d;
}

template <typename T>
void register_universal_vector(nb::module_& m) {
    using Vec = mtl::vec::dense_vector<T>;
    std::string name = std::string("DenseVector_") + type_suffix<T>();

    nb::class_<Vec>(m, name.c_str(), universal_doc<T>("vector").c_str())
        .def("__len__", &Vec::size)
        .def("__getitem__", [](const Vec& v, nb::handle i) -> double {
            return static_cast<double>(v[mtl5py::vector_index(i, v.size())]);
        })
        .def("__setitem__", [](Vec& v, nb::handle i, double val) {
            v[mtl5py::vector_index(i, v.size())] = static_cast<T>(val);
        })
        .def_prop_ro("dtype", [](const Vec&) { return type_suffix<T>(); })
        .def_prop_ro("device", [](const Vec&) { return "cpu"; })
        .def("to_numpy", [](const Vec& v) {
            std::size_t shape[1] = { v.size() };
            // Decoding 1e7 posit32 takes about 1.8 s, which held every other
            // Python thread up (#291), so it runs without the GIL, on a copy
            // taken with it held (see decode_to_double).
            double* buf = decode_to_double(v.data(), v.size());
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, 1, shape, owner);
        }, universal_to_numpy_doc<T>().c_str())
        .def("copy", [](const Vec& v) {
            // With the GIL held: another thread's __setitem__ could otherwise
            // write the source while it is read. A copy is as fast as the
            // snapshot decode_to_double takes with the GIL for the same reason.
            Vec c(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) c[i] = v[i];
            return c;
        }, "A copy, of the same dtype and bit for bit: unlike to_numpy(), no "
           "value goes through float64 (#302).")
        .def("to_list", [](const Vec& v) {
            std::vector<double> result(v.size());
            for (std::size_t i = 0; i < v.size(); ++i)
                result[i] = static_cast<double>(v[i]);
            return result;
        }, "Return values as a Python list of floats")
        .def("_to_bits", [](const Vec& v) {
            // Raw encodings, for to_universal(): see "Bit-level transport".
            using W = bits_word_t<T>;
            check_bit_transport<T>();
            std::size_t shape[1] = { v.size() * bits_words_v<T> };
            W* buf = new W[shape[0]];
            if (shape[0]) std::memcpy(buf, v.data(), shape[0] * sizeof(W));
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<W*>(p); });
            return nb::ndarray<nb::numpy, W, nb::ndim<1>>(buf, 1, shape, owner);
        }, "The raw encodings as an unsigned-integer array (float64 limbs for a "
           "cascade). Internal: use to_universal().")
        .def("__repr__", [](const Vec& v) {
            std::ostringstream os;
            os << "mtl5.DenseVector_" << type_suffix<T>() << "([";
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (i) os << ", ";
                if (i >= 6 && v.size() > 8) { os << "..."; break; }
                os << static_cast<double>(v[i]);
            }
            os << "], size=" << v.size() << ")";
            return os.str();
        });
}

template <typename T>
void register_universal_matrix(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    std::string name = std::string("DenseMatrix_") + type_suffix<T>();

    nb::class_<Mat>(m, name.c_str(), universal_doc<T>("matrix").c_str())
        .def_prop_ro("num_rows", &Mat::num_rows)
        .def_prop_ro("num_cols", &Mat::num_cols)
        .def_prop_ro("shape", [](const Mat& M) {
            return std::pair<std::size_t, std::size_t>(M.num_rows(), M.num_cols());
        })
        .def_prop_ro("dtype", [](const Mat&) { return type_suffix<T>(); })
        .def_prop_ro("device", [](const Mat&) { return "cpu"; })
        .def("copy", [](const Mat& M) {
            // With the GIL held, as the vector's copy().
            Mat c(M.num_rows(), M.num_cols());
            const std::size_t nn = M.num_rows() * M.num_cols();
            const T* src = M.data();
            T* dst = c.data();
            for (std::size_t i = 0; i < nn; ++i) dst[i] = src[i];
            return c;
        }, "A copy, of the same dtype and bit for bit: unlike to_numpy(), no "
           "value goes through float64 (#302).")
        .def("__getitem__", [](const Mat& M, nb::handle key) -> double {
            const auto [i, j] = mtl5py::matrix_index(key, M.num_rows(), M.num_cols());
            return static_cast<double>(M(i, j));
        })
        .def("__setitem__", [](Mat& M, nb::handle key, double val) {
            const auto [i, j] = mtl5py::matrix_index(key, M.num_rows(), M.num_cols());
            M(i, j) = static_cast<T>(val);
        })
        .def("to_numpy", [](const Mat& M) {
            std::size_t shape[2] = { M.num_rows(), M.num_cols() };
            // Row-major storage, as _to_bits relies on.
            double* buf = decode_to_double(M.data(), M.num_rows() * M.num_cols());
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            return nb::ndarray<nb::numpy, double, nb::ndim<2>>(buf, 2, shape, owner);
        }, universal_to_numpy_doc<T>().c_str())
        .def("_to_bits", [](const Mat& M) {
            // Row-major storage, so the bits of row r are contiguous and the
            // array is (rows, cols * words) -- a cascade's limbs sit side by side.
            using W = bits_word_t<T>;
            check_bit_transport<T>();
            std::size_t shape[2] = { M.num_rows(), M.num_cols() * bits_words_v<T> };
            const std::size_t nw = shape[0] * shape[1];
            W* buf = new W[nw];
            if (nw) std::memcpy(buf, M.data(), nw * sizeof(W));
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<W*>(p); });
            return nb::ndarray<nb::numpy, W, nb::ndim<2>>(buf, 2, shape, owner);
        }, "The raw encodings as an unsigned-integer array (float64 limbs for a "
           "cascade). Internal: use to_universal().")
        .def("__repr__", [](const Mat& M) {
            std::ostringstream os;
            os << "mtl5.DenseMatrix_" << type_suffix<T>()
               << "(shape=(" << M.num_rows() << ", " << M.num_cols() << "))";
            return os.str();
        });
}

template <typename T>
void register_universal_vector_factory(nb::module_& m, const char* func_name) {
    m.def(func_name, [](nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> a) {
        const std::size_t n = a.shape(0);
        const double* src = a.data();
        auto v = mtl::vec::dense_vector<T>(n);
        {
            nogil guard;
            for (std::size_t i = 0; i < n; ++i)
                v[i] = static_cast<T>(src[i]);
        }
        return v;
    }, "a"_a);
}

template <typename T>
void register_universal_matrix_factory(nb::module_& m, const char* func_name) {
    m.def(func_name, [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> a) {
        const std::size_t rows = a.shape(0), cols = a.shape(1);
        const double* src = a.data();
        auto M = mtl::mat::dense2D<T>(rows, cols);
        {
            nogil guard;
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t c = 0; c < cols; ++c)
                    M(r, c) = static_cast<T>(src[r * cols + c]);
        }
        return M;
    }, "a"_a);
}

/// `_vector_from_bits_<dtype>` / `_matrix_from_bits_<dtype>`: the way in for a
/// universal_dtypes array, called from mtl5.vector() / mtl5.matrix() with the
/// array viewed as its storage word. Named per dtype rather than overloaded,
/// because posit16, fixpnt16, lns16 and fp16 all arrive as uint16.
template <typename T>
void register_universal_from_bits(nb::module_& m) {
    using W = bits_word_t<T>;
    constexpr std::size_t K = bits_words_v<T>;
    const std::string sfx = type_suffix<T>();

    m.def(("_vector_from_bits_" + sfx).c_str(),
          [](nb::ndarray<const W, nb::ndim<1>, nb::c_contig, nb::device::cpu> bits) {
        check_bit_transport<T>();
        const std::size_t nw = bits.shape(0);
        if (nw % K != 0)
            throw std::invalid_argument("bit array length is not a whole number of elements");
        mtl::vec::dense_vector<T> v(nw / K);
        if (nw) std::memcpy(v.data(), bits.data(), nw * sizeof(W));
        return v;
    }, nb::arg("bits").noconvert());

    m.def(("_matrix_from_bits_" + sfx).c_str(),
          [](nb::ndarray<const W, nb::ndim<2>, nb::c_contig, nb::device::cpu> bits) {
        check_bit_transport<T>();
        const std::size_t rows = bits.shape(0), wcols = bits.shape(1);
        if (wcols % K != 0)
            throw std::invalid_argument("bit array width is not a whole number of elements");
        mtl::mat::dense2D<T> M(rows, wcols / K);
        if (rows * wcols) std::memcpy(M.data(), bits.data(), rows * wcols * sizeof(W));
        return M;
    }, nb::arg("bits").noconvert());
}

template <typename T>
void register_universal_norm(nb::module_& m) {
    using Vec = mtl::vec::dense_vector<T>;
    m.def("norm", [](const Vec& v, int ord) -> double {
        if (ord != 1 && ord != 2 && ord != -1)
            throw std::invalid_argument("ord must be 1, 2, or -1 (infinity)");
        nogil guard;
        if (ord == 1) return static_cast<double>(mtl::one_norm(v));
        if (ord == 2) return static_cast<double>(mtl::two_norm(v));
        return static_cast<double>(mtl::infinity_norm(v));
    }, "x"_a, "ord"_a = 2);
}

template <typename T>
void register_universal_dot(nb::module_& m) {
    using Vec = mtl::vec::dense_vector<T>;
    m.def("dot", [](const Vec& a, const Vec& b) -> double {
        if (a.size() != b.size())
            throw std::invalid_argument("vectors must have the same length");
        nogil guard;
        return static_cast<double>(mtl::dot(a, b));
    }, "a"_a, "b"_a);
}

template <typename T>
void register_universal_matvec(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;
    m.def("matvec", [](const Mat& A, const Vec& x) {
        if (A.num_cols() != x.size())
            throw std::invalid_argument("matvec: A.num_cols must equal len(x)");
        Vec y(A.num_rows());
        {
            nogil guard;
            mtl::mult(A, x, y);
        }
        return y;
    }, "A"_a, "x"_a,
       "Matrix-vector multiplication: y = A @ x");
}

template <typename T>
void register_universal_matmul(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    m.def("matmul", [](const Mat& A, const Mat& B) {
        if (A.num_cols() != B.num_rows())
            throw std::invalid_argument("matmul: A.num_cols must equal B.num_rows");
        Mat C(A.num_rows(), B.num_cols());
        {
            nogil guard;
            mtl::mult(A, B, C);
        }
        return C;
    }, "A"_a, "B"_a,
       "Matrix-matrix multiplication: C = A @ B");
}

// LU as a reusable factorization object for the Universal types (#69).
//
// solve() below already factors internally, but it throws the factorization
// away on every call. The object form is what makes a mixed-precision sweep
// affordable — factor once at O(n^3), then solve many right-hand sides at
// O(n^2) — and it is what the number-system benchmark times, since timing
// solve() would measure the factorization and the triangular solves together.
template <typename T>
void register_universal_lu(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;
    using LUF = LUFactor<T>;

    const std::string name = std::string("LUFactor_") + type_suffix<T>();
    nb::class_<LUF>(m, name.c_str())
        .def("solve", [](const LUF& self, const Vec& b_in) {
            if (b_in.size() != self.n)
                throw std::invalid_argument("LU.solve: dimension mismatch");
            Vec x(self.n);
            {
                nogil guard;
                Vec b(self.n);
                for (std::size_t i = 0; i < self.n; ++i) b[i] = b_in[i];
                mtl::lu_solve(self.LU, self.pivot, x, b);
            }
            return x;
        }, "b"_a, "Solve LUx = b for the previously factored A")
        .def_prop_ro("shape", [](const LUF& s) {
            return std::pair<std::size_t, std::size_t>(s.n, s.n);
        })
        .def_prop_ro("dtype", [](const LUF&) { return type_suffix<T>(); })
        .def_prop_ro("L", [](const LUF& self) {
            return Mat(lower_factor(self.LU, true));
        }, "The unit lower triangular factor L of A[perm] = L U, as a new matrix")
        .def_prop_ro("U", [](const LUF& self) {
            return Mat(upper_factor(self.LU));
        }, "The upper triangular factor U of A[perm] = L U, as a new matrix")
        .def_prop_ro("pivots", [](const LUF& self) { return perm_array(self.pivot); },
                     nb::rv_policy::move,
           "The row interchanges, LAPACK's ipiv numbered from 0: step k swapped "
           "row k with row pivots[k]")
        .def_prop_ro("perm", [](const LUF& self) {
            return perm_array(lu_row_permutation(self.pivot));
        }, nb::rv_policy::move, "The row permutation p[new] = old of partial pivoting: A[perm] == L @ U")
        .def("__repr__", [name](const LUF& s) {
            return "mtl5." + name + "(n=" + std::to_string(s.n) + ")";
        });

    m.def("lu", [](const Mat& A) {
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument("lu: matrix must be square");
        // Copied with the GIL held, then factored in place without it, as in
        // the native lu and in solve: mtl5.properties factors a quad-double A
        // with this binding since #320. The copy is taken first because
        // __setitem__ writes A's storage under the GIL, and reading it without
        // the GIL would race with that write, as in to_numpy's snapshot (#294)
        // (CodeRabbit review, #323).
        const std::size_t n = A.num_rows();
        Mat copy(n, n);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c) copy(r, c) = A(r, c);
        nogil guard;
        return LUF(std::move(copy));
    }, "A"_a, "LU factorization with partial pivoting");
}

template <typename T>
void register_universal_solve(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;
    m.def("solve", [](const Mat& A_in, const Vec& b_in) {
        std::size_t n = A_in.num_rows();
        if (A_in.num_cols() != n)
            throw std::invalid_argument("A must be square");
        if (b_in.size() != n)
            throw std::invalid_argument("b length must match A dimensions");

        auto x = mtl::vec::dense_vector<T>(n);
        {
            nogil guard;
            auto A = mtl::mat::dense2D<T>(n, n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c)
                    A(r, c) = A_in(r, c);

            auto b = mtl::vec::dense_vector<T>(n);
            for (std::size_t i = 0; i < n; ++i)
                b[i] = b_in[i];

            std::vector<std::size_t> pivot;
            int info = mtl::lu_factor(A, pivot);
            if (info != 0)
                throw_singular("solve", info);

            mtl::lu_solve(A, pivot, x, b);
        }
        return x;
    }, "A"_a, "b"_a);
}

// ===========================================================================
// Convenience: register all bindings for one type
// ===========================================================================
/// Containers and the zero-copy NumPy factories -- storage, no arithmetic.
///
/// Split out from register_native because the narrow integer types can carry
/// data long before they can compute with it: their operations need an
/// accumulator wider than the element type, and until that exists the generic
/// element-typed forms are not merely inexact but wrong. See the registration
/// site for the measurements.
template <typename T>
    requires std::is_arithmetic_v<T>
nb::class_<MatrixView<T>> register_native_storage(nb::module_& m) {
    register_native_vector<T>(m);
    auto mat_cls = register_native_matrix<T>(m);
    register_native_vector_factory<T>(m);
    register_native_matrix_factory<T>(m);
    // Returned rather than discarded so register_native can add `__matmul__`
    // back. The vector class needs no such treatment: it carries no arithmetic.
    return mat_cls;
}

template <typename T>
    requires std::is_arithmetic_v<T>
void register_native(nb::module_& m) {
    auto mat_cls = register_native_storage<T>(m);
    register_native_matrix_matmul<T>(mat_cls);
    register_native_norm_overload<T>(m);
    register_native_dot_overload<T>(m);
}

template <typename T>
    requires std::is_floating_point_v<T>
void register_native_with_solve(nb::module_& m) {
    register_native<T>(m);
    register_native_solve<T>(m);
    register_native_dense_ops<T>(m);
    register_native_matrix_norms<T>(m);
}

template <typename T>
void register_universal(nb::module_& m, const char* vec_factory, const char* mat_factory) {
    register_universal_vector<T>(m);
    register_universal_matrix<T>(m);
    register_universal_vector_factory<T>(m, vec_factory);
    register_universal_matrix_factory<T>(m, mat_factory);
    register_universal_from_bits<T>(m);
    register_universal_norm<T>(m);
    register_universal_dot<T>(m);
    register_universal_matvec<T>(m);
    register_universal_matmul<T>(m);
    register_universal_solve<T>(m);
    register_universal_lu<T>(m);
}

// ===========================================================================
// Sparse matrix bindings — compressed2D (CSR) for f32/f64
//
// Wraps mtl::mat::compressed2D<T> with constructors that accept the three
// CSR arrays (indptr, indices, data) from scipy.sparse.csr_matrix, and an
// extractor that returns them back. Provides matvec(x) for SpMV.
//
// MTL5's compressed2D uses size_type = std::size_t (uint64), so scipy
// matrices with int32 indices need to be converted on the boundary —
// scipy uses int32 indices by default for matrices below ~2 billion nnz.
// ===========================================================================
template <typename T>
    requires std::is_floating_point_v<T>
void register_sparse_matrix(nb::module_& m) {
    using SMat = mtl::mat::compressed2D<T>;
    using size_type = typename SMat::size_type;
    using VV = VectorView<T>;
    std::string name = std::string("SparseMatrix_") + type_suffix<T>();

    nb::class_<SMat>(m, name.c_str())
        .def("__init__", [](SMat* self, std::size_t nrows, std::size_t ncols,
                            nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indptr,
                            nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> indices,
                            nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> data) {
            // CSR layout: indptr.size() == nrows + 1, indices.size() == data.size() == nnz
            if (indptr.shape(0) != nrows + 1)
                throw std::invalid_argument("indptr length must be nrows + 1");
            if (indices.shape(0) != data.shape(0))
                throw std::invalid_argument("indices and data must have the same length");

            const std::size_t nnz = data.shape(0);
            const int64_t* ip = indptr.data();
            const int64_t* ix = indices.data();
            const T* dp = data.data();

            // Every kernel walks indptr and indexes x and y by the column
            // indices unchecked, so arrays that do not describe an nrows x
            // ncols matrix read and write out of bounds (#274). scipy checks
            // the same things in check_format().
            if (ip[0] != 0)
                throw std::invalid_argument("csr_matrix: indptr[0] must be 0, got " +
                                            std::to_string(ip[0]));
            for (std::size_t i = 0; i < nrows; ++i)
                if (ip[i + 1] < ip[i])
                    throw std::invalid_argument(
                        "csr_matrix: indptr must be non-decreasing, but indptr[" +
                        std::to_string(i + 1) + "] = " + std::to_string(ip[i + 1]) +
                        " < indptr[" + std::to_string(i) + "] = " + std::to_string(ip[i]));
            if (static_cast<uint64_t>(ip[nrows]) != nnz)
                throw std::invalid_argument("csr_matrix: indptr[-1] = " +
                                            std::to_string(ip[nrows]) +
                                            " must equal the number of entries, " +
                                            std::to_string(nnz));
            for (std::size_t k = 0; k < nnz; ++k)
                if (ix[k] < 0 || static_cast<uint64_t>(ix[k]) >= ncols)
                    throw std::invalid_argument("csr_matrix: column index " +
                                                std::to_string(ix[k]) + " at position " +
                                                std::to_string(k) + " is out of range for " +
                                                std::to_string(ncols) + " columns");

            // MTL5's compressed2D keeps each row sorted by column with no
            // repeats: element access is a binary search within the row, and
            // the direct solvers' symbolic analysis assumes it. scipy allows
            // unsorted and duplicate column indices (has_canonical_format),
            // so put such a row in canonical form here, summing duplicates as
            // scipy's sum_duplicates() does.
            std::vector<size_type> starts(nrows + 1);
            std::vector<size_type> idx;
            std::vector<T> val;
            idx.reserve(nnz);
            val.reserve(nnz);
            std::vector<std::pair<size_type, T>> row;
            starts[0] = 0;
            for (std::size_t i = 0; i < nrows; ++i) {
                const auto b = static_cast<std::size_t>(ip[i]);
                const auto e = static_cast<std::size_t>(ip[i + 1]);
                bool canonical = true;
                for (std::size_t k = b + 1; k < e; ++k)
                    if (ix[k] <= ix[k - 1]) { canonical = false; break; }
                if (canonical) {
                    for (std::size_t k = b; k < e; ++k) {
                        idx.push_back(static_cast<size_type>(ix[k]));
                        val.push_back(dp[k]);
                    }
                } else {
                    row.clear();
                    for (std::size_t k = b; k < e; ++k)
                        row.emplace_back(static_cast<size_type>(ix[k]), dp[k]);
                    // Stable, so repeats are summed in their input order.
                    std::stable_sort(row.begin(), row.end(),
                                     [](const auto& a, const auto& c) { return a.first < c.first; });
                    for (const auto& [c, v] : row) {
                        if (idx.size() > starts[i] && idx.back() == c)
                            val.back() += v;
                        else {
                            idx.push_back(c);
                            val.push_back(v);
                        }
                    }
                }
                starts[i + 1] = static_cast<size_type>(idx.size());
            }

            new (self) SMat(nrows, ncols, idx.size(), starts.data(), idx.data(), val.data());
        }, "nrows"_a, "ncols"_a, "indptr"_a, "indices"_a, "data"_a,
           "Construct a CSR sparse matrix from scipy-style arrays. Raises "
           "ValueError unless indptr starts at 0, never decreases and ends at "
           "len(data), and every column index is in [0, ncols). A row with "
           "unsorted or repeated column indices is sorted, and its repeats "
           "summed, as scipy's sum_duplicates() does, so nnz can be smaller "
           "than len(data).")
        .def_prop_ro("num_rows", &SMat::num_rows)
        .def_prop_ro("num_cols", &SMat::num_cols)
        .def_prop_ro("nnz", &SMat::nnz)
        .def_prop_ro("dtype", [](const SMat&) { return type_suffix<T>(); })
        .def_prop_ro("shape", [](const SMat& A) {
            return std::pair<std::size_t, std::size_t>(A.num_rows(), A.num_cols());
        })
        .def("to_csr_arrays", [](const SMat& A) {
            // Return (indptr, indices, data) as int64 + T NumPy arrays.
            // We allocate fresh buffers and let NumPy own them via capsule.
            std::size_t nrows = A.num_rows();
            std::size_t nnz = A.nnz();

            int64_t* ip = new int64_t[nrows + 1];
            for (std::size_t i = 0; i <= nrows; ++i)
                ip[i] = static_cast<int64_t>(A.ref_major()[i]);
            int64_t* ix = new int64_t[nnz];
            for (std::size_t i = 0; i < nnz; ++i)
                ix[i] = static_cast<int64_t>(A.ref_minor()[i]);
            T* dt = new T[nnz];
            for (std::size_t i = 0; i < nnz; ++i)
                dt[i] = A.ref_data()[i];

            std::size_t shape_ip[1] = { nrows + 1 };
            std::size_t shape_ix[1] = { nnz };
            std::size_t shape_dt[1] = { nnz };
            nb::capsule own_ip(ip, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
            nb::capsule own_ix(ix, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
            nb::capsule own_dt(dt, [](void* p) noexcept { delete[] static_cast<T*>(p); });

            auto a_ip = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(ip, 1, shape_ip, own_ip);
            auto a_ix = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(ix, 1, shape_ix, own_ix);
            auto a_dt = nb::ndarray<nb::numpy, T, nb::ndim<1>>(dt, 1, shape_dt, own_dt);
            return std::make_tuple(a_ip, a_ix, a_dt);
        }, "Return (indptr, indices, data) as NumPy arrays — scipy CSR layout")
        .def("matvec", [](const SMat& A, const VV& x) {
            if (A.num_cols() != x.vec.size())
                throw std::invalid_argument("matvec: A.num_cols must equal len(x)");
            mtl::vec::dense_vector<T> y(A.num_rows());
            {
                nogil guard;
                mtl::mult(A, x.vec, y);
            }
            return VV(std::move(y));
        }, "x"_a, "Sparse matrix-vector product: y = A @ x")
        .def("matvec", [](const SMat& A,
                          nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> x_np) {
            if (A.num_cols() != x_np.shape(0))
                throw std::invalid_argument("matvec: A.num_cols must equal len(x)");
            const std::size_t n = x_np.shape(0);
            const T* xp = x_np.data();
            mtl::vec::dense_vector<T> y(A.num_rows());
            {
                nogil guard;
                mtl::vec::dense_vector<T> x(n);
                for (std::size_t i = 0; i < n; ++i) x[i] = xp[i];
                mtl::mult(A, x, y);
            }
            return VV(std::move(y));
        }, "x"_a)
        // Transpose product, native. mtl::trans gives a lightweight view that
        // mult reads column-wise, so this needs no second copy of the matrix
        // and no round trip through scipy -- which is what mtl5.sparse's
        // LinearOperator had to do for rmatvec before this existed. The view
        // borrows A and is consumed here, so its lifetime is contained.
        .def("rmatvec", [](const SMat& A, const VV& x) {
            if (A.num_rows() != x.vec.size())
                throw std::invalid_argument("rmatvec: A.num_rows must equal len(x)");
            mtl::vec::dense_vector<T> y(A.num_cols());
            {
                nogil guard;
                mtl::mult(mtl::trans(A), x.vec, y);
            }
            return VV(std::move(y));
        }, "x"_a, "Transpose product: y = A.T @ x")
        .def("rmatvec", [](const SMat& A,
                           nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> x_np) {
            if (A.num_rows() != x_np.shape(0))
                throw std::invalid_argument("rmatvec: A.num_rows must equal len(x)");
            const std::size_t n = x_np.shape(0);
            const T* xp = x_np.data();
            mtl::vec::dense_vector<T> y(A.num_cols());
            {
                nogil guard;
                mtl::vec::dense_vector<T> x(n);
                for (std::size_t i = 0; i < n; ++i) x[i] = xp[i];
                mtl::mult(mtl::trans(A), x, y);
            }
            return VV(std::move(y));
        }, "x"_a)
        .def("tocoo", [](const SMat& A) {
            mtl::mat::coordinate2D<T> out(A.num_rows(), A.num_cols());
            {
                nogil guard;
                out.reserve(A.nnz());
                const auto& starts = A.ref_major();
                const auto& idx    = A.ref_minor();
                const auto& val    = A.ref_data();
                for (std::size_t i = 0; i < A.num_rows(); ++i)
                    for (std::size_t k = starts[i]; k < starts[i + 1]; ++k)
                        out.insert(i, idx[k], val[k]);
                out.sort();
            }
            return out;
        }, "Convert to COO (triplet) form")
        .def("__repr__", [](const SMat& A) {
            std::ostringstream os;
            os << "mtl5.SparseMatrix_" << type_suffix<T>()
               << "(shape=(" << A.num_rows() << ", " << A.num_cols() << ")"
               << ", nnz=" << A.nnz() << ")";
            return os.str();
        });
}

// ===========================================================================
// Iterative solvers and preconditioners
//
// Binds MTL5's CG, GMRES, BiCGSTAB along with ILU(0) and IC(0) preconditioners
// for compressed2D sparse matrices. All solvers return (x, info) following
// SciPy convention: info=0 on convergence, info=1 if max_iter exceeded.
//
// Optional callback receives the iteration number and current residual.
// Preconditioners expose .solve(b) for direct application and integrate
// with scipy via mtl5.sparse.as_linear_operator() on the Python side.
// ===========================================================================
template <typename T>
    requires std::is_floating_point_v<T>
void register_sparse_solvers(nb::module_& m) {
    using SMat = mtl::mat::compressed2D<T>;
    using Vec  = mtl::vec::dense_vector<T>;
    using VV   = VectorView<T>;
    using BasicIter = mtl::itl::basic_iteration<T>;

    // Helper: extract a fresh dense_vector copy from a VectorView or ndarray
    auto vec_from_view = [](const VV& v) {
        Vec out(v.vec.size());
        for (std::size_t i = 0; i < v.vec.size(); ++i) out[i] = v.vec[i];
        return out;
    };

    // ----- Conjugate Gradient -------------------------------------------
    m.def("_sparse_cg",
          [vec_from_view](const SMat& A, const VV& b_vv, T rtol, int maxiter) {
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument("cg: A must be square");
        if (A.num_rows() != b_vv.vec.size())
            throw std::invalid_argument("cg: A.num_rows must equal len(b)");

        Vec x(A.num_rows(), T{0});  // initial guess: zero
        int info = 0, iters = 0;
        double resid = 0.0;
        {
            nogil guard;
            Vec b = vec_from_view(b_vv);
            // Compute r0 = b - A*0 = b for the iteration controller
            BasicIter iter(b, maxiter, rtol);
            mtl::itl::pc::identity<SMat> M(A);
            info = mtl::itl::cg(A, x, b, M, iter);
            iters = iter.iterations();
            resid = static_cast<double>(iter.resid());
        }
        return std::make_tuple(VV(std::move(x)), info, iters, resid);
    }, "A"_a, "b"_a, "rtol"_a, "maxiter"_a,
       "Internal CG kernel — use mtl5.sparse.cg() for the public API");

    // ----- GMRES --------------------------------------------------------
    m.def("_sparse_gmres",
          [vec_from_view](const SMat& A, const VV& b_vv,
                          T rtol, int maxiter, int restart) {
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument("gmres: A must be square");
        if (A.num_rows() != b_vv.vec.size())
            throw std::invalid_argument("gmres: A.num_rows must equal len(b)");

        Vec x(A.num_rows(), T{0});
        int info = 0, iters = 0;
        double resid = 0.0;
        {
            nogil guard;
            Vec b = vec_from_view(b_vv);
            BasicIter iter(b, maxiter, rtol);
            mtl::itl::pc::identity<SMat> M(A);
            info = mtl::itl::gmres(A, x, b, M, iter, restart);
            iters = iter.iterations();
            resid = static_cast<double>(iter.resid());
        }
        return std::make_tuple(VV(std::move(x)), info, iters, resid);
    }, "A"_a, "b"_a, "rtol"_a, "maxiter"_a, "restart"_a,
       "Internal GMRES kernel — use mtl5.sparse.gmres() for the public API");

    // ----- BiCGSTAB -----------------------------------------------------
    m.def("_sparse_bicgstab",
          [vec_from_view](const SMat& A, const VV& b_vv, T rtol, int maxiter) {
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument("bicgstab: A must be square");
        if (A.num_rows() != b_vv.vec.size())
            throw std::invalid_argument("bicgstab: A.num_rows must equal len(b)");

        Vec x(A.num_rows(), T{0});
        int info = 0, iters = 0;
        double resid = 0.0;
        {
            nogil guard;
            Vec b = vec_from_view(b_vv);
            BasicIter iter(b, maxiter, rtol);
            mtl::itl::pc::identity<SMat> M(A);
            info = mtl::itl::bicgstab(A, x, b, M, iter);
            iters = iter.iterations();
            resid = static_cast<double>(iter.resid());
        }
        return std::make_tuple(VV(std::move(x)), info, iters, resid);
    }, "A"_a, "b"_a, "rtol"_a, "maxiter"_a,
       "Internal BiCGSTAB kernel — use mtl5.sparse.bicgstab() for the public API");
}

// ===========================================================================
// Module definition
// ===========================================================================
NB_MODULE(_core, m) {
    m.doc() = "MTL5 Python bindings — nanobind core module";

    // Version injected from pyproject.toml via CMake compile definition
#ifdef MTL5PY_VERSION
    m.attr("__version__") = MTL5PY_VERSION;
#else
    m.attr("__version__") = "0.0.0-dev";
#endif

    // ----- Device & backend management ---------------------------------------
    m.def("devices", []() {
        return std::vector<std::string>{"cpu"};
        // Future: enumerate KPU devices
    }, "List available execution devices");

    // Compile-time feature detection. These macros come from MTL5's INTERFACE
    // compile definitions (see the MTL5_WITH_* options in the top-level
    // CMakeLists), so what is reported here is what was actually built.
#ifdef MTL5_HAS_KPU
    constexpr bool has_kpu = true;
#else
    constexpr bool has_kpu = false;
#endif
#ifdef MTL5_HAS_BLAS
    constexpr bool has_blas = true;
#else
    constexpr bool has_blas = false;
#endif
#ifdef MTL5_HAS_LAPACK
    constexpr bool has_lapack = true;
#else
    constexpr bool has_lapack = false;
#endif
#ifdef MTL5_NATIVE_FAST_GEMM
    constexpr bool has_native_fast_gemm = true;
#else
    constexpr bool has_native_fast_gemm = false;
#endif
#ifdef MTL5_HAS_HIGHWAY
    constexpr bool has_highway = true;
#else
    constexpr bool has_highway = false;
#endif
#ifdef MTL5_HAS_ZLIB
    constexpr bool has_zlib = true;   // transparent .gz Matrix Market reading
#else
    constexpr bool has_zlib = false;
#endif

    // Dispatch order, highest preference first. "native" is MTL5's own blocked
    // GEMM / SIMD GEMV path (MTL5_NATIVE_FAST_GEMM); "reference" is the generic
    // scalar kernel that is always present.
    auto backend_list = []() {
        std::vector<std::string> b;
        if (has_kpu)              b.push_back("kpu");
        if (has_blas)             b.push_back("blas");
        if (has_native_fast_gemm) b.push_back("native");
        b.push_back("reference");
        return b;
    };

    m.def("backends", backend_list,
          "List available compute backends in dispatch order "
          "(KPU > BLAS > native > reference)");

    m.def("get_backend", [backend_list]() { return backend_list().front(); },
          "Return the compute backend that dense kernels actually dispatch to");

    m.def("set_backend", [backend_list](const std::string& name) {
        const auto available = backend_list();
        // "cpu" is accepted as a synonym for "reference" for backwards
        // compatibility with the original stub.
        const std::string want = (name == "cpu") ? "reference" : name;
        if (want != "reference" && want != "native" &&
            want != "blas" && want != "kpu")
            throw std::runtime_error("Unknown backend: '" + name +
                                     "'. Valid: cpu, reference, native, blas, kpu");

        bool compiled_in = false;
        for (const auto& b : available)
            if (b == want) compiled_in = true;
        if (!compiled_in) {
            std::string msg = "Backend '" + name + "' is not available in this build. "
                              "Backend selection is compile-time only; available: ";
            for (std::size_t i = 0; i < available.size(); ++i)
                msg += (i ? ", " : "") + available[i];
            if (want == "kpu")
                msg += ". The KPU backend is not yet available — hardware "
                       "support is in development.";
            else
                msg += ". Rebuild with the matching CMake option, e.g. "
                       "pip install . -C cmake.define.MTL5_WITH_BLAS=ON";
            throw std::runtime_error(msg);
        }
        // Compiled in: dispatch already prefers it. Nothing to switch at runtime.
    }, "name"_a,
       "Assert that a compute backend is available (selection is compile-time)");

    m.def("build_info", [has_kpu, has_blas, has_lapack,
                         has_native_fast_gemm, has_highway, has_zlib]() {
        nb::dict d;
        d["blas"]             = has_blas;
        d["lapack"]           = has_lapack;
        d["native_fast_gemm"] = has_native_fast_gemm;
        d["highway_simd"]     = has_highway;
        d["kpu"]              = has_kpu;
        d["zlib"]             = has_zlib;
        // The Universal release this build used, found or fetched. Its
        // headers carry no version macro, so CMake passes it in.
#ifdef MTL5PY_UNIVERSAL_VERSION
        d["universal"]        = MTL5PY_UNIVERSAL_VERSION;
#else
        d["universal"]        = "unknown";
#endif
        // The ISA this binary was actually COMPILED for, read from the
        // compiler's own predefined macros (MTL5 #443).
        //
        // This is the field that makes the booleans above interpretable.
        // `highway_simd: True` says Highway vectorised the micro-kernel; it does
        // not say how wide. Highway uses STATIC dispatch -- one ISA, fixed by
        // the compiler flags -- and our wheels build with MTL5_NATIVE_ARCH=OFF,
        // so a released wheel is x86-64 baseline (SSE2) no matter what the
        // machine running it supports. Compare against system_info()["cpu_simd"]
        // to see the gap: same flag, different answer, and only this one
        // explains the throughput.
        d["build_isa"]        = mtl::util::build_isa_list();
        // The quad multiply-accumulate (VNNI / SDOT), which build_isa alone does
        // not answer: AVXVNNI can be listed and still be unused (#96).
        //
        // THREE states, not a flag. "partial" is what every machine measured
        // upstream reports, and the ISAs implement OPPOSITE pairings first --
        // x86 has u8 x i8 at AVX3_DL and the symmetric ones only at AVX10.2,
        // ARM has i8 x i8 / u8 x u8 with DotProd and u8 x i8 only with I8MM --
        // so a single boolean mislabels at least one pairing on each of them.
        // quad_dot_native says which, per pairing mixed.matmul_quad accepts.
        // "Not native" means emulated: correct, just without the instruction.
        switch (mtl::simd::quad_dot_native_support) {
            case mtl::simd::quad_dot_support::all:     d["quad_dot"] = "all";     break;
            case mtl::simd::quad_dot_support::partial: d["quad_dot"] = "partial"; break;
            default:                                   d["quad_dot"] = "none";    break;
        }
        nb::dict per_pair;
        per_pair["u8xi8"] = mtl::simd::has_native_quad_dot_v<std::uint8_t, std::int8_t>;
        per_pair["i8xi8"] = mtl::simd::has_native_quad_dot_v<std::int8_t,  std::int8_t>;
        per_pair["u8xu8"] = mtl::simd::has_native_quad_dot_v<std::uint8_t, std::uint8_t>;
        d["quad_dot_native"]  = per_pair;
        return d;
    }, "Compile-time feature flags of this build, as a dict. 'build_isa' is the "
       "SIMD ISA the binary was compiled for; compare with "
       "system_info()['cpu_simd'], which is what the machine supports. "
       "'quad_dot' is 'none', 'partial' or 'all': how many 8-bit pairings get "
       "the native quad multiply-accumulate (VNNI / SDOT) rather than an "
       "emulation, and 'quad_dot_native' says which, keyed 'u8xi8', 'i8xi8', "
       "'u8xu8'.");

    m.def("system_info", []() {
        const mtl::util::system_info si = mtl::util::identify();
        nb::dict d;
        d["cpu_brand"]         = si.cpu.brand;
        d["cpu_vendor"]        = si.cpu.vendor;
        d["cpu_arch"]          = si.cpu.arch;
        d["cpu_logical_cores"] = si.cpu.logical_cores;
        // What the MACHINE supports. build_info()["build_isa"] is what this
        // binary may actually use; the two differ whenever an intended -march
        // flag did not take effect, which is the case that silently costs
        // several x and shows up nowhere else.
        d["cpu_simd"]          = mtl::util::simd_feature_list(si.cpu);
        d["os_name"]           = si.os.name;
        d["os_version"]        = si.os.version;
        d["compiler"]          = si.compiler.name;
        d["compiler_version"]  = si.compiler.version;
        d["cpp_standard"]      = si.compiler.cpp_standard;
        d["build_type"]        = si.compiler.build_type;
        return d;
    }, "CPU, OS and compiler identity of the machine this build is running on, "
       "as a dict. Detected at run time; pair with build_info() to tell what the "
       "machine can do apart from what this binary was built to use.");

    // ----- Threading ---------------------------------------------------------
    // MTL5's pool is a process-wide function-local static, sized ONCE from
    // MTL5_NUM_THREADS on first use (detail/thread_pool.hpp) and not resizable
    // afterwards. Both bindings are written around that constraint rather than
    // pretending it does not exist.
    m.def("get_num_threads", []() {
        // Materializes the pool if no kernel has run yet — which also fixes its
        // size, so a set_num_threads() after this point will fail loudly.
        return mtl::detail::thread_pool::instance().size();
    }, "Number of logical threads MTL5 kernels use (1 = serial)");

    m.def("set_num_threads", [](unsigned n) {
        if (n < 1)
            throw std::invalid_argument("set_num_threads: n must be >= 1");
        mtl5py_setenv("MTL5_NUM_THREADS", std::to_string(n).c_str());

        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        const unsigned want = n < hw ? n : hw;   // MTL5 clamps the same way

        // instance() either materializes the pool at the size we just asked for
        // or hands back an already-fixed one. Comparing the two is how we turn
        // "too late" into an error instead of a silent no-op.
        const unsigned got = mtl::detail::thread_pool::instance().size();
        if (got != want)
            throw std::runtime_error(
                "set_num_threads(" + std::to_string(n) + "): the MTL5 thread pool is "
                "already sized at " + std::to_string(got) + " and cannot be resized. "
                "MTL5 sizes it once, on the first kernel call. Call set_num_threads() "
                "before any MTL5 operation, or set MTL5_NUM_THREADS in the environment "
                "before importing mtl5.");
        return got;
    }, "n"_a,
       "Size the MTL5 thread pool. Must be called before the first MTL5 "
       "operation; returns the effective thread count (clamped to hardware "
       "concurrency). Raises RuntimeError if the pool is already sized.");

    // ----- Native C++ types (zero-copy via nb::ndarray) ----------------------
    register_native_with_solve<float>(m);     // f32
    register_native_with_solve<double>(m);    // f64
    register_native<int32_t>(m);              // i32
    register_native<int64_t>(m);              // i64

    // Narrow integers: STORAGE ONLY, deliberately. These are the OPERAND types
    // of MTL5's widening dot and integer GEMM -- the accumulator stays int32,
    // which is what vpdpbusd / vpmaddwd / SDOT take. Registering the containers
    // is what makes those kernels reachable at all; the accumulator policy that
    // drives them is a separate step (mtl5.mixed).
    //
    // `norm`, `dot` and `__matmul__` are NOT registered for these, and that is a
    // measurement rather than caution. All three default to accumulating in the
    // ELEMENT type, so on 8- and 16-bit operands they overflow almost
    // immediately. One input covers all three, because each sums the same six
    // products: vectors of six 100s, and a 6x6 of 100s. Exact dot and exact
    // A@A element are both 60000; exact two_norm is 244.9490.
    //
    //     op         i8        i16        u8
    //     dot        96        -5536      96
    //     two_norm   9.798     nan        9.798
    //     A @ A      96        -5536      96
    //
    // two_norm is sqrt(dot), which is what makes the i16 nan legible: the sum
    // wrapped NEGATIVE, and sqrt(-5536) has no answer to give.
    //
    // i16 has real headroom -- a 2x2 of 100s gives the exact 20000 -- so its
    // failure needs a longer k rather than being immediate. That is a difference
    // of degree, not of kind: k=4 already wraps it to -25536, and nothing in the
    // API tells a caller where the edge is. The accumulator is what moves it.
    //
    // The dot results are MTL5's documented two's-complement wrapping and become
    // useful the moment an int32 accumulator is supplied. `two_norm` is worse
    // than wrapping: it takes sqrt of a sum that has wrapped, and of a NEGATIVE
    // one for i16, so it yields nan. i32 and i64 had the same failure, reached
    // with ordinary values (three int32 50000s dotted to -1089934592), so they
    // now accumulate wider (ExactIntSum, #301): it is the user's decision that
    // they compute, rather than be withheld as these are.
    //
    // Exposing an operation that is wrong for almost all inputs is worse than
    // not exposing it, so these three carry data and nothing else until the
    // accumulator lands. `mtl5.dot(i8_vec, i8_vec)` and `i8_mat @ i8_mat` raise
    // TypeError rather than returning a wrapped number.
    //
    // Registering the containers also fixes a silent wrong-dtype bug. These
    // factories take nb::ndarray<T> WITHOUT .noconvert(), so nanobind's second
    // (converting) pass used to hand an int8 array to the float overload --
    // registered first -- and `mtl5.vector(np.arange(4, dtype=np.int8))`
    // returned a DenseVector_f32 that reported is_view=True while being a view
    // of the converted temporary, so writes through the NumPy array were
    // invisible. An exact match now resolves in the FIRST pass, before
    // conversion is considered. Every dtype still unregistered (f16, uint16,
    // uint64) keeps that behaviour -- see the note in mtl5_ndarray.cpp,
    // where .noconvert() was added for exactly this.
    register_native_storage<int8_t>(m);       // i8
    register_native_storage<int16_t>(m);      // i16
    register_native_storage<uint8_t>(m);      // u8
    // u32 is storage for one result: mixed.matmul_quad on (u8, u8), which the
    // hardware op accumulates in uint32 (#96). No arithmetic, like the others.
    register_native_storage<uint32_t>(m);     // u32

    // ----- Sparse matrices (CSR via mtl::compressed2D) -----------------------
    register_sparse_matrix<float>(m);
    register_sparse_matrix<double>(m);

    // ----- Iterative solvers (CG, GMRES, BiCGSTAB) ---------------------------
    register_sparse_solvers<float>(m);
    register_sparse_solvers<double>(m);

    // The preconditioners (ILU0, IC0 and the rest) are registered by
    // mtl5_krylov.cpp, as the type-erased hierarchy every Krylov solver accepts.

    // ----- Mixed precision (separate TU; see mtl5_mixed_precision.cpp) -------
    // Registered after the containers above so the classes it takes and returns
    // already exist in the module.
    register_mixed_precision(m);

    // ----- Sparse direct solvers (separate TU) -------------------------------
    // After the mixed-precision module, whose `mixed` submodule it extends with
    // the direct factorizations as refinement factors.
    register_sparse_direct(m);

    // ----- Dense factorizations: QR, LQ, LDL^T -------------------------------
    register_dense_factorizations(m);

    // ----- Eigen, BLAS L2/L3, property predicates ----------------------------
    register_dense_ops(m);

    // ----- Test-matrix generators and range vectors --------------------------
    register_generators(m);

    // ----- Sums and dot products in K-fold precision (separate TU) -----------
    register_accurate(m);

    // ----- Matrix Market I/O and spy visualization ---------------------------
    register_io(m);

    // ----- Alternative sparse storage formats: COO and ELL --------------------
    register_sparse_formats(m);

    // ----- N-dimensional array layer (mtl/array) ------------------------------
    register_ndarray_layer(m);

    // ----- Krylov solver / preconditioner dispatch ----------------------------
    register_krylov(m);

    // ----- Smoothers, grid transfer and multigrid -----------------------------
    register_multigrid(m);

    // ----- Matrix views -------------------------------------------------------
    register_views(m);

    // ----- Index-notation tensor algebra --------------------------------------
    register_tensor_algebra(m);

    // ----- Complex element types (c64, c128) ---------------------------------
    // Registered after the real overloads so that a complex NumPy array matches
    // a complex overload in nanobind's first (no-convert) pass rather than
    // being converted into a real one.
    register_complex(m);

    // ----- Universal number types (copy-converting from float64) -------------
    // Standard IEEE-style cfloat configurations
    register_universal<fp8>(m, "vector_fp8", "matrix_fp8");
    register_universal<fp16>(m, "vector_fp16", "matrix_fp16");

    // Posit types — tapered precision, ideal for ML on KPU
    register_universal<posit8>(m, "vector_posit8", "matrix_posit8");
    register_universal<posit16>(m, "vector_posit16", "matrix_posit16");
    register_universal<posit32>(m, "vector_posit32", "matrix_posit32");
    register_universal<posit64>(m, "vector_posit64", "matrix_posit64");

    // Fixed-point types
    register_universal<fixpnt8>(m, "vector_fixpnt8", "matrix_fixpnt8");
    register_universal<fixpnt16>(m, "vector_fixpnt16", "matrix_fixpnt16");

    // Logarithmic number system
    register_universal<lns16>(m, "vector_lns16", "matrix_lns16");
    register_universal<lns32>(m, "vector_lns32", "matrix_lns32");

    // Emulated IEEE binary32 — the control for emulation-overhead measurements
    register_universal<cfloat32>(m, "vector_cfloat32", "matrix_cfloat32");

    // Takum — the linear takum (Universal's bare takum, not takum_log)
    register_universal<takum16>(m, "vector_takum16", "matrix_takum16");
    register_universal<takum32>(m, "vector_takum32", "matrix_takum32");

    // Floating-point cascades — extended precision above float64
    register_universal<dd_cascade>(m, "vector_dd_cascade", "matrix_dd_cascade");
    register_universal<td_cascade>(m, "vector_td_cascade", "matrix_td_cascade");
    register_universal<qd_cascade>(m, "vector_qd_cascade", "matrix_qd_cascade");
}
