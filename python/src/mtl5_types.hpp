#pragma once
// Shared across the mtl5-python translation units: the Universal type aliases,
// the Python-facing dtype naming, the zero-copy view wrappers, and the GIL
// policy. Split out when the mixed-precision bindings moved into their own TU
// (they carry the heavy template instantiations, so keeping them separate keeps
// incremental builds tolerable).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <mtl/vec/dense_vector.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/compressed2D.hpp>

#include <universal/number/cfloat/cfloat.hpp>
#include <universal/number/posit/posit.hpp>
#include <universal/number/fixpnt/fixpnt.hpp>
#include <universal/number/lns/lns.hpp>
#include <universal/number/takum/takum.hpp>
#include <universal/number/dd_cascade/dd_cascade.hpp>
#include <universal/number/td_cascade/td_cascade.hpp>
#include <universal/number/qd_cascade/qd_cascade.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

// ===========================================================================
// GIL policy
//
// `nogil` marks a region that runs pure C++ on memory we own (or on a NumPy
// buffer the caller handed us) with the interpreter released, so MTL5's
// threaded kernels (#221/#297) can actually overlap with Python and a long
// factorization no longer freezes the interpreter.
//
// Rules for every use:
//   * No Python C-API inside the region. That means no nb::object, no
//     nb::cast, no nb::ndarray construction, and no destruction of a
//     VectorView/MatrixView (its `source` member is an nb::object).
//   * Raw pointers and shapes are read from an ndarray BEFORE the region;
//     dereferencing them inside is fine.
//   * Throwing out of the region is safe — the guard reacquires the GIL while
//     unwinding, before nanobind translates the exception.
//   * Reading a borrowed NumPy buffer without the GIL carries the same
//     contract as any nogil extension: the caller must not mutate the array
//     from another thread for the duration of the call.
// ===========================================================================
using nogil = nb::gil_scoped_release;

// ===========================================================================
// Read-only input (#116)
//
// An entry point that only reads or copies its array takes
// nb::ndarray<const T>: with a non-const T nanobind admits writable arrays
// only, and pandas 3's copy-on-write hands out read-only ones from
// Series.to_numpy(). The zero-copy views keep a non-const T, because they alias
// the array and can write through it. Each registers a second overload on
// const T, AFTER its own, that calls this, so a read-only array gets a reason
// instead of nanobind's signature dump. That overload must be .noconvert() too,
// or nanobind's second pass would convert an unrelated dtype into it and blame
// read-only-ness for a dtype mismatch.
// ===========================================================================
[[noreturn]] inline void refuse_read_only(const char* fn, const char* copy_fn) {
    std::string msg = std::string("mtl5.") + fn
        + "() is a zero-copy view that can write through to the array, so it "
          "needs a writable one, and this array is read-only (pandas 3 "
          "returns these from to_numpy()). ";
    if (copy_fn) msg += std::string("Use mtl5.") + copy_fn + "(a), or pass ";
    else         msg += "Pass ";
    msg += "np.array(a) to copy it first.";
    throw nb::type_error(msg.c_str());
}

// ---------------------------------------------------------------------------
// Universal type aliases
// ---------------------------------------------------------------------------
using fp8     = sw::universal::fp8;
using fp16    = sw::universal::fp16;

// Posit types — tapered precision floats with two exponent bits
using posit8  = sw::universal::posit<8, 2>;
using posit16 = sw::universal::posit<16, 2>;
using posit32 = sw::universal::posit<32, 2>;
using posit64 = sw::universal::posit<64, 2>;

// Fixed-point types — saturating arithmetic for bounded precision
// fixpnt8<8,4>: range [-8, 8) with 4 fractional bits (resolution 1/16)
// fixpnt16<16,8>: range [-128, 128) with 8 fractional bits (resolution 1/256)
using fixpnt8  = sw::universal::fixpnt<8, 4, sw::universal::Saturate>;
using fixpnt16 = sw::universal::fixpnt<16, 8, sw::universal::Saturate>;

// Logarithmic number system — multiplications become additions
using lns16 = sw::universal::lns<16, 8>;
using lns32 = sw::universal::lns<32, 16>;

// IEEE-754 binary32 through the cfloat emulation layer. Universal calls this
// `single`/`fp32`; it is spelled cfloat32 on the Python side to say plainly
// that it is the EMULATED single, not the hardware `float`. That pairing is
// the point: cfloat32-vs-float isolates the cost of emulation itself from the
// cost of any particular format, which is what makes it the control in the
// number-system benchmarks (#69).
using cfloat32 = sw::universal::fp32;

// Takum — the LINEAR takum, a tapered format. Universal's bare `takum` is the
// linear variant (base 2); the logarithmic one is `takum_log`, not bound here.
// rbits=3 is the value the takum reference uses, and a block type as wide as
// the format keeps the value in a single limb instead of the several the
// uint8_t default would take. These are universal_dtypes' takum16 and takum32
// exactly, so the bits interoperate.
using takum16 = sw::universal::takum<16, 3, uint16_t>;
using takum32 = sw::universal::takum<32, 3, uint32_t>;

// Floating-point cascades: an unevaluated sum of 2/3/4 doubles, carrying
// roughly 32/48/64 decimal digits. Unlike every other type here these are
// plain classes, not template instantiations -- the width is fixed by how many
// doubles are in the cascade -- so they are aliased only for naming symmetry.
using dd_cascade = sw::universal::dd_cascade;
using td_cascade = sw::universal::td_cascade;
using qd_cascade = sw::universal::qd_cascade;

// Complex, named for NumPy's convention: the digits are the TOTAL width, so
// c64 is a pair of float32 and c128 a pair of float64.
using c64  = std::complex<float>;
using c128 = std::complex<double>;

/// The error for a zero or NaN LU pivot, in one wording for lu and solve, real
/// and complex alike. `info` is lu_factor's 1-based pivot number; the message
/// names the 0-based row, as inv, ldlt and cholesky do (#268). MTL5 refuses a
/// NaN pivot as it does a zero one, and a NaN (posit's NaR, a NaN entry) is
/// not a sign of singularity, hence "or a NaN in it" (#225).
[[noreturn]] inline void throw_singular(const char* fn, int info) {
    throw std::runtime_error(std::string(fn) +
                             ": singular matrix, or a NaN in it (zero or NaN pivot at row " +
                             std::to_string(info - 1) + ")");
}

template <typename T> struct is_complex : std::false_type {};
template <typename T> struct is_complex<std::complex<T>> : std::true_type {};
template <typename T> inline constexpr bool is_complex_v = is_complex<T>::value;

// True when element type T is bound to Python through a VectorView/MatrixView
// wrapper rather than as a bare MTL5 container. The native and complex types
// are; the Universal number systems are bound as containers directly. Several
// helpers need to know which, and `std::is_arithmetic_v` was standing in for it
// before complex arrived -- which is no longer the same question.
template <typename T>
inline constexpr bool uses_view_wrapper_v = std::is_arithmetic_v<T> || is_complex_v<T>;

// ---------------------------------------------------------------------------
// Human-readable suffix for Python class names and dtype strings
// ---------------------------------------------------------------------------
template <typename T> constexpr const char* type_suffix();
template <> constexpr const char* type_suffix<float>()   { return "f32"; }
template <> constexpr const char* type_suffix<double>()  { return "f64"; }
template <> constexpr const char* type_suffix<int32_t>() { return "i32"; }
template <> constexpr const char* type_suffix<int64_t>() { return "i64"; }
// Narrow integers, for MTL5's widening dot and integer GEMM: the accumulator is
// int32 while the OPERANDS are 8- or 16-bit, which is what the hardware
// multiply-accumulate instructions take. int8_t/uint8_t are signed/unsigned
// char, so these are distinct specializations from the ones above rather than
// aliases of them.
template <> constexpr const char* type_suffix<int8_t>()  { return "i8"; }
template <> constexpr const char* type_suffix<int16_t>() { return "i16"; }
template <> constexpr const char* type_suffix<uint8_t>() { return "u8"; }
// The quad multiply-accumulate's result for u8 x u8 (mixed.matmul_quad).
template <> constexpr const char* type_suffix<uint32_t>() { return "u32"; }
template <> constexpr const char* type_suffix<fp8>()     { return "fp8"; }
template <> constexpr const char* type_suffix<fp16>()    { return "fp16"; }
template <> constexpr const char* type_suffix<posit8>()  { return "posit8"; }
template <> constexpr const char* type_suffix<posit16>() { return "posit16"; }
template <> constexpr const char* type_suffix<posit32>() { return "posit32"; }
template <> constexpr const char* type_suffix<posit64>() { return "posit64"; }
template <> constexpr const char* type_suffix<fixpnt8>() { return "fixpnt8"; }
template <> constexpr const char* type_suffix<fixpnt16>(){ return "fixpnt16"; }
template <> constexpr const char* type_suffix<lns16>()   { return "lns16"; }
template <> constexpr const char* type_suffix<lns32>()   { return "lns32"; }
template <> constexpr const char* type_suffix<cfloat32>(){ return "cfloat32"; }
template <> constexpr const char* type_suffix<takum16>() { return "takum16"; }
template <> constexpr const char* type_suffix<takum32>() { return "takum32"; }
template <> constexpr const char* type_suffix<dd_cascade>() { return "dd_cascade"; }
template <> constexpr const char* type_suffix<td_cascade>() { return "td_cascade"; }
template <> constexpr const char* type_suffix<qd_cascade>() { return "qd_cascade"; }
template <> constexpr const char* type_suffix<c64>()     { return "c64"; }
template <> constexpr const char* type_suffix<c128>()    { return "c128"; }

// ===========================================================================
// VectorView<T> — zero-copy wrapper around dense_vector<T>
//
// Holds a nb::object reference to the Python source array to prevent GC.
// The dense_vector uses MTL5's non-owning constructor (borrows memory).
// When _source is empty, the vector owns its memory (from vector_copy or solve).
// ===========================================================================
template <typename T>
struct VectorView {
    mtl::vec::dense_vector<T> vec;
    nb::object source;  // prevents GC of source array; empty if owning
    std::string device_name = "cpu";

    // Non-owning view of external data
    VectorView(std::size_t n, T* data, nb::object src)
        : vec(n, data), source(std::move(src)) {}

    // Owning vector (copy or result of computation)
    explicit VectorView(mtl::vec::dense_vector<T>&& v)
        : vec(std::move(v)) {}

    bool is_view() const { return source.is_valid(); }
};

// ===========================================================================
// lower_factor -- the triangular factor of an in-place Cholesky or LDL^T
//
// cholesky_factor, cholesky_h_factor and ldlt_factor overwrite the lower
// triangle and leave the strict upper triangle as it was, holding A's entries.
// A caller asking for L wants those zeroed, and for LDL^T the unit diagonal
// restored (the stored diagonal is D).
// ===========================================================================
template <typename T>
mtl::mat::dense2D<T> lower_factor(const mtl::mat::dense2D<T>& F, bool unit_diagonal) {
    const std::size_t n = F.num_rows();
    mtl::mat::dense2D<T> L(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
            L(r, c) = c < r ? F(r, c) : (c == r ? (unit_diagonal ? T(1) : F(r, c)) : T(0));
    return L;
}

// upper_factor -- U from an in-place LU (lu_factor), its upper triangle with
// the diagonal; the strict lower triangle, which holds L, is zeroed.
template <typename T>
mtl::mat::dense2D<T> upper_factor(const mtl::mat::dense2D<T>& F) {
    const std::size_t n = F.num_rows();
    mtl::mat::dense2D<T> U(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
            U(r, c) = c >= r ? F(r, c) : T(0);
    return U;
}

// lu_row_permutation -- lu_factor's interchanges (pivot[k] is the row swapped
// with row k at step k) as one permutation p[new] = old, so A[p] == L U.
inline std::vector<std::size_t> lu_row_permutation(const std::vector<std::size_t>& pivot) {
    std::vector<std::size_t> p(pivot.size());
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = i;
    for (std::size_t k = 0; k < pivot.size(); ++k) std::swap(p[k], p[pivot[k]]);
    return p;
}

// perm_array -- an index vector (a permutation, or a pivot record) as a NumPy
// int64 array.
inline nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>
perm_array(const std::vector<std::size_t>& p) {
    const std::size_t n = p.size();
    int64_t* buf = new int64_t[n];
    for (std::size_t i = 0; i < n; ++i) buf[i] = static_cast<int64_t>(p[i]);
    std::size_t shape[1] = { n };
    nb::capsule owner(buf, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
    return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(buf, 1, shape, owner);
}

// ===========================================================================
// MatrixView<T> — zero-copy wrapper around dense2D<T>
// ===========================================================================
template <typename T>
struct MatrixView {
    mtl::mat::dense2D<T> mat;
    nb::object source;
    std::string device_name = "cpu";

    // Non-owning view of external data
    MatrixView(std::size_t rows, std::size_t cols, T* data, nb::object src)
        : mat(rows, cols, data), source(std::move(src)) {}

    // Owning matrix (copy or result of computation)
    explicit MatrixView(mtl::mat::dense2D<T>&& m)
        : mat(std::move(m)) {}

    bool is_view() const { return source.is_valid(); }
};

// ===========================================================================
// PreconditionerWrapper — an MTL5 preconditioner plus the factor dimension, so
// a mismatched RHS fails with a clean Python error before reaching the kernel.
// Shared because the mixed-precision TU passes these to sparse iterative
// refinement (any object exposing solve(x, b) satisfies that contract).
// ===========================================================================
template <typename PC, typename T>
struct PreconditionerWrapper {
    PC pc;
    std::size_t n;

    PreconditionerWrapper(const mtl::mat::compressed2D<T>& A)
        : pc(A), n(A.num_rows()) {}

    /// The object mtl::sparse::iterative_refine drives via solve(x, b).
    /// Every wrapper that can act as a refinement factorization exposes this,
    /// so one binding template serves preconditioners and direct factors alike.
    const PC& factor() const { return pc; }
};

// Registered by mtl5_mixed_precision.cpp — convert(), the accumulator-policy
// operations, and the iterative-refinement entry points.
void register_mixed_precision(nb::module_& m);

// Registered by mtl5_dense_factor.cpp — QR, LQ and LDL^T. Bunch-Kaufman is
// withheld pending stillwater-sc/mtl5#335.
void register_dense_factorizations(nb::module_& m);

// Registered by mtl5_dense_ops.cpp — eigen, BLAS L2/L3, property predicates.
// SVD (and the condition/rank queries built on it) is withheld pending
// stillwater-sc/mtl5#337.
void register_dense_ops(nb::module_& m);

// ===========================================================================
// Accumulator vocabulary
//
// Shared between the mixed-precision operations and the sparse factorizations
// so that `accumulator=` means the same thing everywhere it appears.
// ===========================================================================
enum class AccKind { Default, F32, F64, FMA32, FMA64, Quire, I32, Compensated, Exact };

inline constexpr const char* kAccumulatorHelp =
    "valid accumulators: None (element precision), 'f32', 'f64', "
    "'fma32', 'fma64'/'fma', 'quire', 'compensated' and 'exact' (float32 and "
    "float64 operands), 'i32' (8- and 16-bit integer operands)";

/// `i32_ok` is true only for the narrow integer element types, where an int32
/// accumulator is the whole point -- it is what vpmaddwd / vpdpbusd / SDOT
/// accumulate into. Offering it on a float or posit dtype would be meaningless,
/// so it is rejected by name rather than silently ignored.
///
/// `ieee_ok` is true only for float32 and float64 operands. 'compensated'
/// (MTL5's compensated_accumulator, Dot2 as an accumulator) is built on the
/// error-free transformations two_sum and two_product, which exist only for
/// binary IEEE types; 'exact' (exact_accumulator, a Kulisch accumulator) is
/// defined for binary32 and binary64 alone.
inline AccKind parse_acc(const std::optional<std::string>& spec,
                         const char* dtype, bool quire_ok, bool i32_ok = false,
                         bool ieee_ok = false) {
    if (!spec || *spec == "none" || *spec == "default") return AccKind::Default;
    const std::string& a = *spec;
    if (a == "f32" || a == "float32") return AccKind::F32;
    if (a == "f64" || a == "float64") return AccKind::F64;
    if (a == "fma32")                 return AccKind::FMA32;
    if (a == "fma" || a == "fma64")   return AccKind::FMA64;
    if (a == "i32" || a == "int32") {
        if (!i32_ok)
            throw std::invalid_argument(
                std::string("accumulator='i32' is not available for dtype '") + dtype +
                "': an int32 accumulator is for 8- and 16-bit INTEGER operands "
                "(i8, i16, u8), which is what the hardware widening "
                "multiply-accumulate takes. Use 'f64' to accumulate in double.");
        return AccKind::I32;
    }
    if (a == "compensated" || a == "exact") {
        if (!ieee_ok)
            throw std::invalid_argument(
                "accumulator='" + a + "' is not available for dtype '" + dtype +
                "' here: it is MTL5's " +
                (a == "exact" ? std::string("exact_accumulator") : std::string("compensated_accumulator")) +
                ", defined for float32 and float64 operands, and offered by the "
                "mtl5.mixed operations on those. Use 'quire' for an exact sum in "
                "the Universal types, or 'f64'.");
        return a == "exact" ? AccKind::Exact : AccKind::Compensated;
    }
    if (a == "quire") {
        if (!quire_ok)
            throw std::invalid_argument(
                std::string("accumulator='quire' is not available for dtype '") + dtype +
                "': Universal provides a quire for float32, float64 and the posit, "
                "cfloat, lns and fixpnt families. Use 'f64' to accumulate in "
                "double instead.");
        return AccKind::Quire;
    }
    throw std::invalid_argument("unknown accumulator '" + a + "'; " + kAccumulatorHelp);
}

// Registered by mtl5_tensor.cpp — index-notation tensor algebra.
void register_tensor_algebra(nb::module_& m);

// Registered by mtl5_views.cpp — matrix views.
void register_views(nb::module_& m);

// Registered by mtl5_multigrid.cpp — smoothers, grid transfer, multigrid.
void register_multigrid(nb::module_& m);

// Registered by mtl5_krylov.cpp — Krylov solver / preconditioner dispatch.
void register_krylov(nb::module_& m);

// Registered by mtl5_ndarray.cpp — the N-D array layer (mtl/array).
void register_ndarray_layer(nb::module_& m);

// Registered by mtl5_sparse_formats.cpp — COO and ELL storage formats.
void register_sparse_formats(nb::module_& m);

// Registered by mtl5_complex.cpp — complex element types.
void register_complex(nb::module_& m);

// Registered by mtl5_io.cpp — Matrix Market I/O and spy PNG output.
void register_io(nb::module_& m);

// Registered by mtl5_generators.cpp — named test matrices and range vectors.
void register_generators(nb::module_& m);

// Registered by mtl5_accurate.cpp — SumK and DotK.
void register_accurate(nb::module_& m);

// Registered by mtl5_sparse_direct.cpp — the sparse direct factorizations and
// the fill-reducing orderings.
void register_sparse_direct(nb::module_& m);
