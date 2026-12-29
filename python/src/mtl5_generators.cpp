// mtl5-python -- test-matrix generators and NumPy-style range vectors
// (MTL5 #272/#293, ported from Universal's sw::blas).
//
// A named catalog of matrices with known pathologies: Hilbert and Lotkin for
// catastrophic conditioning, Frank and Wilkinson for clustered eigenvalues,
// Kahan and Moler for QR/Cholesky stress, Clement and Rosser for exact known
// spectra. These are the inputs a mixed-precision experiment actually wants,
// and hand-rolling them in Python is both tedious and easy to get subtly wrong.
//
// Everything here generates in float64. The Python layer's `dtype=` argument
// then rounds the float64 entries to the requested element type. For a type no
// wider than float64 that is the right semantics for a test matrix: the
// definitions are over the reals, and the float64 entry is the correctly
// rounded exact value for the integer-valued generators and for 1/(i+j+1),
// so rounding it again loses nothing a narrow type could hold. It also keeps
// one instantiation per generator instead of one per (generator, dtype) pair.
//
// A type WIDER than float64 (the dd/td/qd cascades, posit64) cannot get its
// digits from a float64 entry: hilbert(3, dtype="qd_cascade") stored 1/3 as
// [0.333..., 0, 0, 0] (#299). So the rational generators (hilbert, lehmer,
// lotkin) are also instantiated for those four types, as hilbert_<suffix> and
// so on, and evaluate each entry in the type itself. The other generators are
// integer-valued (exact either way), random, or built in float64 through a
// factorization, and their docstrings say "rounded from float64".

#include "mtl5_types.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <mtl/generators/clement.hpp>
#include <mtl/generators/companion.hpp>
#include <mtl/generators/forsythe.hpp>
#include <mtl/generators/frank.hpp>
#include <mtl/generators/hilbert.hpp>
#include <mtl/generators/ill_conditioned.hpp>
#include <mtl/generators/kahan.hpp>
#include <mtl/generators/laplacian.hpp>
#include <mtl/generators/lehmer.hpp>
#include <mtl/generators/lotkin.hpp>
#include <mtl/generators/magic.hpp>
#include <mtl/generators/minij.hpp>
#include <mtl/generators/moler.hpp>
#include <mtl/generators/ones.hpp>
#include <mtl/generators/pascal.hpp>
#include <mtl/generators/poisson.hpp>
#include <mtl/generators/randorth.hpp>
#include <mtl/generators/randspd.hpp>
#include <mtl/generators/randsvd.hpp>
#include <mtl/generators/randsym.hpp>
#include <mtl/generators/ranges.hpp>
#include <mtl/generators/rosser.hpp>
#include <mtl/generators/testsuite.hpp>
#include <mtl/generators/vandermonde.hpp>
#include <mtl/generators/wilkinson.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nb::literals;

namespace {

namespace gen = mtl::generators;

void require_positive(std::size_t n, const char* who) {
    if (n == 0) throw std::invalid_argument(std::string(who) + ": n must be >= 1");
}

/// rows x cols entries of `bytes` each must fit in std::size_t before MTL5
/// allocates them: dense2D allocates rows * cols with no overflow check, so
/// ones(2**32, 2**32) wrapped to a zero-size block and the fill wrote past it
/// (a segfault; #319). A size that fits but exceeds memory still raises
/// MemoryError from the allocation.
void require_fits(std::size_t rows, std::size_t cols, std::size_t bytes, const char* who) {
    if (rows > std::numeric_limits<std::size_t>::max() / cols / bytes)
        throw std::invalid_argument(std::string(who) + ": " + std::to_string(rows) + " x " +
                                    std::to_string(cols) + " is too large: its size overflows");
}

/// An n x n dense matrix of T: n >= 1, and n * n entries that fit.
template <typename T = double>
void require_square(std::size_t n, const char* who) {
    require_positive(n, who);
    require_fits(n, n, sizeof(T), who);
}

/// Several generators (hilbert, lehmer, lotkin, minij, ones) are lazy
/// expression types exposing operator()(r,c) rather than dense2D. Evaluate one
/// into an owning matrix.
template <typename Expr>
MatrixView<double> materialize(const Expr& e) {
    const std::size_t rows = e.num_rows(), cols = e.num_cols();
    mtl::mat::dense2D<double> out(rows, cols);
    {
        nogil guard;
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c)
                out(r, c) = static_cast<double>(e(r, c));
    }
    return MatrixView<double>(std::move(out));
}

/// hilbert, lehmer and lotkin evaluated in T, for the types wider than
/// float64 (see the header comment). Private: mtl5/__init__.py picks them for
/// dtype= of one of these types. A Universal matrix is bound as dense2D<T>
/// itself, not as a MatrixView.
template <typename T, typename Expr>
mtl::mat::dense2D<T> materialize_universal(const Expr& e) {
    const std::size_t rows = e.num_rows(), cols = e.num_cols();
    mtl::mat::dense2D<T> out(rows, cols);
    nogil guard;
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) out(r, c) = e(r, c);
    return out;
}

template <typename T>
void register_wide_rational_generators(nb::module_& g) {
    const std::string sfx = type_suffix<T>();
    g.def(("_hilbert_" + sfx).c_str(), [](std::size_t n) {
        require_square<T>(n, "hilbert");
        return materialize_universal<T>(gen::hilbert<T>(n));
    }, "n"_a);
    g.def(("_lehmer_" + sfx).c_str(), [](std::size_t n) {
        require_square<T>(n, "lehmer");
        return materialize_universal<T>(gen::lehmer<T>(n));
    }, "n"_a);
    g.def(("_lotkin_" + sfx).c_str(), [](std::size_t n) {
        require_square<T>(n, "lotkin");
        return materialize_universal<T>(gen::lotkin<T>(n));
    }, "n"_a);
}

/// geomspace without forming stop/start when that ratio is not a normal
/// double: geomspace(1e-300, 1e300, 5) gave [1e-300, inf, inf, inf, 1e300]
/// (#299). MTL5's start * ratio^t is kept where the ratio is normal, so those
/// results are unchanged; otherwise each value is interpolated in log space,
/// as NumPy does. The endpoints are pinned. MTL5's checks run first.
///
/// Templated on the element type for dtype= of a type wider than double
/// (#312), where the arithmetic runs in T; the endpoints are doubles either way.
posit64 posit64_nearest(const qd_cascade& value);

template <typename T>
mtl::vec::dense_vector<T> safe_geomspace(double start, double stop, std::size_t steps,
                                         bool endpoint) {
    if (!std::isfinite(start) || !std::isfinite(stop))
        throw std::invalid_argument("geomspace: endpoints must be finite");
    // posit64 tapers: converting an endpoint first clamped it to [2**-248,
    // 2**248], so geomspace(2**-260, 2**-100, 3) had 2**-174 for 2**-180, and
    // the ratio 1e60 kept about 10 fraction bits, so geomspace(1e-30, 1e30, 3)
    // missed 1 by 1.9e-4 (#319). As for linspace, the progression is computed
    // in qd_cascade from the exact double endpoints, and each value rounded to
    // posit64 once.
    if constexpr (std::is_same_v<T, posit64>) {
        const auto q = safe_geomspace<qd_cascade>(start, stop, steps, endpoint);
        mtl::vec::dense_vector<T> v(steps);
        for (std::size_t i = 0; i < steps; ++i) v[i] = posit64_nearest(q[i]);
        return v;
    }
    // The direct path needs the ratio in T's range as well as double's:
    // posit64 saturates at 2**248, so geomspace(2**-200, 2**200, 3,
    // dtype="posit64") had 2**-76 for its middle value (CodeRabbit on #314).
    const double ratio = stop / start;
    const double mag = std::fabs(ratio);
    const bool in_range = std::isnormal(ratio) &&
                          mag <= static_cast<double>(std::numeric_limits<T>::max()) &&
                          mag >= static_cast<double>(std::numeric_limits<T>::min());
    if (in_range || steps < 2)
        return gen::geomspace<T>(T(start), T(stop), steps, endpoint);
    // MTL5's checks, in its words; its start * ratio^t is not formed here.
    if (start == 0.0 || stop == 0.0)
        throw std::invalid_argument("geomspace: endpoints must be nonzero");
    if ((start < 0.0) != (stop < 0.0))
        throw std::invalid_argument("geomspace: endpoints must have the same sign");
    using std::exp;
    using std::log;
    mtl::vec::dense_vector<T> v(steps);
    const T sign = start < 0 ? T(-1.0) : T(1.0);
    const T la = log(T(std::fabs(start))), lb = log(T(std::fabs(stop)));
    const T divisor = T(static_cast<double>(endpoint ? steps - 1 : steps));
    for (std::size_t i = 0; i < steps; ++i)
        v[i] = sign * exp(la + (lb - la) * (T(static_cast<double>(i)) / divisor));
    v[0] = T(start);
    if (endpoint) v[steps - 1] = T(stop);
    return v;
}

/// A posit64 as an exact qd_cascade: d1 = double(p) rounds near 1, where
/// posit64 has up to 59 fraction bits, but p - d1 then has a few bits only,
/// well inside posit64's precision at its magnitude, so it and its double
/// are exact.
qd_cascade posit64_as_qd(const posit64& p) {
    const double d1 = static_cast<double>(p);
    const double d2 = static_cast<double>(p - posit64(d1));
    return qd_cascade(d1) + qd_cascade(d2);
}

/// The rounding boundary between neighbours lo < hi (both positive): the
/// value of the encoding one bit longer between them, as posit rounding goes
/// by the encoding. When that bit is a fraction bit it is their arithmetic
/// mean. When it is an exponent or regime bit, which is when lo and hi are
/// powers of two 4 or 16 apart (2**240 and 2**242, 2**244 and 2**248), it is
/// their geometric mean: Universal rounds 2**243 + 2**239 to 2**244.
qd_cascade posit64_midpoint(const posit64& lo, const posit64& hi) {
    const qd_cascade a = posit64_as_qd(lo), b = posit64_as_qd(hi);
    auto pow2 = [](const qd_cascade& x) {
        int e = 0;
        return x[1] == 0.0 && std::frexp(x[0], &e) == 0.5;
    };
    if (pow2(a) && pow2(b)) {
        const double r = b[0] / a[0];
        if (r == 4.0) return qd_cascade(a[0] * 2.0);
        if (r == 16.0) return qd_cascade(a[0] * 4.0);
    }
    return (a + b) * qd_cascade(0.5);
}

/// v rounded to posit64 once, as posit rounding is: by the encoding (see
/// posit64_midpoint), ties to the even one, never to zero or past maxpos.
/// Rounding the leading
/// limb first and adding the rest lost the tail: the midpoint of
/// linspace(2**33, 11 * 2**-22, 3) became 2**32 for 2**32 + 2**-19
/// (CodeRabbit on #314). From a candidate near the answer, each step
/// compares v with the exact midpoint of two neighbours in qd_cascade.
posit64 posit64_nearest(const qd_cascade& value) {
    if (value == qd_cascade(0.0)) return posit64(0.0);
    const bool negative = value < qd_cascade(0.0);
    const qd_cascade v = negative ? -value : value;
    // Past maxpos or below minpos the answer is that end: posit rounding
    // saturates. The limbs would saturate one by one and cancel:
    // linspace(2**400, 3 * 2**346, 3, dtype="posit64") had about 2**-240 in
    // the middle for maxpos (CodeRabbit on #314).
    const posit64 maxpos = std::numeric_limits<posit64>::max();
    const posit64 minpos = std::numeric_limits<posit64>::min();
    if (v >= posit64_as_qd(maxpos)) return negative ? -maxpos : maxpos;
    if (v <= posit64_as_qd(minpos)) return negative ? -minpos : minpos;
    // The candidate: the limbs summed in posit64, smallest first, within an
    // encoding or so of the answer. posit64(double(v)) is not: near 1
    // posit64 has up to 59 fraction bits, more than double's 53, so double(v)
    // can be ten encodings away.
    posit64 c(v[3]);
    c += posit64(v[2]);
    c += posit64(v[1]);
    c += posit64(v[0]);
    for (int k = 0; k < 4; ++k) {  // up
        posit64 n = c;
        ++n;
        if (n.isnar()) break;  // c is maxpos
        const qd_cascade mid = posit64_midpoint(c, n);
        if (v > mid || (v == mid && c.bits().test(0))) c = n;
        else break;
    }
    for (int k = 0; k < 4; ++k) {  // down
        posit64 n = c;
        --n;
        if (n.iszero()) break;  // c is minpos
        const qd_cascade mid = posit64_midpoint(n, c);
        if (v < mid || (v == mid && c.bits().test(0))) c = n;
        else break;
    }
    return negative ? -c : c;
}

/// linspace in T by MTL5's difference form, start + i (stop - start)/d, with
/// the endpoints pinned. For the cascades stop - start of two doubles is
/// exact, and a constant run stays constant (a weighted sum of the endpoints
/// halved the smallest subnormal to zero, CodeRabbit on #314).
///
/// posit64 tapers: at 2**240 it has fewer fraction bits than double, and
/// 2**243 has no encoding, so the difference form in posit64 gave -2**239 for
/// linspace(-2**240, 2**240, 3) and 0 for linspace(2**244, 2**240, 3)
/// (CodeRabbit on #314). It is computed in qd_cascade, where stop - start is
/// exact, and each value rounded to posit64 once (posit64_nearest).
template <typename T>
mtl::vec::dense_vector<T> wide_linspace(double start, double stop, std::size_t steps,
                                        bool endpoint) {
    if constexpr (std::is_same_v<T, posit64>) {
        const auto q = wide_linspace<qd_cascade>(start, stop, steps, endpoint);
        mtl::vec::dense_vector<T> v(steps);
        for (std::size_t i = 0; i < steps; ++i) v[i] = posit64_nearest(q[i]);
        if (steps > 0) v[0] = T(start);
        if (endpoint && steps > 1) v[steps - 1] = T(stop);
        return v;
    } else {
        mtl::vec::dense_vector<T> v(steps);
        if (steps == 0) return v;
        const T a(start), b(stop);
        if (steps == 1) {
            v[0] = a;
            return v;
        }
        const std::size_t d = endpoint ? steps - 1 : steps;
        const T step = (b - a) / T(static_cast<double>(d));
        for (std::size_t i = 0; i < steps; ++i) v[i] = a + T(static_cast<double>(i)) * step;
        v[0] = a;
        if (endpoint) v[steps - 1] = b;
        return v;
    }
}

/// arange, linspace, logspace and geomspace evaluated in T, for dtype= of a
/// type wider than float64 (#312): linspace(0, 1, 4, dtype="qd_cascade")[1]
/// was 1/3 rounded to float64, [0.333..., 0, 0, 0]. Private, picked by
/// mtl5/__init__.py as the wide rational generators are.
template <typename T>
void register_wide_range_generators(nb::module_& m) {
    const std::string sfx = type_suffix<T>();
    m.def(("_arange_" + sfx).c_str(), [](std::int64_t start, std::int64_t stop, std::int64_t step) {
        if (step == 0) throw std::invalid_argument("arange: step must be nonzero");
        nogil guard;
        // MTL5's count, in its unsigned arithmetic (ceil(span / |step|), exact
        // for every int64 span), without building its float64 vector only to
        // read its size (#319); each integer is then converted exactly.
        std::size_t n = 0;
        if (step > 0 && stop > start) {
            const std::uint64_t span = static_cast<std::uint64_t>(stop) - static_cast<std::uint64_t>(start);
            const std::uint64_t mag = static_cast<std::uint64_t>(step);
            n = static_cast<std::size_t>(span / mag + (span % mag != 0));
        } else if (step < 0 && stop < start) {
            const std::uint64_t span = static_cast<std::uint64_t>(start) - static_cast<std::uint64_t>(stop);
            const std::uint64_t mag = 0u - static_cast<std::uint64_t>(step);
            n = static_cast<std::size_t>(span / mag + (span % mag != 0));
        }
        mtl::vec::dense_vector<T> v(n);
        std::int64_t sample = start;
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = exact_from_int64<T>(sample);
            if (i + 1 < n) sample += step;
        }
        return v;
    }, "start"_a, "stop"_a, "step"_a = 1);
    m.def(("_linspace_" + sfx).c_str(), [](double start, double stop, std::size_t steps,
                                           bool endpoint) {
        nogil guard;
        return wide_linspace<T>(start, stop, steps, endpoint);
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true);
    m.def(("_logspace_" + sfx).c_str(), [](double start, double stop, std::size_t steps,
                                           bool endpoint, double base) {
        nogil guard;
        // MTL5's logspace is pow(base, linspace): the exponents come from
        // wide_linspace here for the same reason.
        using std::pow;
        if constexpr (std::is_same_v<T, posit64>) {
            // pow in posit64 rounded the exponent and then the power (#319):
            // both in qd_cascade, rounded to posit64 once.
            auto e = wide_linspace<qd_cascade>(start, stop, steps, endpoint);
            // qd_cascade's pow is NaN for a negative base, where posit64's pow
            // gave the signed power at an integer exponent, as double's does:
            // the power of |base| takes the sign of (-1)**e, and a fractional
            // exponent of a negative base stays NaR (CodeRabbit review, #322).
            const qd_cascade qb(std::fabs(base));
            mtl::vec::dense_vector<T> v(e.size());
            const posit64 minpos = std::numeric_limits<posit64>::min();
            const posit64 nar = posit64_nearest(qd_cascade(std::nan("")));
            for (std::size_t i = 0; i < e.size(); ++i) {
                // posit64 has no infinity: an infinite or NaN base is NaR, as
                // converting it is, and as main gave (qd_cascade's pow would
                // saturate inf**e to maxpos or minpos).
                if (!std::isfinite(base)) {
                    v[i] = nar;
                    continue;
                }
                // A zero base, as posit64's pow gave it: 0**0 is 1, 0**e is 0
                // for e > 0 and NaR for e < 0. qd_cascade's pow goes through
                // log(0) and gave NaR at 0 and maxpos below it (CodeRabbit
                // review, #322).
                if (base == 0.0) {
                    const qd_cascade z(0.0);
                    v[i] = e[i] == z ? posit64(1) : e[i] > z ? posit64(0) : nar;
                    continue;
                }
                bool negate = false;
                if (base < 0.0) {
                    // Integrality and parity in qd_cascade, not through one
                    // double: 2**53 + 1 is an integer exponent whose low bit a
                    // double drops (CodeRabbit review, #322). Each pass takes
                    // the integer part of the leading double off the rest; an
                    // integer is used up exactly, a fraction leaves a rest.
                    qd_cascade rest = e[i];
                    for (int pass = 0; pass < 8 && rest != qd_cascade(0.0); ++pass) {
                        const double whole = std::trunc(static_cast<double>(rest));
                        if (whole == 0.0) break;
                        negate ^= std::fmod(whole, 2.0) != 0.0;
                        rest -= qd_cascade(whole);
                    }
                    if (rest != qd_cascade(0.0)) {
                        v[i] = nar;
                        continue;
                    }
                }
                const qd_cascade q = pow(qb, e[i]);
                // A power below double's range underflows to an exact zero in
                // qd_cascade, but is not zero: posit rounding saturates it to
                // minpos, as it does any value below 2**-248 (local CodeRabbit
                // review). A zero base was handled above.
                const posit64 p = q == qd_cascade(0.0) ? minpos : posit64_nearest(q);
                v[i] = negate ? -p : p;
            }
            return v;
        } else {
            auto e = wide_linspace<T>(start, stop, steps, endpoint);
            const T tb(base);
            for (std::size_t i = 0; i < e.size(); ++i) e[i] = pow(tb, e[i]);
            return e;
        }
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true, "base"_a = 10.0);
    m.def(("_geomspace_" + sfx).c_str(), [](double start, double stop, std::size_t steps,
                                            bool endpoint) {
        if (start == 0.0 || stop == 0.0)
            throw std::invalid_argument("geomspace: endpoints must be nonzero");
        nogil guard;
        return safe_geomspace<T>(start, stop, steps, endpoint);
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true);
}

MatrixView<double> wrap(mtl::mat::dense2D<double>&& m) {
    return MatrixView<double>(std::move(m));
}

VectorView<double> wrapv(mtl::vec::dense_vector<double>&& v) {
    return VectorView<double>(std::move(v));
}

}  // namespace

// ===========================================================================
void register_generators(nb::module_& m) {
    nb::module_ g = m.def_submodule(
        "generators", "Named test matrices with known pathologies, and "
                      "NumPy-style range vectors");

    register_wide_rational_generators<dd_cascade>(g);
    register_wide_rational_generators<td_cascade>(g);
    register_wide_rational_generators<qd_cascade>(g);
    register_wide_rational_generators<posit64>(g);
    register_wide_range_generators<dd_cascade>(m);
    register_wide_range_generators<td_cascade>(m);
    register_wide_range_generators<qd_cascade>(m);
    register_wide_range_generators<posit64>(m);

    // ----- square, size only -------------------------------------------------
    g.def("clement", [](std::size_t n) {
        require_square(n, "clement");
        nogil guard; return wrap(gen::clement<double>(n));
    }, "n"_a,
       "Tridiagonal with eigenvalues exactly -(n-1), -(n-3), ..., n-1 — a "
       "spectrum you can check against without a reference implementation");

    g.def("frank", [](std::size_t n) {
        require_square(n, "frank");
        nogil guard; return wrap(gen::frank<double>(n));
    }, "n"_a, "Upper Hessenberg with ill-conditioned small eigenvalues");

    g.def("pascal", [](std::size_t n) {
        require_square(n, "pascal");
        nogil guard; return wrap(gen::pascal<double>(n));
    }, "n"_a, "Symmetric positive definite, binomial entries, grows ill-conditioned fast");

    g.def("wilkinson", [](std::size_t n) {
        if (n % 2 == 0)
            throw std::invalid_argument("wilkinson: n must be odd");
        require_square(n, "wilkinson");
        nogil guard; return wrap(gen::wilkinson<double>(n));
    }, "n"_a, "Symmetric tridiagonal with pairs of nearly-equal eigenvalues (odd n)");

    g.def("rosser", []() {
        nogil guard; return wrap(gen::rosser<double>());
    }, "The 8x8 Rosser matrix: a double eigenvalue, a zero eigenvalue, and two "
       "eigenvalues that differ only in the last bits");

    g.def("magic", [](std::size_t n) {
        require_square(n, "magic");
        nogil guard; return wrap(gen::magic<double>(n));
    }, "n"_a,
       "Magic square of order n. Singly-even orders (n = 4k+2) are not "
       "supported upstream and raise.");

    g.def("hilbert", [](std::size_t n) {
        require_square(n, "hilbert");
        return materialize(gen::hilbert<double>(n));
    }, "n"_a,
       "H(i,j) = 1/(i+j+1) — the canonical ill-conditioned matrix; the "
       "condition number grows roughly like e^(3.5n)");

    g.def("lehmer", [](std::size_t n) {
        require_square(n, "lehmer");
        return materialize(gen::lehmer<double>(n));
    }, "n"_a, "Symmetric positive definite, min(i,j)/max(i,j); inverse is tridiagonal");

    g.def("lotkin", [](std::size_t n) {
        require_square(n, "lotkin");
        return materialize(gen::lotkin<double>(n));
    }, "n"_a, "Hilbert with the first row replaced by ones — nonsymmetric and ill-conditioned");

    g.def("minij", [](std::size_t n) {
        require_square(n, "minij");
        return materialize(gen::minij<double>(n));
    }, "n"_a, "A(i,j) = min(i,j)+1, symmetric positive definite");

    // n is None when omitted, not 0: an explicit ones(m, 0) was read as "not
    // given" and returned m x m (#248).
    g.def("ones", [](std::size_t rows, std::optional<std::size_t> cols) {
        require_positive(rows, "ones");
        if (cols) require_positive(*cols, "ones");
        require_fits(rows, cols.value_or(rows), sizeof(double), "ones");
        return materialize(gen::ones<double>(rows, cols.value_or(rows)));
    }, "m"_a, "n"_a = nb::none(), "All-ones matrix; n defaults to m");

    // ----- parameterized -----------------------------------------------------
    g.def("forsythe", [](std::size_t n, double alpha) {
        require_square(n, "forsythe");
        nogil guard; return wrap(gen::forsythe<double>(n, alpha));
    }, "n"_a, "alpha"_a = 1e-10,
       "Perturbed Jordan block: a companion matrix whose eigenvalues are the "
       "n-th roots of alpha, so a tiny alpha makes them cluster savagely");

    g.def("kahan", [](std::size_t n, double theta) {
        require_square(n, "kahan");
        nogil guard; return wrap(gen::kahan<double>(n, theta));
    }, "n"_a, "theta"_a = 1.2,
       "Upper triangular; column-pivoted QR fails to reveal its rank");

    g.def("moler", [](std::size_t n, double alpha) {
        require_square(n, "moler");
        nogil guard; return wrap(gen::moler<double>(n, alpha));
    }, "n"_a, "alpha"_a = -1.0,
       "Symmetric positive definite with one small eigenvalue");

    g.def("companion", [](const std::vector<double>& coeffs) {
        if (coeffs.empty())
            throw std::invalid_argument("companion: need at least one coefficient");
        nogil guard; return wrap(gen::companion<double>(coeffs));
    }, "coeffs"_a, "Companion matrix of a monic polynomial; its eigenvalues are the roots");

    g.def("vandermonde", [](const std::vector<double>& nodes) {
        if (nodes.empty())
            throw std::invalid_argument("vandermonde: need at least one node");
        nogil guard; return wrap(gen::vandermonde<double>(nodes));
    }, "nodes"_a, "Vandermonde matrix on the given nodes — ill-conditioned for clustered nodes");

    // ----- random with prescribed structure ----------------------------------
    // Each takes an optional keyword `seed` (#154). With None, MTL5's unseeded
    // overload draws from its non-deterministic engine, as before. With an int,
    // the seeded overload gives the same matrix on every call; MTL5 draws its
    // seeded matrices portably (operation/random.hpp, MTL5 #844).
    g.def("randorth", [](std::size_t n, std::optional<std::uint64_t> seed) {
        require_square(n, "randorth");
        nogil guard;
        return wrap(seed ? gen::randorth<double>(n, *seed) : gen::randorth<double>(n));
    }, "n"_a, nb::kw_only(), "seed"_a = nb::none(),
       "Random orthogonal matrix (Q from a QR of a random matrix). seed: an int "
       "for a reproducible matrix, None (default) for a fresh one");

    g.def("randspd", [](std::size_t n, const std::vector<double>& eigenvalues,
                        std::optional<std::uint64_t> seed) {
        // Before the size check: n = 0 with an empty spectrum would otherwise
        // reach randorth(0), which hands a zero leading dimension to LAPACK's
        // geqrf on a MTL5_WITH_LAPACK build.
        require_square(n, "randspd");
        if (eigenvalues.size() != n)
            throw std::invalid_argument("randspd: need exactly n eigenvalues");
        // Finite too: an inf eigenvalue built a matrix of inf (#299).
        for (double e : eigenvalues)
            if (!(e > 0.0) || !std::isfinite(e))
                throw std::invalid_argument(
                    "randspd: all eigenvalues must be positive and finite");
        nogil guard;
        return wrap(seed ? gen::randspd<double>(n, eigenvalues, *seed)
                         : gen::randspd<double>(n, eigenvalues));
    }, "n"_a, "eigenvalues"_a, nb::kw_only(), "seed"_a = nb::none(),
       "Symmetric positive definite with exactly the prescribed spectrum — the "
       "way to build a matrix of a chosen condition number. seed: an int for a "
       "reproducible matrix, None (default) for a fresh one");

    // The (kappa, mode) form (#165). kappa is keyword-only, so a positional
    // second argument still means the eigenvalues, and a one-element list can't
    // be read as a condition number.
    g.def("randspd", [](std::size_t n, double kappa, int mode,
                        std::optional<std::uint64_t> seed) {
        require_square(n, "randspd");
        if (!(kappa >= 1.0) || !std::isfinite(kappa))
            throw std::invalid_argument("randspd: kappa must be finite and >= 1");
        // Checked here so the message names randspd: MTL5's make_sigma says
        // "randsvd" for every caller.
        if (mode < 1 || mode > 5)
            throw std::invalid_argument("randspd: mode must be 1-5, got " + std::to_string(mode));
        nogil guard;
        return wrap(seed ? gen::randspd<double>(n, kappa, mode, *seed)
                         : gen::randspd<double>(n, kappa, mode));
    }, "n"_a, nb::kw_only(), "kappa"_a, "mode"_a = 3, "seed"_a = nb::none(),
       "Symmetric positive definite with condition number exactly kappa: the "
       "eigenvalues are randsvd's singular values for kappa and mode (1 one "
       "large, 2 one small, 3 geometric, 4 arithmetic, 5 random), in "
       "[1/kappa, 1]. kappa and mode are keyword-only. seed: an int for a "
       "reproducible matrix, None (default) for a fresh one");

    g.def("randsym", [](std::size_t n, const std::vector<double>& eigenvalues,
                        std::optional<std::uint64_t> seed) {
        require_square(n, "randsym");
        if (eigenvalues.size() != n)
            throw std::invalid_argument("randsym: need exactly n eigenvalues");
        // randspd and randsvd refuse a non-finite value; randsym built a
        // matrix of NaN from one (#299).
        for (double e : eigenvalues)
            if (!std::isfinite(e))
                throw std::invalid_argument("randsym: all eigenvalues must be finite");
        nogil guard;
        return wrap(seed ? gen::randsym<double>(n, eigenvalues, *seed)
                         : gen::randsym<double>(n, eigenvalues));
    }, "n"_a, "eigenvalues"_a, nb::kw_only(), "seed"_a = nb::none(),
       "Symmetric with the prescribed spectrum; negative eigenvalues are allowed, "
       "so this is how to build a controlled indefinite matrix. seed: an int for "
       "a reproducible matrix, None (default) for a fresh one");

    // MTL5 #970 (issue 961). num_negative is keyword-only: mode and
    // num_negative are both small ints, and a positional call could swap them
    // without an error.
    g.def("randsym_indefinite", [](std::size_t n, double kappa, int mode,
                                   std::size_t num_negative,
                                   std::optional<std::uint64_t> seed) {
        require_square(n, "randsym_indefinite");
        // Checked here, as randspd does, so the message names this function:
        // MTL5's make_sigma says "randsvd" for every caller (#225).
        if (!(kappa >= 1.0) || !std::isfinite(kappa))
            throw std::invalid_argument("randsym_indefinite: kappa must be finite and >= 1");
        if (mode < 1 || mode > 5)
            throw std::invalid_argument("randsym_indefinite: mode must be 1-5, got " +
                                        std::to_string(mode));
        if (num_negative > n)
            throw std::invalid_argument("randsym_indefinite: num_negative must be <= n");
        nogil guard;
        return wrap(seed ? gen::randsym_indefinite<double>(n, kappa, mode, num_negative, *seed)
                         : gen::randsym_indefinite<double>(n, kappa, mode, num_negative));
    }, "n"_a, "kappa"_a, "mode"_a = 3, nb::kw_only(), "num_negative"_a,
       "seed"_a = nb::none(),
       "Symmetric indefinite with condition number exactly kappa and exactly "
       "num_negative negative eigenvalues: the eigenvalues of randsvd's mode, "
       "with a random seeded subset of them negated, as LAPACK's DLATMS does. "
       "The inertia is (n - num_negative, num_negative, 0). The condition number "
       "holds for n >= 2: n = 1 gives [1], or [-1] with one negative, so its "
       "condition number is 1 whatever kappa is. seed: an int for a "
       "reproducible matrix, None (default) for a fresh one");

    g.def("randsvd", [](std::size_t rows, std::size_t cols, double kappa, int mode,
                        std::optional<std::uint64_t> seed) {
        require_positive(rows, "randsvd");
        require_positive(cols, "randsvd");
        require_fits(rows, cols, sizeof(double), "randsvd");
        // Checked here, as randspd does, rather than left to MTL5's make_sigma
        // (#248): the binding's own check let kappa = inf through.
        if (!(kappa >= 1.0) || !std::isfinite(kappa))
            throw std::invalid_argument("randsvd: kappa must be finite and >= 1");
        if (mode < 1 || mode > 5)
            throw std::invalid_argument("randsvd: mode must be 1-5, got " + std::to_string(mode));
        nogil guard;
        // The rectangular form, also for m == n: randsvd(n, n, kappa, mode, seed)
        // is MTL5's square seeded matrix too.
        return wrap(seed ? gen::randsvd<double>(rows, cols, kappa, mode, *seed)
                         : gen::randsvd<double>(rows, cols, kappa, mode));
    }, "m"_a, "n"_a, "kappa"_a, "mode"_a = 3, nb::kw_only(), "seed"_a = nb::none(),
       "Random matrix with condition number exactly kappa; mode selects how the "
       "singular values are distributed between 1 and 1/kappa. seed: an int for "
       "a reproducible matrix, None (default) for a fresh one");

    // The prescribed-spectrum form (#165): U Sigma V^T with these singular
    // values, a gap or a cluster where kappa and mode can't put one. sigma is
    // keyword-only, so it can't be confused with kappa.
    g.def("randsvd", [](std::size_t rows, std::size_t cols, const std::vector<double>& sigma,
                        std::optional<std::uint64_t> seed) {
        require_positive(rows, "randsvd");
        require_positive(cols, "randsvd");
        require_fits(rows, cols, sizeof(double), "randsvd");
        if (sigma.size() != std::min(rows, cols))
            throw std::invalid_argument("randsvd: sigma must have min(m, n) entries");
        // MTL5 places sigma on the diagonal as given: a negative or NaN entry
        // would silently give a matrix whose singular values are not sigma.
        for (double s : sigma)
            if (!(s >= 0.0) || !std::isfinite(s))
                throw std::invalid_argument("randsvd: every sigma must be finite and >= 0");
        nogil guard;
        return wrap(seed ? gen::randsvd<double>(rows, cols, sigma, *seed)
                         : gen::randsvd<double>(rows, cols, sigma));
    }, "m"_a, "n"_a, nb::kw_only(), "sigma"_a, "seed"_a = nb::none(),
       "Random m x n matrix U Sigma V^T with exactly the singular values sigma "
       "(min(m, n) of them, finite and >= 0, in any order), for a spectrum "
       "kappa and mode can't describe. sigma is keyword-only. seed: an int for "
       "a reproducible matrix, None (default) for a fresh one");

    // ----- sparse ------------------------------------------------------------
    // These return CSR, not dense — they are the structured sparse systems the
    // iterative and direct solvers are usually benchmarked on.
    g.def("laplacian_1d", [](std::size_t n) {
        require_positive(n, "laplacian_1d");
        require_fits(n, 3, sizeof(double) + sizeof(std::size_t), "laplacian_1d");
        nogil guard; return gen::laplacian_1d<double>(n);
    }, "n"_a, "1-D Laplacian, tridiagonal [-1 2 -1], as a sparse matrix");

    g.def("laplacian_2d", [](std::size_t nx, std::size_t ny) {
        require_positive(nx, "laplacian_2d");
        require_positive(ny, "laplacian_2d");
        // nx * ny unknowns with up to 5 stored entries each (#319): the
        // product wrapped, and MTL5's inserter then indexed a 0 x 0 matrix.
        require_fits(nx, ny, 5 * (sizeof(double) + sizeof(std::size_t)), "laplacian_2d");
        nogil guard; return gen::laplacian_2d<double>(nx, ny);
    }, "nx"_a, "ny"_a, "2-D 5-point Laplacian on an nx-by-ny grid, as a sparse matrix");

    g.def("poisson2d", [](std::size_t nx, std::size_t ny) {
        require_positive(nx, "poisson2d");
        require_positive(ny, "poisson2d");
        // nx * ny unknowns with up to 5 stored entries each (#319): the
        // product wrapped, and MTL5's inserter then indexed a 0 x 0 matrix.
        require_fits(nx, ny, 5 * (sizeof(double) + sizeof(std::size_t)), "poisson2d");
        nogil guard; return gen::poisson2d_dirichlet<double>(nx, ny);
    }, "nx"_a, "ny"_a, "2-D Poisson with Dirichlet boundaries, as a sparse matrix");

    // ----- the named test suite ----------------------------------------------
    // names() and kappa() are pure data. by_name() is deliberately absent: it
    // reads .mtx files out of the MTL5 source tree, which a wheel does not
    // carry. Load those with mtl5.sparse.from_scipy(scipy.io.mmread(...)).
    g.def("testsuite_names", []() { return mtl::testsuite::names(); },
          "Names in MTL5's published test-matrix catalog");

    g.def("testsuite_kappa", [](const std::string& name) {
        return mtl::testsuite::kappa(name);
    }, "name"_a,
       "Published condition number for a catalog matrix — a reference value to "
       "check a computed condition number against");

    // ----- ill-conditioned dot products and sums (Ogita, Rump and Oishi) -----
    // Unlike the matrices above, these are generated in the requested type,
    // not in float64 and rounded: their entries are chosen so that the exact
    // dot product (or sum) of the T values cancels, and rounding float64
    // entries to float32 afterwards would destroy that. So dtype= is handled
    // here, and only float32 and float64 exist (the exact accumulator the
    // construction needs covers those). The seed drives MTL5's portable
    // generator: the same seed gives the same vectors on every platform.
    g.def("gen_dot", [](std::size_t n, double cond, std::uint64_t seed,
                        const std::string& dtype) -> nb::tuple {
        auto make = [&]<typename T>() {
            mtl::generators::ill_conditioned_dot<T> r;
            {
                nogil guard;
                r = gen::gen_dot<T>(n, cond, seed);
            }
            return nb::make_tuple(VectorView<T>(std::move(r.x)), VectorView<T>(std::move(r.y)),
                                  static_cast<double>(r.d), r.cond);
        };
        if (dtype == "f64") return make.template operator()<double>();
        if (dtype == "f32") return make.template operator()<float>();
        throw std::invalid_argument("gen_dot: dtype must be 'f64' or 'f32', got '" + dtype + "'");
    }, "n"_a, "cond"_a, "seed"_a, "dtype"_a = "f64",
       "GenDot (Ogita, Rump and Oishi 2005, Algorithm 6.1): vectors x, y of "
       "length n >= 6 whose dot product has a condition number of about cond "
       "(>= 1). Returns (x, y, dot, achieved_cond): dot is x.y rounded to "
       "nearest from the exact value, and achieved_cond is "
       "2 abs(x).abs(y) / abs(x.y), "
       "typically within a factor of 10 or so of cond.");

    g.def("gen_sum", [](std::size_t n, double cond, std::uint64_t seed,
                        const std::string& dtype) -> nb::tuple {
        auto make = [&]<typename T>() {
            mtl::generators::ill_conditioned_sum<T> r;
            {
                nogil guard;
                r = gen::gen_sum<T>(n, cond, seed);
            }
            return nb::make_tuple(VectorView<T>(std::move(r.p)), static_cast<double>(r.s), r.cond);
        };
        if (dtype == "f64") return make.template operator()<double>();
        if (dtype == "f32") return make.template operator()<float>();
        throw std::invalid_argument("gen_sum: dtype must be 'f64' or 'f32', got '" + dtype + "'");
    }, "n"_a, "cond"_a, "seed"_a, "dtype"_a = "f64",
       "An ill-conditioned sum of even length n >= 12, built the paper's way: "
       "GenDot of length n / 2, each product split exactly into its rounded "
       "value and its error, the n summands permuted. Returns (p, sum, "
       "achieved_cond): sum is the exact sum rounded to nearest, and "
       "achieved_cond is sum(abs(p)) / abs(sum(p)), about half the dot "
       "product's.");

    // ----- range vectors -----------------------------------------------------
    m.def("arange", [](std::int64_t start, std::int64_t stop, std::int64_t step) {
        if (step == 0) throw std::invalid_argument("arange: step must be nonzero");
        nogil guard; return wrapv(gen::arange<double>(start, stop, step));
    }, "start"_a, "stop"_a, "step"_a = 1, "Integer-stepped range, NumPy semantics");

    m.def("linspace", [](double start, double stop, std::size_t steps, bool endpoint) {
        nogil guard; return wrapv(gen::linspace<double>(start, stop, steps, endpoint));
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true,
       "Evenly spaced values, NumPy semantics");

    m.def("logspace", [](double start, double stop, std::size_t steps, bool endpoint,
                         double base) {
        nogil guard; return wrapv(gen::logspace<double>(start, stop, steps, endpoint, base));
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true, "base"_a = 10.0,
       "Evenly spaced on a log scale between base**start and base**stop");

    m.def("geomspace", [](double start, double stop, std::size_t steps, bool endpoint) {
        if (start == 0.0 || stop == 0.0)
            throw std::invalid_argument("geomspace: endpoints must be nonzero");
        nogil guard; return wrapv(safe_geomspace<double>(start, stop, steps, endpoint));
    }, "start"_a, "stop"_a, "steps"_a, "endpoint"_a = true,
       "Geometric progression between the endpoints themselves — note this is a "
       "true geometric progression, not logspace's exponents");
}
