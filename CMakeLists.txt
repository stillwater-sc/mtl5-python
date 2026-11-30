cmake_minimum_required(VERSION 3.22)
project(mtl5_python CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# GCC 12 is the documented minimum (README, docs/getting-started.md). GCC 11
# cannot compile Universal 5.13 and later, whose constexpr code constructs a
# std::vector, so fail here with the reason rather than with pages of errors
# from inside Universal's headers.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
    message(FATAL_ERROR
        "GCC ${CMAKE_CXX_COMPILER_VERSION} is too old: mtl5-python needs GCC 12 or later "
        "(or Clang 15+, MSVC 2022). Point CXX at a newer compiler, e.g. CXX=g++-12.")
endif()

# MSVC: report correct __cplusplus value so that C++20 headers like <bit>
# are properly detected by Universal's bit_cast.hpp
if(MSVC)
    add_compile_options(/Zc:__cplusplus)
endif()

option(MTL5_ENABLE_PYTHON "Build Python bindings" ON)

# C++ numerical experiments under applications/. Deliberately OFF by default:
# scikit-build-core drives this file on every `pip install`, so an ON default
# would compile a demo binary into every user's install for no benefit to them.
# Turn it on explicitly:  cmake -DMTL5_BUILD_APPLICATIONS=ON
option(MTL5_BUILD_APPLICATIONS "Build the C++ applications under applications/" OFF)

# ---------------------------------------------------------------------------
# MTL5 acceleration options
#
# Every MTL5_WITH_*/MTL5_NATIVE_* option defaults to OFF upstream, which
# compiles out MTL5's entire native performance path — mtl::mult falls back to
# the generic scalar kernel and get_backend() can only ever report "reference".
# We declare the same option names here so the cache entry exists before MTL5's
# own option() runs, which lets us pick wheel-appropriate defaults while still
# honouring an explicit -D on the command line.
#
# MTL5_NATIVE_FAST_GEMM and MTL5_WITH_HIGHWAY are ON together, and that pairing
# is not optional. The blocked GEMM pays a packing cost that only pays off once
# the micro-kernel is actually vectorised, and mtl::simd falls back to a
# scalar batch (lane count 1) unless Highway is present. Measured here,
# double-precision matmul, GCC -O3, single thread, no -march=native:
#
#     config                       n=200      n=600     n=1000
#     both OFF (status quo)      3.51 GF/s  2.67 GF/s  2.15 GF/s
#     fast GEMM alone            0.79 GF/s  0.79 GF/s  0.79 GF/s   <- 3.4x SLOWER
#     fast GEMM + Highway       12.63 GF/s 14.40 GF/s 14.66 GF/s   <- 5.5-6.8x faster
#
# Highway is fetched at a pinned version, is Apache-2.0/BSD-3-Clause, and uses
# STATIC dispatch — one ISA chosen by the compiler flags. With no -march that
# is the x86-64 baseline, which is what the numbers above measure, so the
# result is still a portable binary.
#
#   MTL5_NATIVE_FAST_GEMM  ON  — blocked GEMM / SIMD GEMV. if-constexpr gated to
#                                dense contiguous float/double, so int/posit/
#                                fixpnt/lns still take the generic path.
#   MTL5_WITH_HIGHWAY      ON  — vectorises that kernel. See the table above for
#                                what happens if you turn this off on its own.
#   MTL5_WITH_BLAS         OFF — needs a BLAS on the build machine.
#   MTL5_WITH_LAPACK       OFF — needs LAPACK; enables geev/syev/gesdd dispatch,
#                                which the Phase 3 eigen/SVD bindings will want.
#   MTL5_NATIVE_ARCH       OFF — -march=native lets Highway target AVX2/AVX-512
#                                instead of the baseline, but the binary then
#                                only runs on machines like the build host.
#                                Worth enabling for a local build, never for a
#                                distributed wheel.
#
# Override at install time, e.g.:
#   pip install . -C cmake.define.MTL5_WITH_BLAS=ON \
#                 -C cmake.define.MTL5_WITH_LAPACK=ON
# ---------------------------------------------------------------------------
option(MTL5_NATIVE_FAST_GEMM "Route mtl::mult through MTL5's blocked GEMM / SIMD GEMV" ON)
option(MTL5_WITH_HIGHWAY     "Use Google Highway as the mtl::simd backend"             ON)
option(MTL5_WITH_BLAS        "Link an external BLAS for dense acceleration"            OFF)
option(MTL5_WITH_LAPACK      "Link LAPACK (enables geev/syev/gesdd dispatch)"          OFF)
option(MTL5_NATIVE_ARCH      "Tune for the host CPU (-march=native; non-portable)"     OFF)

if(MTL5_NATIVE_FAST_GEMM AND NOT MTL5_WITH_HIGHWAY)
    message(WARNING
        "MTL5_NATIVE_FAST_GEMM=ON with MTL5_WITH_HIGHWAY=OFF is slower than "
        "turning both off: the blocked GEMM pays its packing cost but mtl::simd "
        "falls back to a scalar batch, so the micro-kernel never vectorises "
        "(measured ~3.4x slower than the generic kernel). Enable "
        "MTL5_WITH_HIGHWAY, or set MTL5_NATIVE_FAST_GEMM=OFF as well.")
endif()

# --- MTL5 (header-only) ---
#
# Pinned to a release tag, not a branch. FetchContent runs at `pip install`
# time, so a floating `main` would make every user's build -- and every wheel
# CI ships -- a different library. The pin is what makes a released wheel
# reproducible, and it is the thing to bump when tracking MTL5 upstream:
# mtl5-python's minor version follows the MTL5 tag named here.
#
# The pin is a floor, not a preference. The bindings need things from several
# releases, so the floor is the newest of them:
#   v5.9.0  -- mtl5_mixed_precision.cpp needs the two_norm<Accumulator, Result> /
#              frobenius_norm<Accumulator, Result> forms (v5.8.0 has no Result
#              parameter), and mtl5_complex.cpp needs the Hermitian
#              factorizations cholesky_h_factor / cholesky_h_solve /
#              ldlt_h_factor / ldlt_h_solve and CHOLESKY_NOT_HERMITIAN.
#   v5.9.1  -- mtl5_sparse_direct.cpp calls sparse_lu_refactor_in_place and
#              supernodal_lu_refactor_in_place (MTL5 #310). The value-returning
#              sparse_lu_refactor / supernodal_lu_refactor still exist and still
#              compile, so dropping below this floor would silently reintroduce
#              the copy the in-place forms were written to remove -- a 23%
#              regression on the refactor path, with no diagnostic.
#   v5.10.0 -- mtl5_module.cpp calls mtl::util::build_isa_list() (MTL5 #443),
#              which does not exist before this tag.
#   v5.11.0 -- mtl5_mixed_precision.cpp offers accumulator='i32', which is the
#              widening integer dot: int32 accumulation over 8- and 16-bit
#              operands, on vpmaddwd / vpdpbusd / SDOT. Two things arrive with
#              this tag and neither is optional. batch<int32_t> does not exist
#              before it, so the kernels are simply absent. And
#              detail/wrapping_arithmetic.hpp is new here: without it the
#              generic integer loops are UB on overflow rather than the
#              documented two's-complement wrap, and overflow is the NORMAL
#              regime for these operand widths, not an edge case.
#   v5.13.0 -- mtl5_sparse_direct.cpp selects the accumulator as the LEADING
#              template argument, sparse_lu_numeric<Acc>(A, sym) and likewise for
#              native_klu_factor / supernodal_lu_numeric / supernodal_ldlt_numeric
#              (MTL5 #542). Before this tag Accumulator was the trailing
#              parameter, so <Acc> alone would bind it as the VALUE type and fail
#              to compile; the two spellings are mutually exclusive.
#   v5.13.1 -- not v5.13.0. In 5.13.0, accumulator_traits::clear() reset with
#              Acc{} rather than zero, and Universal's lns{} is 1.0, so QR/LQ
#              over lns (lns16/lns32, test_universal_factorizations.py) were
#              wrong outright: Q orthogonality error 1.5 (MTL5 #544). It
#              compiles cleanly against 5.13.0, so only the floor stops it.
#   v5.18.0 -- accumulator_traits forwards to an accumulator's ADL-found
#              accumulator_* functions (MTL5 #581). Universal 5.7.0 defines
#              them for its quire, which is what makes quire<T> an accumulator
#              now that python/include/mtl/math/quire_accumulator.hpp is gone.
#              Against 5.17.0, mtl5_mixed_precision.cpp's accumulator='quire'
#              paths fail to compile.
#   v5.19.0 -- pc::ilut::adjoint_solve applies the real M^-H (MTL5 #599). Before
#              it, ilut's adjoint was M^-1, and mtl5_krylov.cpp lets bicg/qmr use
#              ilut on a non-symmetric A (#107). Against 5.18.x that compiles and
#              returns a wrong answer, so only the floor stops it.
#   v5.21.0 -- mm_read_dense sums duplicate coordinates, as mm_read and SciPy
#              do (MTL5 #653). Before it, the dense reader kept only the last
#              entry, so mtl5.io.mm_read_dense and mtl5.io.mm_read disagreed on
#              the same file; tests/test_io.py pins the sum.
#   v5.22.0 -- householder() reflects onto LAPACK dlarfg's sign (MTL5 #675), so
#              every |v(i)| <= 1 and the narrow formats' reflectors no longer
#              vanish. tests/test_universal_factorizations.py pins the new
#              tiers: against 5.21.x fp8, fixpnt8 and fixpnt16 return Q = I,
#              which compiles and runs, so only the floor stops it.
#   v5.24.0 -- TFQMR restores its u recurrence and judges convergence by the
#              true residual (MTL5 #731, issue 873): it converges unpreconditioned
#              and with a diagonal preconditioner on tests/test_krylov_dispatch.py's
#              non-symmetric system, where 5.23.x stagnated, so it joins that
#              test's weak-preconditioner grid. Matrix Market reading validates
#              its header and names the problem with a complex file ("a 'complex'
#              file needs a std::complex value type"); tests/test_io.py matches it.
#   v5.24.1 -- threshold pivoting prefers the diagonal of the permuted column,
#              row q[k], not row k (MTL5 #917, issue 916). Before it, splu,
#              supernodal_lu and klu ignored `threshold` under every ordering
#              but natural; it compiles and runs, so only the floor stops it.
#              tests/test_sparse_direct.py::TestThresholdPivoting pins it.
#   v5.25.0 -- mtl5_sparse_direct.cpp includes ordering/nested_dissection.hpp
#              (MTL5 #920, issue 919) for ordering="nd"; it does not exist in
#              5.24.x, so this floor is a compile-time one.
#   v5.26.0 -- mtl5_generators.cpp binds randsym_indefinite (MTL5 #970, issue
#              961), which 5.25.x does not have: a compile-time floor again.
#   v5.27.0 -- mtl5_sparse_direct.cpp calls sparse::util::csc_to_csr, the name
#              MTL5 #1007 (issue 1006) gave csc_to_crs. 5.26.x has only the old
#              name, and 5.27 keeps it as a [[deprecated]] forwarder, so this
#              floor is a compile-time one.
#
# The version argument to find_package is what applies that floor to the OTHER
# build path. A bare find_package(MTL5 QUIET) accepts *any* system-installed
# MTL5 and skips the FetchContent block entirely, so a developer with 5.7.x
# installed would silently build against it and get ~140 template errors deep
# inside norms.hpp instead of a version message. MTL5 ships its ConfigVersion
# with COMPATIBILITY SameMajorVersion, under which 5.27.0 rejects an installed
# 5.26.x or older and accepts 5.27.0 or any later 5.x -- exactly the floor we want. (It also
# rejects a 6.x install, which is correct: an MTL5 major bump is the manual
# intervention case in the version policy, not something to absorb silently.)
find_package(MTL5 5.27.0 QUIET)
if(NOT MTL5_FOUND)
    include(FetchContent)
    # Suppress MTL5's own tests, examples, and install targets
    set(MTL5_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(MTL5_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(MTL5_BUILD_REGRESSION_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        mtl5
        GIT_REPOSITORY https://github.com/stillwater-sc/mtl5.git
        GIT_TAG        v5.27.0
        GIT_SHALLOW    TRUE
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(mtl5)
endif()

# --- Universal number library (header-only) ---
# Provides cfloat<nbits,es>, posit<nbits,es>, and other custom number types.
# Pinned for the same reason as MTL5 above: this is fetched at `pip install`
# time, and the quire sizing it supplies backs the mixed-precision norms.
# Version-floored for the same reason too -- see the find_package note above.
# Universal also ships SameMajorVersion, so the floor has to name a 5.x for an
# installed Universal 5 to be accepted at all: with a 4.x floor every 5.x
# install is rejected and the pin below is always fetched.
#   v5.7.0 -- the quire's accumulator_* functions (universal#1699). Without them
#             quire<T> is not an MTL5 accumulator, and mtl5_mixed_precision.cpp's
#             accumulator='quire' paths fail to compile: the bridge header that
#             used to supply them is gone (mtl5#582).
#   v5.8.0 -- the accumulator_* protocol for native quire<float> and
#             quire<double> (universal#1703), which accumulator='quire' on
#             f32/f64 needs. Before it those two quires are not MTL5
#             accumulators.
#
# MTL5PY_UNIVERSAL_VERSION records which Universal the build used, found or
# fetched, for mtl5.build_info()["universal"]. Universal's headers carry no
# version macro, and its speed differs by release: the benchmark guard in
# tests/test_benchmark_regression.py picks its band from this.
set(MTL5PY_UNIVERSAL_TAG v5.18.0)
find_package(universal 5.8.0 QUIET)
if(universal_FOUND)
    # An install made from a git checkout can append a commit
    # (5.11.0.c75b4aca5); keep major.minor.patch.
    string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" MTL5PY_UNIVERSAL_VERSION "${universal_VERSION}")
    if(MTL5PY_UNIVERSAL_VERSION STREQUAL "")
        set(MTL5PY_UNIVERSAL_VERSION "unknown")
    endif()
else()
    string(REGEX REPLACE "^v" "" MTL5PY_UNIVERSAL_VERSION "${MTL5PY_UNIVERSAL_TAG}")
    include(FetchContent)
    set(BUILD_ALL_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_DEMONSTRATION OFF CACHE BOOL "" FORCE)
    set(BUILD_NUMBERS OFF CACHE BOOL "" FORCE)
    set(BUILD_NUMERICS OFF CACHE BOOL "" FORCE)
    set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_REGRESSION_SUITES OFF CACHE BOOL "" FORCE)
    set(BUILD_CMD_LINE_TOOLS OFF CACHE BOOL "" FORCE)
    set(BUILD_EDUCATION OFF CACHE BOOL "" FORCE)
    set(BUILD_APPLICATIONS OFF CACHE BOOL "" FORCE)
    set(BUILD_PLAYGROUND OFF CACHE BOOL "" FORCE)
    set(BUILD_VALIDATION_HW OFF CACHE BOOL "" FORCE)
    set(BUILD_C_API_LIB OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        universal
        GIT_REPOSITORY https://github.com/stillwater-sc/universal.git
        GIT_TAG        ${MTL5PY_UNIVERSAL_TAG}
        GIT_SHALLOW    TRUE
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(universal)
endif()

if(MTL5_ENABLE_PYTHON)
    add_subdirectory(python)
endif()

if(MTL5_BUILD_APPLICATIONS)
    add_subdirectory(applications)
endif()
