// mtl5-python -- Matrix Market I/O and spy visualization (MTL5 #125/#197/#252).
//
// Two things worth knowing before using these.
//
// 1. Unlike scipy.io.mmread, the *function* picks the container, not the file.
//    Both mm_read and mm_read_dense parse the banner and accept either
//    `coordinate` or `array` format; mm_read always gives you CSR and
//    mm_read_dense always gives you a dense matrix. So reading a dense .mtx
//    into CSR (or a sparse one into dense) is a deliberate call, not an error.
//
// 2. `.gz` paths are read transparently only when MTL5 is built with zlib,
//    which is off by default here. `mtl5.build_info()["zlib"]` reports it, and
//    without it a `.gz` path raises rather than silently mis-parsing.
//
// spy writes a PNG through MTL5's own from-scratch writer — no image library,
// no matplotlib. That matters for a headless run that wants a sparsity picture
// without pulling in a plotting stack.

#include "mtl5_types.hpp"

#include <nanobind/stl/string.h>

#include <mtl/io/matrix_market.hpp>
#include <mtl/io/spy.hpp>

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>

#ifndef _WIN32
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>

using namespace nb::literals;

namespace {

/// The OSError subclass Python's own open() raises for errno `err`
/// (FileNotFoundError, IsADirectoryError, PermissionError, ...), with errno,
/// strerror and filename set. Needs the GIL.
[[noreturn]] void raise_os_error(int err, const std::string& path) {
    errno = err;
    PyErr_SetFromErrnoWithFilename(PyExc_OSError, path.c_str());
    throw nb::python_error();
}

/// MTL5 throws std::runtime_error for a file it cannot open, which nanobind
/// maps to RuntimeError. A path that cannot be read is an OSError in Python
/// terms, so check first and raise what open() would: FileNotFoundError,
/// IsADirectoryError or PermissionError (#248; it was ValueError before).
/// The errno for a path that status() reports as not found: ENOTDIR when a
/// component of it is a file (f/child.mtx), as open() reports, else ENOENT.
int not_found_errno(const std::error_code& ec) {
    return ec == std::errc::not_a_directory ? ENOTDIR : ENOENT;
}

/// status() could not tell what the path is (file_type::none), for example
/// when a directory on it denies search permission: raise its error, as
/// open() would, rather than hand the path to MTL5's RuntimeError.
void raise_status_error(const std::error_code& ec, const std::string& path) {
    const auto cond = ec.default_error_condition();
    raise_os_error(cond.category() == std::generic_category() ? cond.value() : EACCES, path);
}

void require_readable(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto st = fs::status(path, ec);
    if (st.type() == fs::file_type::not_found) raise_os_error(not_found_errno(ec), path);
    if (st.type() == fs::file_type::directory) raise_os_error(EISDIR, path);
    if (st.type() == fs::file_type::none && ec) raise_status_error(ec, path);
    // Only a regular file is opened to check it. Opening a named pipe waits for
    // a writer, and a second open would consume the one MTL5's read needs; a
    // pipe or device goes straight to MTL5, as before. The open runs without
    // the GIL all the same, so a slow filesystem stalls no other thread.
    if (st.type() != fs::file_type::regular) {
#ifndef _WIN32
        // Not opened (see above), but an unreadable pipe or device is still
        // PermissionError rather than MTL5's RuntimeError: access() asks
        // without opening it.
        if (::access(path.c_str(), R_OK) != 0) raise_os_error(errno, path);
#endif
        return;
    }
    int err = 0;
    {
        nogil guard;
        errno = 0;
        if (std::FILE* f = std::fopen(path.c_str(), "rb"))
            std::fclose(f);
        else
            err = errno != 0 ? errno : EACCES;
    }
    if (err != 0) raise_os_error(err, path);
}

/// A missing output directory is FileNotFoundError and a parent that is a
/// file NotADirectoryError, as open(path, "w") gives (#248).
void require_writable_parent(const std::string& path) {
    namespace fs = std::filesystem;
    const auto parent = fs::path(path).parent_path();
    if (parent.empty()) return;
    std::error_code ec;
    const auto st = fs::status(parent, ec);
    if (st.type() == fs::file_type::not_found)
        raise_os_error(not_found_errno(ec), parent.string());
    if (st.type() == fs::file_type::none && ec) raise_status_error(ec, parent.string());
    if (st.type() != fs::file_type::directory && fs::exists(st))
        raise_os_error(ENOTDIR, parent.string());
}

/// The parent's checks, then the target's own: a directory is
/// IsADirectoryError and an existing file that cannot be opened for writing
/// PermissionError, as open(path, "w") gives. MTL5 raised a bare RuntimeError
/// for both (#299). An existing file is opened to append, which writes
/// nothing; a missing one is left for MTL5 to create.
void require_writable(const std::string& path) {
    namespace fs = std::filesystem;
    require_writable_parent(path);
    std::error_code ec;
    const auto st = fs::status(path, ec);
    if (st.type() == fs::file_type::directory) raise_os_error(EISDIR, path);
    if (st.type() != fs::file_type::regular) return;
    int err = 0;
    {
        nogil guard;
        errno = 0;
        if (std::FILE* f = std::fopen(path.c_str(), "ab"))
            std::fclose(f);
        else
            err = errno != 0 ? errno : EACCES;
    }
    if (err != 0) raise_os_error(err, path);
}

/// MTL5 writes the comment after a single "% ", so a line break in it began a
/// line without the "%" that marks a comment, and mm_read then took that line
/// for the size line (#248). Each line of the comment gets its own "% ".
std::string comment_lines(const std::string& comment) {
    std::string out;
    out.reserve(comment.size());
    for (std::size_t i = 0; i < comment.size(); ++i) {
        const char c = comment[i];
        if (c == '\r' || c == '\n') {
            if (c == '\r' && i + 1 < comment.size() && comment[i + 1] == '\n') ++i;
            out += "\n% ";
        } else {
            out += c;
        }
    }
    return out;
}

// The spy functions refuse a matrix holding inf or NaN (#319, the user's
// decision). An infinite entry made spy_magnitude's colour scale inf/inf =
// NaN, and MTL5's colormap then cast NaN to int: undefined behaviour, a
// segfault in practice. spy and spy_density only place entries, but the same
// rule holds for every spy function, so one matrix gets one answer.
template <typename T>
void require_finite(const mtl::mat::dense2D<T>& A, const char* fn) {
    for (std::size_t i = 0; i < A.num_rows(); ++i)
        for (std::size_t j = 0; j < A.num_cols(); ++j)
            if (!std::isfinite(A(i, j)))
                throw nb::value_error((std::string(fn) + ": A has a non-finite entry at (" +
                                       std::to_string(i) + ", " + std::to_string(j) +
                                       "); the spy functions need finite values").c_str());
}

template <typename T>
void require_finite(const mtl::mat::compressed2D<T>& A, const char* fn) {
    const auto& starts = A.ref_major();
    const auto& cols = A.ref_minor();
    const auto& vals = A.ref_data();
    for (std::size_t i = 0; i + 1 < starts.size(); ++i)
        for (auto k = starts[i]; k < starts[i + 1]; ++k)
            if (!std::isfinite(vals[k]))
                throw nb::value_error((std::string(fn) + ": A has a non-finite entry at (" +
                                       std::to_string(i) + ", " + std::to_string(cols[k]) +
                                       "); the spy functions need finite values").c_str());
}

template <typename T>
void register_io_for(nb::module_& io) {
    using MV   = MatrixView<T>;
    using SMat = mtl::mat::compressed2D<T>;

    io.def("mm_write", [](const std::string& path, const MV& A,
                          const std::string& comment) {
        require_writable(path);
        const std::string c = comment_lines(comment);
        nogil guard;
        mtl::io::mm_write(path, A.mat, c);
    }, "path"_a, "A"_a, "comment"_a = "",
       "Write a dense matrix in Matrix Market `array` format");

    io.def("mm_write_sparse", [](const std::string& path, const SMat& A,
                                 const std::string& comment) {
        require_writable(path);
        const std::string c = comment_lines(comment);
        nogil guard;
        mtl::io::mm_write_sparse(path, A, c);
    }, "path"_a, "A"_a, "comment"_a = "",
       "Write a sparse matrix in Matrix Market `coordinate` format");

    // -- spy: dense and sparse overloads for each element type ---------------
    auto opts = [](std::size_t max_pixels, bool log_scale) {
        if (max_pixels == 0)
            throw nb::value_error("max_pixels must be >= 1");
        mtl::io::spy_options o;
        o.max_pixels = max_pixels;
        o.log_scale = log_scale;
        return o;
    };

    io.def("spy", [opts](const MV& A, const std::string& path, std::size_t max_pixels) {
        require_writable(path);
        auto o = opts(max_pixels, false);
        require_finite(A.mat, "spy");
        nogil guard;
        mtl::io::spy(A.mat, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024,
       "Binary non-zero pattern as a grayscale PNG (MATLAB `spy`)");

    io.def("spy", [opts](const SMat& A, const std::string& path, std::size_t max_pixels) {
        require_writable(path);
        auto o = opts(max_pixels, false);
        require_finite(A, "spy");
        nogil guard;
        mtl::io::spy(A, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024);

    io.def("spy_magnitude", [opts](const MV& A, const std::string& path,
                                   std::size_t max_pixels, bool log_scale) {
        require_writable(path);
        auto o = opts(max_pixels, log_scale);
        require_finite(A.mat, "spy_magnitude");
        nogil guard;
        mtl::io::spy_magnitude(A.mat, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024, "log_scale"_a = false,
       "Colour each non-zero by |value| — shows where the mass is, not just "
       "where the pattern is");

    io.def("spy_magnitude", [opts](const SMat& A, const std::string& path,
                                   std::size_t max_pixels, bool log_scale) {
        require_writable(path);
        auto o = opts(max_pixels, log_scale);
        require_finite(A, "spy_magnitude");
        nogil guard;
        mtl::io::spy_magnitude(A, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024, "log_scale"_a = false);

    io.def("spy_density", [opts](const MV& A, const std::string& path,
                                 std::size_t max_pixels, bool log_scale) {
        require_writable(path);
        auto o = opts(max_pixels, log_scale);
        require_finite(A.mat, "spy_density");
        nogil guard;
        mtl::io::spy_density(A.mat, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024, "log_scale"_a = false,
       "Colour each pixel by how many non-zeros fell into it — the useful view "
       "once the matrix is larger than the image");

    io.def("spy_density", [opts](const SMat& A, const std::string& path,
                                 std::size_t max_pixels, bool log_scale) {
        require_writable(path);
        auto o = opts(max_pixels, log_scale);
        require_finite(A, "spy_density");
        nogil guard;
        mtl::io::spy_density(A, path, o);
    }, "A"_a, "path"_a, "max_pixels"_a = 1024, "log_scale"_a = false);
}

}  // namespace

// ===========================================================================
void register_io(nb::module_& m) {
    nb::module_ io = m.def_submodule(
        "io", "Matrix Market read/write and PNG sparsity visualization");

    // Readers are float64 only: Matrix Market carries no precision information
    // beyond real/integer, so a narrower element type would be a silent choice
    // on the caller's behalf. Use mtl5.convert() afterwards to say so out loud.
    io.def("mm_read", [](const std::string& path) {
        require_readable(path);
        nogil guard;
        return mtl::io::mm_read<double>(path);
    }, "path"_a,
       "Read a Matrix Market file into a sparse (CSR) matrix. Accepts both "
       "`coordinate` and `array` files — unlike scipy, the function chooses the "
       "container, not the file.");

    io.def("mm_read_dense", [](const std::string& path) {
        require_readable(path);
        mtl::mat::dense2D<double> A;
        {
            nogil guard;
            A = mtl::io::mm_read_dense<double>(path);
        }
        return MatrixView<double>(std::move(A));
    }, "path"_a,
       "Read a Matrix Market file into a dense matrix. Accepts both "
       "`coordinate` and `array` files.");

    register_io_for<float>(io);
    register_io_for<double>(io);
}
