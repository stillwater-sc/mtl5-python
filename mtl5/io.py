"""Matrix Market I/O and PNG sparsity visualization.

Two behaviours differ from what a SciPy user will expect, so they are stated
here rather than left to be discovered:

**The function picks the container, not the file.** `scipy.io.mmread` returns an
ndarray for an `array` file and a COO matrix for a `coordinate` one. Here
`mm_read` always gives you CSR and `mm_read_dense` always gives you dense, and
both accept either file format. Reading a dense `.mtx` into CSR is a deliberate
call, not an error.

**The PNGs are uncompressed.** MTL5 writes them with a from-scratch encoder that
emits DEFLATE *stored* blocks, which is what lets `spy` work with no image
library and no plotting stack in the process. The cost is that file size is
essentially `width * height * channels`. Measured, at the default
`max_pixels=1024`:

  * `spy` is one-channel grayscale      — about 1.0 MB
  * `spy_magnitude` / `spy_density` are RGB — about 3.1 MB

Run the output through any PNG optimizer if the size matters.

A path that cannot be read raises what `open()` would: `FileNotFoundError`,
`IsADirectoryError` or `PermissionError`, all `OSError`. So does a write: into
a missing directory, to a directory, or to a file that cannot be written. A
file that opens but does not parse raises `RuntimeError`.

The writers take NumPy float32/float64 arrays of either byte order, and
`mm_write_sparse` and the `spy` functions take SciPy sparse matrices.

On Windows, MTL5 opens a path as a narrow string, in the ANSI code page, so a
path with other characters is read or written through a temporary file with
an ASCII name.

`.gz` inputs are read transparently only when MTL5 was built with zlib; check
`mtl5.build_info()["zlib"]`. Without it, a `.gz` path raises rather than
silently mis-parsing.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import sys
import tempfile

import numpy as np

from mtl5._core import io as _io
from mtl5._core import matrix as _matrix
from mtl5._core import matrix_copy as _matrix_copy


def _narrow_safe(path) -> bool:
    """Whether MTL5 can open path as a narrow string: always off Windows, and
    on Windows when it is ASCII (#299)."""
    return sys.platform != "win32" or str(path).isascii()


def _short_path(path: str) -> str | None:
    """path's 8.3 short form on Windows, which is ASCII where 8.3 names are on."""
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
    except (AttributeError, OSError):
        return None
    return buf.value if n else None


def _ascii_tmpdir() -> str:
    """A writable directory with an ASCII path to stage files in: the user's
    temporary directory, or its 8.3 short form, which is ASCII where 8.3 names
    are on. The temporary directory itself can be non-ASCII, under a user name
    such as C:\\Users\\λ. No shared directory is used: the staged file holds
    the whole matrix, and must stay private to the user."""
    tmp = tempfile.gettempdir()
    for cand in (tmp, _short_path(tmp)):
        if cand and cand.isascii() and os.path.isdir(cand) and os.access(cand, os.W_OK):
            return cand
    raise OSError(
        "mtl5.io: this path is not ASCII, and MTL5 opens paths in the ANSI code page "
        f"on Windows. No writable ASCII directory was found to stage it in (the "
        f"temporary directory is {tmp!r}): set TEMP to one."
    )


def _staged_name(prefix: str, path: str) -> str:
    """A fixed ASCII file name; only .gz is kept, since MTL5 reads (and may
    write) a .gz file through zlib. The rest of path's suffix may be
    non-ASCII."""
    return prefix + (".mtx.gz" if path.lower().endswith(".gz") else ".mtx")


@contextlib.contextmanager
def _readable(path):
    """path, or on Windows a temporary ASCII-named copy of it."""
    path = os.fspath(path)
    if _narrow_safe(path):
        yield str(path)
        return
    with tempfile.TemporaryDirectory(dir=_ascii_tmpdir()) as tmp:
        # copyfile raises open()'s OSError for a missing, unreadable or
        # directory path.
        name = os.path.join(tmp, _staged_name("in", str(path)))
        shutil.copyfile(path, name)
        yield name


@contextlib.contextmanager
def _writable(path):
    """path, or on Windows a temporary ASCII name whose file is then copied to
    path, which raises open()'s OSError for one that cannot be written."""
    path = os.fspath(path)
    if _narrow_safe(path):
        yield str(path)
        return
    # Checked before staging: MTL5 sees only the staged name, and copyfile
    # onto a directory raises PermissionError on Windows, not open()'s
    # IsADirectoryError (CodeRabbit on #304).
    if os.path.isdir(path):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    with tempfile.TemporaryDirectory(dir=_ascii_tmpdir()) as tmp:
        name = os.path.join(tmp, _staged_name("out", str(path)))
        yield name
        shutil.copyfile(name, path)


def mm_read(path):
    """Read a Matrix Market file into a sparse (CSR) matrix.

    Accepts both `coordinate` and `array` files — the function chooses the
    container, not the file. Values are read as float64.
    """
    with _readable(path) as p:
        return _io.mm_read(p)


def mm_read_dense(path):
    """Read a Matrix Market file into a dense matrix.

    Accepts both `coordinate` and `array` files. Values are read as float64.
    """
    with _readable(path) as p:
        return _io.mm_read_dense(p)


def _is_scipy_sparse(A) -> bool:
    """scipy.sparse.issparse, subclasses included; without importing SciPy,
    since nothing can be a SciPy matrix before scipy.sparse is imported."""
    # getattr: the module is in sys.modules before its import finishes, so
    # another thread may be importing it.
    issparse = getattr(sys.modules.get("scipy.sparse"), "issparse", None)
    return issparse is not None and issparse(A)


def _coerce(A, sparse_ok: bool = True):
    """Accept a NumPy float32/float64 array, or a SciPy sparse matrix, wherever
    an MTL5 matrix is wanted."""
    if isinstance(A, np.ndarray):
        if A.dtype.name not in ("float32", "float64"):
            raise TypeError(
                f"NumPy arrays must be float32 or float64, got {A.dtype.name}. "
                "For another number system, convert first: mtl5.convert(a, 'posit32')."
            )
        # A big-endian array (">f8") is float64 by name but matches no binding,
        # so it is converted to native byte order (#299).
        if not A.dtype.isnative:
            A = A.astype(A.dtype.newbyteorder("="))
        A = np.ascontiguousarray(A)
        # Everything here only reads A, so a read-only array is copied rather
        # than refused by the zero-copy view (#116).
        return _matrix(A) if A.flags.writeable else _matrix_copy(A)
    if _is_scipy_sparse(A):
        if not sparse_ok:
            raise TypeError(
                "mm_write writes a dense matrix; for a SciPy sparse one, use "
                "mm_write_sparse, or A.toarray() for the dense format."
            )
        from mtl5.sparse import from_scipy

        return from_scipy(A)
    return A


def mm_write(path, A, comment: str = ""):
    """Write a dense matrix in Matrix Market `array` format.

    `comment` may span lines: each line is written as its own `%` comment.
    """
    A = _coerce(A, sparse_ok=False)
    with _writable(path) as p:
        return _io.mm_write(p, A, comment)


def mm_write_sparse(path, A, comment: str = ""):
    """Write a sparse matrix in Matrix Market `coordinate` format.

    A is an MTL5 sparse matrix or a SciPy sparse one. `comment` may span lines:
    each line is written as its own `%` comment.
    """
    A = _coerce(A)
    with _writable(path) as p:
        return _io.mm_write_sparse(p, A, comment)


def spy(A, path, max_pixels: int = 1024):
    """Binary non-zero pattern as a grayscale PNG (MATLAB `spy`)."""
    A = _coerce(A)
    with _writable(path) as p:
        return _io.spy(A, p, max_pixels)


def spy_magnitude(A, path, max_pixels: int = 1024, log_scale: bool = False):
    """Colour each non-zero by `|value|` — where the mass is, not just the pattern."""
    A = _coerce(A)
    with _writable(path) as p:
        return _io.spy_magnitude(A, p, max_pixels, log_scale)


def spy_density(A, path, max_pixels: int = 1024, log_scale: bool = False):
    """Colour each pixel by how many non-zeros landed in it.

    The useful view once the matrix is bigger than the image, where `spy` would
    saturate every pixel to black regardless of how many entries it covers.
    """
    A = _coerce(A)
    with _writable(path) as p:
        return _io.spy_density(A, p, max_pixels, log_scale)


__all__ = [
    "mm_read",
    "mm_read_dense",
    "mm_write",
    "mm_write_sparse",
    "spy",
    "spy_density",
    "spy_magnitude",
]
