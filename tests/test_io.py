"""Matrix Market I/O and spy PNG output.

The round trips are checked for exact equality, not closeness: Matrix Market is
a text format written at 17 significant digits, so a float64 value must come
back bit-identical. Anything less means the writer is losing precision.
"""

from __future__ import annotations

import gzip
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

import mtl5

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_header(path):
    """(width, height, channels) from a PNG's IHDR."""
    data = path.read_bytes()
    assert data[:8] == PNG_SIGNATURE, "not a PNG"
    width, height = struct.unpack(">II", data[16:24])
    colour_type = data[25]
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour_type]
    return width, height, channels


class TestMatrixMarketRoundTrip:
    def test_dense_round_trip_is_exact(self, tmp_path):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((7, 5))
        path = tmp_path / "dense.mtx"
        mtl5.io.mm_write(path, mtl5.matrix(A), "test")
        back = mtl5.io.mm_read_dense(path).to_numpy()
        np.testing.assert_array_equal(back, A)

    def test_sparse_round_trip_is_exact(self, tmp_path):
        pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        L = mtl5.generators.laplacian_2d(6, 6)
        path = tmp_path / "sparse.mtx"
        mtl5.io.mm_write_sparse(path, L, "laplacian")
        back = mtl5.io.mm_read(path)
        assert back.shape == L.shape
        assert back.nnz == L.nnz
        np.testing.assert_array_equal(ms.to_scipy(back).toarray(), ms.to_scipy(L).toarray())

    def test_banner_names_the_format(self, tmp_path):
        dense_path = tmp_path / "d.mtx"
        mtl5.io.mm_write(dense_path, np.eye(3), "")
        assert "array" in dense_path.read_text().splitlines()[0]

        sparse_path = tmp_path / "s.mtx"
        mtl5.io.mm_write_sparse(sparse_path, mtl5.generators.laplacian_1d(4), "")
        assert "coordinate" in sparse_path.read_text().splitlines()[0]

    def test_comment_is_written(self, tmp_path):
        path = tmp_path / "c.mtx"
        mtl5.io.mm_write(path, np.eye(2), "hello from the test")
        assert "hello from the test" in path.read_text()

    @pytest.mark.parametrize("writer", ["dense", "sparse"])
    def test_a_multi_line_comment_reads_back(self, tmp_path, writer):
        # #248: MTL5 put one "% " before the whole comment, so its second line
        # had no "%" and mm_read took it for the size line.
        path = tmp_path / "c.mtx"
        comment = "line1\nline2\r\nline3\rline4\n"
        if writer == "dense":
            mtl5.io.mm_write(path, np.eye(2), comment)
        else:
            mtl5.io.mm_write_sparse(path, mtl5.generators.laplacian_1d(2), comment)
        # MTL5 writes in text mode, so Windows ends every line, the banner too,
        # with \r\n. Only those pairs are folded: a lone \r between comments
        # would be a defect, and splitlines() would hide it.
        lines = path.read_bytes().replace(b"\r\n", b"\n").decode().split("\n")
        assert lines[1:6] == ["% line1", "% line2", "% line3", "% line4", "% "]
        assert mtl5.io.mm_read_dense(path).to_numpy().shape == (2, 2)

    def test_float32_sparse_round_trip(self, tmp_path):
        # Written at float32's 9 digits, which read back to the same float32.
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        S = sp.random(6, 5, density=0.5, random_state=1, format="csr", dtype=np.float32)
        path = tmp_path / "s32.mtx"
        mtl5.io.mm_write_sparse(path, ms.from_scipy(S), "")
        back = ms.to_scipy(mtl5.io.mm_read(path)).toarray()
        np.testing.assert_array_equal(back.astype(np.float32), S.toarray())


class TestInputLayouts:
    """mm_write and spy only read A: any layout NumPy hands them is written as
    the matrix it represents, and the caller's array is left as it was."""

    A = np.arange(1.0, 13.0).reshape(3, 4)

    @staticmethod
    def layout(name):
        a = TestInputLayouts.A
        if name == "read-only":
            a = a.copy()
            a.flags.writeable = False
        elif name == "fortran":
            a = np.asfortranarray(a)
        else:  # every other column of a 3x8 buffer
            buf = np.zeros((3, 8))
            buf[:, ::2] = a
            a = buf[:, ::2]
        return a

    @pytest.mark.parametrize("name", ["read-only", "fortran", "non-contiguous"])
    def test_mm_write_and_spy_take_any_layout(self, tmp_path, name):
        a = self.layout(name)
        before, flags = a.copy(), (a.flags.writeable, a.flags.f_contiguous, a.flags.c_contiguous)
        mtl5.io.mm_write(tmp_path / "a.mtx", a)
        mtl5.io.spy(a, tmp_path / "a.png")
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(tmp_path / "a.mtx").to_numpy(), self.A)
        assert png_header(tmp_path / "a.png")[:2] == (4, 3)
        np.testing.assert_array_equal(a, before)
        assert (a.flags.writeable, a.flags.f_contiguous, a.flags.c_contiguous) == flags

    @pytest.mark.parametrize("shape", [(0, 3), (0, 0)])
    def test_an_empty_matrix_is_written_but_not_drawn(self, tmp_path, shape):
        a = np.zeros(shape)
        mtl5.io.mm_write(tmp_path / "e.mtx", a)
        assert (tmp_path / "e.mtx").read_text().splitlines()[1] == f"{shape[0]} {shape[1]}"
        assert mtl5.io.mm_read_dense(tmp_path / "e.mtx").to_numpy().size == 0
        with pytest.raises(RuntimeError, match="zero dimension"):
            mtl5.io.spy(a, tmp_path / "e.png")


class TestContainerNotFormat:
    """Unlike scipy.io.mmread, the *function* picks the container. Both readers
    accept both file formats, so this is a documented capability rather than an
    accident — pin it."""

    def test_array_file_can_be_read_into_csr(self, tmp_path):
        pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        A = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
        path = tmp_path / "a.mtx"
        mtl5.io.mm_write(path, A, "")
        csr = mtl5.io.mm_read(path)
        assert csr.shape == (2, 3)
        # Structural nonzeros only — the explicit zeros are dropped.
        assert csr.nnz == 3
        np.testing.assert_array_equal(ms.to_scipy(csr).toarray(), A)

    def test_coordinate_file_can_be_read_into_dense(self, tmp_path):
        pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        L = mtl5.generators.laplacian_1d(5)
        path = tmp_path / "c.mtx"
        mtl5.io.mm_write_sparse(path, L, "")
        dense = mtl5.io.mm_read_dense(path).to_numpy()
        np.testing.assert_array_equal(dense, ms.to_scipy(L).toarray())


class TestNumpyCoercion:
    def test_accepts_numpy_arrays(self, tmp_path):
        A = np.arange(6.0).reshape(2, 3)
        mtl5.io.mm_write(tmp_path / "n.mtx", A)
        mtl5.io.spy(A, tmp_path / "n.png")
        assert (tmp_path / "n.png").exists()

    def test_accepts_float32(self, tmp_path):
        A = np.eye(4, dtype=np.float32)
        mtl5.io.mm_write(tmp_path / "f.mtx", A)
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(tmp_path / "f.mtx").to_numpy(), A)

    def test_rejects_other_dtypes(self, tmp_path):
        with pytest.raises(TypeError, match="float32 or float64"):
            mtl5.io.spy(np.eye(3, dtype=np.int64), tmp_path / "x.png")


class TestErrors:
    """A path that cannot be opened raises what open() would, an OSError with
    errno and filename set. It was ValueError before #248."""

    @pytest.mark.parametrize("reader", ["mm_read", "mm_read_dense"])
    def test_missing_file(self, tmp_path, reader):
        path = tmp_path / "absent.mtx"
        with pytest.raises(FileNotFoundError) as err:
            getattr(mtl5.io, reader)(path)
        assert err.value.filename == str(path)
        assert not isinstance(err.value, ValueError)

    def test_directory_instead_of_file(self, tmp_path):
        # Checked before opening, so the same on Windows, whose open() would
        # say PermissionError.
        with pytest.raises(IsADirectoryError):
            mtl5.io.mm_read_dense(tmp_path)

    @pytest.mark.skipif(
        sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="chmod 0 does not stop root, nor reading on Windows",
    )
    def test_unreadable_file(self, tmp_path):
        # It fell through to MTL5's RuntimeError before #248.
        path = tmp_path / "u.mtx"
        mtl5.io.mm_write(path, np.eye(2))
        path.chmod(0)
        try:
            with pytest.raises(PermissionError):
                mtl5.io.mm_read(path)
        finally:
            path.chmod(0o600)

    @pytest.mark.skipif(
        sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="chmod 0 does not stop root, nor reading on Windows",
    )
    def test_a_directory_on_the_path_that_denies_search(self, tmp_path):
        # status() fails with EACCES and reports file_type::none; that went to
        # MTL5's RuntimeError instead of PermissionError (CodeRabbit).
        locked = tmp_path / "locked"
        locked.mkdir()
        mtl5.io.mm_write(locked / "a.mtx", np.eye(2))
        locked.chmod(0)
        try:
            with pytest.raises(PermissionError):
                mtl5.io.mm_read(locked / "a.mtx")
            with pytest.raises(PermissionError):
                mtl5.io.mm_write(locked / "sub" / "b.mtx", np.eye(2))
        finally:
            locked.chmod(0o700)

    @pytest.mark.skipif(
        not hasattr(os, "mkfifo") or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs named pipes, and chmod 0 does not stop root",
    )
    def test_an_unreadable_named_pipe(self, tmp_path):
        # A pipe is not opened to check it, so it reached MTL5's RuntimeError
        # (CodeRabbit); access() asks without opening, so this cannot block.
        fifo = tmp_path / "p.mtx"
        os.mkfifo(fifo, 0o000)
        with pytest.raises(PermissionError):
            mtl5.io.mm_read(fifo)

    @pytest.mark.parametrize("writer", ["mm_write", "spy"])
    def test_missing_output_directory(self, tmp_path, writer):
        target = tmp_path / "nope" / "x.out"
        with pytest.raises(FileNotFoundError) as err:
            if writer == "mm_write":
                mtl5.io.mm_write(target, np.eye(2))
            else:
                mtl5.io.spy(np.eye(2), target)
        assert err.value.filename == str(tmp_path / "nope")

    def test_output_directory_is_a_file(self, tmp_path):
        (tmp_path / "f").write_text("")
        with pytest.raises(NotADirectoryError):
            mtl5.io.mm_write(tmp_path / "f" / "x.mtx", np.eye(2))

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows reports a missing path")
    def test_a_file_inside_the_path_is_not_a_directory(self, tmp_path):
        # status() says not_found with ENOTDIR for f/child: it was mapped to
        # FileNotFoundError, where open() gives NotADirectoryError (CodeRabbit).
        (tmp_path / "f").write_text("")
        with pytest.raises(NotADirectoryError):
            mtl5.io.mm_read(tmp_path / "f" / "child.mtx")
        with pytest.raises(NotADirectoryError):
            mtl5.io.mm_write(tmp_path / "f" / "sub" / "child.mtx", np.eye(2))

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_named_pipe_with_an_in_process_writer(self, tmp_path):
        # Opening a pipe for reading waits for a writer. The check opened it
        # with the GIL held, so a writer thread in the same process could never
        # run: a deadlock (CodeRabbit). Run in a child, so a hang is a timeout.
        fifo = tmp_path / "p.mtx"
        os.mkfifo(fifo)
        script = (
            "import sys, threading, time, mtl5\n"
            "def w():\n"
            "    time.sleep(0.5)  # so the reader is waiting in open() first\n"
            "    with open(sys.argv[1], 'w') as f:\n"
            "        f.write('%%MatrixMarket matrix array real general\\n1 1\\n7\\n')\n"
            "threading.Thread(target=w).start()\n"
            "print(mtl5.io.mm_read_dense(sys.argv[1]).to_numpy()[0, 0])\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", script, str(fifo)],
            capture_output=True,
            text=True,
            timeout=30,
            # Not the repository root, whose source mtl5/ would shadow the
            # installed package (zlib-test CI).
            cwd=tmp_path,
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "7.0"

    # Files that open but do not parse are RuntimeError, naming the problem.
    MALFORMED = {
        "empty": ("", "empty file"),
        "truncated": ("2 2 3\n1 1 1.0\n2 2 2.0\n", "unexpected EOF"),
        "zero index": ("2 2 1\n0 1 1.0\n", "index out of range"),
        "index past the end": ("2 2 1\n3 1 1.0\n", "index out of range"),
        "bad size line": ("2 x 1\n1 1 1.0\n", "malformed dimension line"),
        "non-numeric value": ("2 2 1\n1 1 abc\n", "malformed coordinate entry"),
        "extra entries": ("2 2 1\n1 1 1.0\n1 2 3.0\n", "more data"),
    }

    @pytest.mark.parametrize("name", sorted(MALFORMED))
    @pytest.mark.parametrize("reader", ["mm_read", "mm_read_dense"])
    def test_malformed_file(self, tmp_path, name, reader):
        body, message = self.MALFORMED[name]
        if name != "empty":
            body = "%%MatrixMarket matrix coordinate real general\n" + body
        path = tmp_path / "m.mtx"
        path.write_text(body)
        with pytest.raises(RuntimeError, match=message):
            getattr(mtl5.io, reader)(path)

    def test_pattern_and_real_hermitian_files_are_refused(self, tmp_path):
        # MTL5 reads no `pattern` field (SciPy does), and `hermitian` needs
        # the complex field by the Matrix Market spec. Refused, not mis-read.
        path = tmp_path / "p.mtx"
        path.write_text("%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 1\n")
        with pytest.raises(RuntimeError, match="pattern"):
            mtl5.io.mm_read(path)
        path.write_text("%%MatrixMarket matrix coordinate real hermitian\n2 2 1\n1 1 1.0\n")
        with pytest.raises(RuntimeError, match="hermitian"):
            mtl5.io.mm_read(path)

    def test_malformed_banner(self, tmp_path):
        path = tmp_path / "bad.mtx"
        path.write_text("%%MatrixMarket matrix nonsense real general\n1 1 1\n1 1 1.0\n")
        with pytest.raises(RuntimeError, match="unrecognized"):
            mtl5.io.mm_read(path)

    def test_unsupported_field(self, tmp_path):
        """Complex Matrix Market files must be refused, not mis-parsed."""
        path = tmp_path / "cx.mtx"
        path.write_text("%%MatrixMarket matrix coordinate complex general\n1 1 1\n1 1 1.0 0.0\n")
        # MTL5 5.24.0 names the problem: "a 'complex' file needs a std::complex
        # value type" (its Matrix Market header validation).
        with pytest.raises(RuntimeError, match="complex"):
            mtl5.io.mm_read(path)

    def test_zero_max_pixels(self, tmp_path):
        with pytest.raises(ValueError, match="max_pixels"):
            mtl5.io.spy(np.eye(4), tmp_path / "z.png", max_pixels=0)


class TestSymmetryAndFields:
    """Files with a symmetry or a non-real field, each against SciPy's reading
    of the same bytes."""

    CASES = {
        "integer": (
            "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 3\n2 1 -4\n",
            [[3.0, 0.0], [-4.0, 0.0]],
        ),
        "skew-symmetric": (
            "%%MatrixMarket matrix coordinate real skew-symmetric\n3 3 2\n2 1 5.0\n3 2 -1.5\n",
            [[0.0, -5.0, 0.0], [5.0, 0.0, 1.5], [0.0, -1.5, 0.0]],
        ),
        "array symmetric": (
            "%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n",
            [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]],
        ),
        "array skew-symmetric": (
            "%%MatrixMarket matrix array real skew-symmetric\n3 3\n1\n2\n3\n",
            [[0.0, -1.0, -2.0], [1.0, 0.0, -3.0], [2.0, 3.0, 0.0]],
        ),
    }

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_both_readers_agree_with_scipy(self, tmp_path, name):
        pytest.importorskip("scipy.sparse")
        import scipy.io
        import scipy.sparse

        import mtl5.sparse as ms

        body, expected = self.CASES[name]
        path = tmp_path / "f.mtx"
        path.write_text(body)
        ref = scipy.io.mmread(path)
        ref = ref.toarray() if scipy.sparse.issparse(ref) else np.asarray(ref)
        np.testing.assert_array_equal(ref, expected)
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(path).to_numpy(), expected)
        np.testing.assert_array_equal(ms.to_scipy(mtl5.io.mm_read(path)).toarray(), expected)


class TestSpy:
    def test_dense_density_is_rgb(self, tmp_path):
        path = tmp_path / "d.png"
        mtl5.io.spy_density(np.eye(5), path)
        assert png_header(path) == (5, 5, 3)

    def test_writes_a_valid_grayscale_png(self, tmp_path):
        path = tmp_path / "p.png"
        mtl5.io.spy(mtl5.generators.laplacian_2d(8, 8), path)
        width, height, channels = png_header(path)
        assert (width, height) == (64, 64)
        assert channels == 1, "spy is a binary pattern, so grayscale"

    def test_magnitude_and_density_are_rgb(self, tmp_path):
        L = mtl5.generators.laplacian_2d(8, 8)
        for name, fn in (("m", mtl5.io.spy_magnitude), ("d", mtl5.io.spy_density)):
            path = tmp_path / f"{name}.png"
            fn(L, path)
            assert png_header(path)[2] == 3, f"{name} should be colour"

    def test_max_pixels_downsamples(self, tmp_path):
        L = mtl5.generators.laplacian_2d(20, 20)  # 400x400
        path = tmp_path / "small.png"
        mtl5.io.spy_density(L, path, max_pixels=64)
        width, height, _ = png_header(path)
        assert max(width, height) <= 64

    def test_dense_input(self, tmp_path):
        rng = np.random.default_rng(1)
        A = np.tril(rng.standard_normal((30, 30)))
        path = tmp_path / "dense.png"
        mtl5.io.spy_magnitude(A, path, log_scale=True)
        assert png_header(path)[:2] == (30, 30)

    def test_png_is_uncompressed(self, tmp_path):
        """MTL5's writer emits DEFLATE stored blocks so it needs no image
        library. Size is therefore ~w*h*channels — documented in mtl5/io.py
        because it surprises people on a large matrix."""
        path = tmp_path / "u.png"
        mtl5.io.spy(mtl5.generators.laplacian_2d(10, 10), path)
        width, height, channels = png_header(path)
        raw = height * (1 + width * channels)  # +1 filter byte per scanline
        assert path.stat().st_size == pytest.approx(raw, rel=0.02)

    @pytest.mark.parametrize("fn", ["spy", "spy_magnitude", "spy_density"])
    @pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
    @pytest.mark.parametrize("form", ["dense", "sparse", "float32"])
    @pytest.mark.parametrize("log_scale", [False, True])
    def test_a_non_finite_entry_is_refused(self, tmp_path, fn, value, form, log_scale):
        """An infinite entry made spy_magnitude's colour scale NaN, and MTL5
        cast it to an int: a segfault (#319). Every spy function refuses inf
        and NaN now (the user's decision). Run in a subprocess, so a crash
        fails this test rather than the test run."""
        if fn == "spy" and log_scale:
            pytest.skip("spy has no log scale")
        if form == "sparse":
            pytest.importorskip("scipy.sparse")
        make = {
            "dense": "A = np.array([[{v}, 1.0], [0.0, 1.0]])",
            "float32": "A = np.array([[{v}, 1.0], [0.0, 1.0]], np.float32)",
            "sparse": "A = sp.csr_matrix(np.array([[1.0, 0.0], [{v}, 1.0]]))",
        }[form].format(v=f"float('{value}')")
        extra = ", log_scale=True" if log_scale else ""
        imports = "import numpy as np, mtl5" + (", scipy.sparse as sp" if form == "sparse" else "")
        code = (
            f"{imports}\n"
            f"{make}\n"
            "try:\n"
            f"    mtl5.io.{fn}(A, {str(tmp_path / 'x.png')!r}{extra})\n"
            "except ValueError as e:\n"
            "    print('refused:', e)\n"
        )
        # From tmp_path: at the repository root `python -c` imports the source
        # mtl5/, which has no compiled _core (a non-editable install).
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
        )
        assert r.returncode == 0, (r.returncode, r.stderr)
        where = "(1, 0)" if form == "sparse" else "(0, 0)"
        assert f"refused: {fn}: A has a non-finite entry at {where}" in r.stdout, r.stdout

    def test_finite_extremes_are_drawn(self, tmp_path):
        """The refusal is for inf and NaN only: the largest double and a
        subnormal are drawn, on both scales."""
        A = np.array([[np.finfo(np.float64).max, 5e-324], [0.0, -1.0]])
        for log_scale in (False, True):
            path = tmp_path / f"e{log_scale}.png"
            mtl5.io.spy_magnitude(A, path, log_scale=log_scale)
            assert png_header(path)[:2] == (2, 2)


class TestGzip:
    """Transparent `.gz` reading is compiled in only with MTL5_WITH_ZLIB, which
    is off by default. Both branches are asserted, and CI runs a lane with it
    on — otherwise the enabled path would have no coverage at all.
    """

    @staticmethod
    def _fixtures(tmp_path):
        """A Matrix Market file and a gzip of the same bytes."""
        plain = tmp_path / "m.mtx"
        mtl5.io.mm_write_sparse(plain, mtl5.generators.laplacian_2d(6, 6), "gz fixture")
        gz = tmp_path / "m.mtx.gz"
        with open(plain, "rb") as src, gzip.open(gz, "wb") as dst:
            shutil.copyfileobj(src, dst)
        return plain, gz

    @pytest.mark.skipif(not mtl5.build_info()["zlib"], reason="built without zlib")
    def test_gz_matches_the_uncompressed_file(self, tmp_path):
        pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        plain, gz = self._fixtures(tmp_path)
        assert gz.stat().st_size < plain.stat().st_size, "fixture is not actually compressed"
        np.testing.assert_array_equal(
            ms.to_scipy(mtl5.io.mm_read(gz)).toarray(),
            ms.to_scipy(mtl5.io.mm_read(plain)).toarray(),
        )

    @pytest.mark.skipif(not mtl5.build_info()["zlib"], reason="built without zlib")
    def test_gz_works_for_the_dense_reader_too(self, tmp_path):
        plain, gz = self._fixtures(tmp_path)
        np.testing.assert_array_equal(
            mtl5.io.mm_read_dense(gz).to_numpy(),
            mtl5.io.mm_read_dense(plain).to_numpy(),
        )

    @pytest.mark.skipif(mtl5.build_info()["zlib"], reason="built with zlib")
    def test_gz_raises_a_clear_error_without_zlib(self, tmp_path):
        """It must refuse, not read the compressed bytes as text."""
        _, gz = self._fixtures(tmp_path)
        with pytest.raises(RuntimeError):
            mtl5.io.mm_read(gz)


class TestBuildInfo:
    def test_zlib_flag_is_reported(self):
        """`.gz` support depends on it, so it has to be queryable."""
        assert isinstance(mtl5.build_info()["zlib"], bool)


class TestDuplicateEntries:
    """Duplicate coordinates sum, in the dense reader as in the sparse one and SciPy.

    mm_read_dense kept only the last value before MTL5 5.21.0 (mtl5#653).
    """

    CASES = {
        "general": (
            "%%MatrixMarket matrix coordinate real general\n"
            "3 3 4\n1 1 2.0\n1 1 3.0\n3 2 1.5\n2 3 4.0\n",
            [[5.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 1.5, 0.0]],
        ),
        "symmetric": (
            "%%MatrixMarket matrix coordinate real symmetric\n"
            "3 3 4\n2 1 2.0\n2 1 3.0\n3 3 1.0\n3 3 6.0\n",
            [[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 7.0]],
        ),
        "cancelling": (
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 3\n3 1 4.0\n3 1 -4.0\n2 2 1.0\n",
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ),
    }

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_dense_and_sparse_readers_sum_duplicates(self, tmp_path, name):
        pytest.importorskip("scipy.sparse")
        import scipy.io

        import mtl5.sparse as ms

        body, expected = self.CASES[name]
        path = tmp_path / f"{name}.mtx"
        path.write_text(body)
        expected = np.array(expected)
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(path).to_numpy(), expected)
        np.testing.assert_array_equal(ms.to_scipy(mtl5.io.mm_read(path)).toarray(), expected)
        np.testing.assert_array_equal(scipy.io.mmread(path).toarray(), expected)


# --- #299 --------------------------------------------------------------------


class TestWriteErrors:
    """The writers checked only the parent directory, and MTL5 raised a bare
    RuntimeError for the target itself."""

    @pytest.mark.parametrize(
        "write",
        [
            lambda p: mtl5.io.mm_write(p, np.eye(2)),
            lambda p: mtl5.io.spy(np.eye(2), p),
            lambda p: mtl5.io.spy_magnitude(np.eye(2), p),
            lambda p: mtl5.io.spy_density(np.eye(2), p),
        ],
        ids=["mm_write", "spy", "spy_magnitude", "spy_density"],
    )
    def test_to_a_directory(self, tmp_path, write):
        with pytest.raises(IsADirectoryError):
            write(tmp_path)

    @pytest.mark.skipif(
        sys.platform == "win32", reason="chmod does not make a file read-only for an admin"
    )
    def test_to_a_read_only_file(self, tmp_path):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("root can write a read-only file")
        p = tmp_path / "ro.mtx"
        p.write_text("unchanged")
        p.chmod(0o444)
        with pytest.raises(PermissionError):
            mtl5.io.mm_write(p, np.eye(2))
        assert p.read_text() == "unchanged"

    def test_an_existing_writable_file_is_replaced(self, tmp_path):
        p = tmp_path / "w.mtx"
        p.write_text("old")
        mtl5.io.mm_write(p, np.eye(2))
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(p).to_numpy(), np.eye(2))


class TestInputForms:
    @pytest.mark.parametrize("dt", [">f8", ">f4", "<f8"])
    def test_either_byte_order(self, tmp_path, dt):
        """'>f8' is float64 by name but matched no binding (TypeError)."""
        A = np.array([[1.5, -2.25], [0.0, 3.0]], dtype=dt)
        mtl5.io.mm_write(tmp_path / "b.mtx", A)
        mtl5.io.spy(A, tmp_path / "b.png")
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(tmp_path / "b.mtx").to_numpy(), A)

    def test_float32_round_trip_keeps_float32_values(self, tmp_path):
        """np.eye cannot show a precision loss; these entries are not exact in
        float32, and must come back as the same float32 values."""
        A = np.array([[0.1, 1 / 3], [2 / 3, 1e-7]], dtype=np.float32)
        mtl5.io.mm_write(tmp_path / "f.mtx", A)
        back = mtl5.io.mm_read_dense(tmp_path / "f.mtx").to_numpy()
        np.testing.assert_array_equal(back.astype(np.float32), A)

    def test_float64_round_trip_is_exact(self, tmp_path):
        A = np.array([[0.1, 1 / 3], [np.pi, 1e-300]])
        mtl5.io.mm_write(tmp_path / "d.mtx", A)
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(tmp_path / "d.mtx").to_numpy(), A)

    @pytest.mark.parametrize("dt", [np.float64, np.float32])
    def test_non_finite_and_edge_values_round_trip(self, tmp_path, dt):
        """inf, -inf, NaN, -0.0 and the smallest subnormal come back as written
        (#319): the reader takes them through from_chars, which no test
        reached."""
        tiny = np.finfo(dt).smallest_subnormal
        A = np.array([[np.inf, -np.inf], [np.nan, -0.0], [tiny, 1.0]], dtype=dt)
        mtl5.io.mm_write(tmp_path / "e.mtx", A)
        back = mtl5.io.mm_read_dense(tmp_path / "e.mtx").to_numpy().astype(dt)
        np.testing.assert_array_equal(back, A)  # NaN equals NaN here
        assert np.signbit(back[1, 1]) and back[2, 0] == tiny

    def test_non_finite_values_round_trip_sparse(self, tmp_path):
        sp = pytest.importorskip("scipy.sparse")
        S = sp.csr_matrix(np.array([[np.inf, 0.0], [5e-324, np.nan]]))
        mtl5.io.mm_write_sparse(tmp_path / "s.mtx", S)
        back = mtl5.sparse.to_scipy(mtl5.io.mm_read(tmp_path / "s.mtx")).toarray()
        np.testing.assert_array_equal(back, S.toarray())

    def test_mm_write_sparse_takes_scipy(self, tmp_path):
        sp = pytest.importorskip("scipy.sparse")
        S = sp.random(6, 5, density=0.4, format="csr", random_state=1)
        mtl5.io.mm_write_sparse(tmp_path / "s.mtx", S)
        back = mtl5.sparse.to_scipy(mtl5.io.mm_read(tmp_path / "s.mtx"))
        assert abs(back - S).max() == 0

    @pytest.mark.parametrize("fn", ["spy", "spy_magnitude", "spy_density"])
    @pytest.mark.parametrize("dt", [np.float32, np.float64])
    def test_spy_takes_scipy_and_float32(self, tmp_path, fn, dt):
        sp = pytest.importorskip("scipy.sparse")
        S = sp.random(8, 8, density=0.3, format="csr", random_state=2, dtype=dt)
        getattr(mtl5.io, fn)(S, tmp_path / "s.png")
        getattr(mtl5.io, fn)(S.toarray(), tmp_path / "d.png")
        getattr(mtl5.io, fn)(mtl5.sparse.from_scipy(S), tmp_path / "m.png")
        for name in ("s.png", "d.png", "m.png"):
            assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_mm_write_refuses_scipy_with_the_way_to_write_it(self, tmp_path):
        sp = pytest.importorskip("scipy.sparse")
        with pytest.raises(TypeError, match="mm_write_sparse"):
            mtl5.io.mm_write(tmp_path / "x.mtx", sp.eye(3, format="csr"))


class TestNonAsciiPaths:
    """On Windows MTL5 opens a path as a narrow string, in the ANSI code page;
    mtl5.io goes through an ASCII-named temporary file there. The Windows path
    is also exercised here on every platform by pretending to be Windows."""

    NAME = "matrice-\u00fc\u00df-\u03bb"

    @pytest.fixture(params=["native", "as-windows"])
    def platform(self, request, monkeypatch):
        if request.param == "as-windows":
            monkeypatch.setattr(mtl5.io.sys, "platform", "win32")
        return request.param

    def test_dense_round_trip(self, tmp_path, platform):
        p = tmp_path / f"{self.NAME}.mtx"
        A = np.array([[1.0, 2.0], [3.0, 4.5]])
        mtl5.io.mm_write(p, A, comment="\u00fcber")
        assert p.exists()
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(p).to_numpy(), A)
        assert mtl5.sparse.to_scipy(mtl5.io.mm_read(p)).toarray().tolist() == A.tolist()

    def test_sparse_and_png(self, tmp_path, platform):
        S = mtl5.sparse.from_scipy(pytest.importorskip("scipy.sparse").eye(4, format="csr"))
        mtl5.io.mm_write_sparse(tmp_path / f"{self.NAME}.mtx", S)
        mtl5.io.spy(S, tmp_path / f"{self.NAME}.png")
        assert (tmp_path / f"{self.NAME}.png").read_bytes()[:4] == b"\x89PNG"

    def test_a_gz_file(self, tmp_path, platform):
        if not mtl5.build_info().get("zlib"):
            pytest.skip("built without zlib")
        plain = tmp_path / "plain.mtx"
        mtl5.io.mm_write(plain, np.eye(2))
        gz = tmp_path / f"{self.NAME}.mtx.gz"
        gz.write_bytes(gzip.compress(plain.read_bytes()))
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(gz).to_numpy(), np.eye(2))

    def test_a_non_ascii_suffix(self, tmp_path, platform, monkeypatch):
        """The staged name is fixed ASCII: 'm.\u03bb.mtx' must not be staged
        as 'in.\u03bb.mtx' (local CodeRabbit review). Linux opens either, so
        the paths that reach MTL5 are recorded and checked."""
        seen = []
        real = mtl5.io._io

        class Recording:
            def __getattr__(self, name):
                fn = getattr(real, name)

                def call(*args):
                    seen.extend(a for a in args if isinstance(a, str))
                    return fn(*args)

                return call

        monkeypatch.setattr(mtl5.io, "_io", Recording())
        for name in ("m.\u03bb.mtx", "m.\u03bb", "\u03bb"):
            p = tmp_path / name
            mtl5.io.mm_write(p, np.eye(2))
            np.testing.assert_array_equal(mtl5.io.mm_read_dense(p).to_numpy(), np.eye(2))
        paths = [a for a in seen if a]  # the comment argument is ""
        assert len(paths) == 6
        if platform == "as-windows":
            assert all(p.isascii() for p in paths), paths

    @pytest.mark.parametrize("fn", ["mm_write", "spy", "spy_magnitude", "spy_density"])
    def test_a_non_ascii_directory_target(self, tmp_path, platform, fn, monkeypatch):
        """Under staging, MTL5 sees only the staged name, so the directory
        check runs before it (CodeRabbit on #304). On Windows, copyfile onto
        a directory raises PermissionError, which the pretend-Windows run
        reproduces."""
        d = tmp_path / f"{self.NAME}-dir"
        d.mkdir()
        if platform == "as-windows":
            real = mtl5.io.shutil.copyfile

            def windows_copyfile(src, dst):
                if os.path.isdir(dst):
                    raise PermissionError(13, "Permission denied", str(dst))
                return real(src, dst)

            monkeypatch.setattr(mtl5.io.shutil, "copyfile", windows_copyfile)
        with pytest.raises(IsADirectoryError):
            getattr(mtl5.io, fn)(np.eye(2), d) if fn != "mm_write" else mtl5.io.mm_write(
                d, np.eye(2)
            )

    def test_errors_are_open_s(self, tmp_path, platform):
        with pytest.raises(FileNotFoundError):
            mtl5.io.mm_read(tmp_path / f"{self.NAME}.mtx")
        with pytest.raises(FileNotFoundError):
            mtl5.io.mm_write(tmp_path / "missing" / f"{self.NAME}.mtx", np.eye(2))


class TestStagingDirectory:
    """On Windows the temporary directory can itself be non-ASCII (a user
    name such as C:\\Users\\\u03bb); the staging directory must not be."""

    @pytest.fixture
    def as_windows(self, monkeypatch, tmp_path):
        if not str(tmp_path).isascii():
            pytest.skip("pytest's temporary root is not ASCII")
        monkeypatch.setattr(mtl5.io.sys, "platform", "win32")
        bad = tmp_path / "temp-\u03bb"
        bad.mkdir()
        monkeypatch.setattr(mtl5.io.tempfile, "gettempdir", lambda: str(bad))
        monkeypatch.setattr(mtl5.io, "_short_path", lambda p: None)
        return tmp_path

    def test_a_short_path_is_used(self, as_windows, monkeypatch):
        short = as_windows / "short"
        short.mkdir()
        monkeypatch.setattr(mtl5.io, "_short_path", lambda p: str(short))
        used = []
        real = mtl5.io.tempfile.TemporaryDirectory
        monkeypatch.setattr(
            mtl5.io.tempfile,
            "TemporaryDirectory",
            lambda dir=None: used.append(dir) or real(dir=dir),
        )
        p = as_windows / "\u00fc.mtx"
        mtl5.io.mm_write(p, np.eye(2))
        np.testing.assert_array_equal(mtl5.io.mm_read_dense(p).to_numpy(), np.eye(2))
        assert used == [str(short), str(short)]

    def test_a_shared_directory_is_not_used(self, as_windows, monkeypatch):
        """%PUBLIC% is ASCII and writable, but other accounts can read it."""
        public = as_windows / "public"
        public.mkdir()
        monkeypatch.setenv("PUBLIC", str(public))
        with pytest.raises(OSError, match="set TEMP"):
            mtl5.io.mm_write(as_windows / "\u00fc.mtx", np.eye(2))

    def test_no_ascii_directory(self, as_windows, monkeypatch):
        with pytest.raises(OSError, match="set TEMP"):
            mtl5.io.mm_write(as_windows / "\u00fc.mtx", np.eye(2))


class TestSparseSubclass:
    def test_a_partly_imported_scipy_sparse_is_not_touched(self, monkeypatch, tmp_path):
        """sys.modules holds a module before its import finishes; one with no
        issparse yet must not raise for an MTL5 matrix (local CodeRabbit review)."""
        import types

        monkeypatch.setitem(sys.modules, "scipy.sparse", types.ModuleType("scipy.sparse"))
        mtl5.io.spy(mtl5.matrix(np.eye(2)), tmp_path / "p.png")  # an ndarray returns earlier
        assert (tmp_path / "p.png").exists()

    def test_a_subclass_of_a_scipy_matrix(self, tmp_path):
        """A subclass is defined outside scipy.sparse; it was passed through
        to the binding unconverted (local CodeRabbit review)."""
        sp = pytest.importorskip("scipy.sparse")

        class Mine(sp.csr_matrix):
            pass

        S = Mine(sp.eye(3, format="csr"))
        mtl5.io.mm_write_sparse(tmp_path / "s.mtx", S)
        mtl5.io.spy(S, tmp_path / "s.png")
        assert (
            mtl5.sparse.to_scipy(mtl5.io.mm_read(tmp_path / "s.mtx")).toarray().tolist()
            == np.eye(3).tolist()
        )


class TestSparseByteOrder:
    def test_big_endian_scipy_data(self, tmp_path):
        """'>f8' CSR data matched no binding (CodeRabbit on #304); the
        caller's matrix keeps its byte order."""
        sp = pytest.importorskip("scipy.sparse")
        S = sp.random(5, 5, density=0.4, format="csr", random_state=3)
        S.data = S.data.astype(">f8")
        for fn in ("spy", "spy_magnitude", "spy_density"):
            getattr(mtl5.io, fn)(S, tmp_path / f"{fn}.png")
        mtl5.io.mm_write_sparse(tmp_path / "s.mtx", S)
        assert S.data.dtype == np.dtype(">f8")
        back = mtl5.sparse.to_scipy(mtl5.io.mm_read(tmp_path / "s.mtx"))
        assert abs(back - S.astype(np.float64)).max() == 0
        assert mtl5.sparse.from_scipy(S).dtype == "f64"
