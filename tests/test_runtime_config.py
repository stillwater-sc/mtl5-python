"""Build introspection, backend reporting, threading, and GIL-release behaviour.

The threading tests run in fresh subprocesses on purpose: MTL5 sizes its thread
pool once, on first use, so anything that has already run a kernel in this
interpreter has fixed the pool and would make the assertions order-dependent.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading

import numpy as np
import pytest

import mtl5

# Point the child at the SAME mtl5 this process imported, rather than at the
# repo root. Under `pip install .` the repo root holds a source `mtl5/` package
# with no compiled `_core`, so running the child there shadows the installed
# package and every subprocess test dies on ModuleNotFoundError. Resolving the
# parent of `mtl5.__file__` works for both layouts: an installed package and an
# in-place build.
MTL5_IMPORT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(mtl5.__file__)))


def run_fresh(code: str, env_extra: dict[str, str] | None = None):
    """Execute `code` in a clean interpreter that has never touched MTL5."""
    env = dict(os.environ)
    env.pop("MTL5_NUM_THREADS", None)
    existing = env.get("PYTHONPATH")
    if existing:
        env["PYTHONPATH"] = MTL5_IMPORT_ROOT + os.pathsep + existing
    else:
        env["PYTHONPATH"] = MTL5_IMPORT_ROOT
    if env_extra:
        env.update(env_extra)
    # A neutral cwd, so the source tree can never shadow the resolved package.
    with tempfile.TemporaryDirectory() as neutral_cwd:
        return subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=neutral_cwd,
            env=env,
            timeout=120,
        )


class TestBuildInfo:
    def test_keys_and_types(self):
        info = mtl5.build_info()
        assert isinstance(info, dict)
        for key in ["blas", "lapack", "native_fast_gemm", "highway_simd", "kpu"]:
            assert key in info, f"build_info() missing '{key}'"
            assert isinstance(info[key], bool)

    def test_kpu_not_built(self):
        # No KPU hardware support exists yet; if this ever flips, the backend
        # dispatch tests below need revisiting.
        assert mtl5.build_info()["kpu"] is False

    def test_agrees_with_backend_list(self):
        info = mtl5.build_info()
        backends = mtl5.backends()
        assert ("blas" in backends) == info["blas"]
        assert ("native" in backends) == info["native_fast_gemm"]
        assert "reference" in backends, "reference is always the fallback"

    def test_universal_version_is_reported(self):
        # The Universal release the build used: "unknown", or major.minor.patch.
        v = mtl5.build_info()["universal"]
        assert v == "unknown" or re.fullmatch(r"\d+\.\d+\.\d+", v), v

    def test_build_isa_is_reported(self):
        isa = mtl5.build_info()["build_isa"]
        assert isinstance(isa, str) and isa, "build_isa must never be empty"
        # "baseline" is the honest answer on an ISA with no recognised flags;
        # anything else is a space-separated feature list.
        assert isa == "baseline" or all(tok.isalnum() for tok in isa.split())


class TestSystemInfo:
    def test_keys_and_types(self):
        si = mtl5.system_info()
        assert isinstance(si, dict)
        for key in [
            "cpu_brand",
            "cpu_vendor",
            "cpu_arch",
            "cpu_simd",
            "os_name",
            "os_version",
            "compiler",
            "compiler_version",
            "build_type",
        ]:
            assert key in si, f"system_info() missing '{key}'"
            assert isinstance(si[key], str)
        assert isinstance(si["cpu_logical_cores"], int)
        assert isinstance(si["cpp_standard"], int)

    def test_reports_this_build(self):
        si = mtl5.system_info()
        assert si["cpu_logical_cores"] >= 1
        assert si["cpp_standard"] >= 202002, "the bindings require C++20"
        assert si["build_type"] in {"Release", "Debug"}
        assert si["compiler"] in {"GCC", "Clang", "Apple Clang", "MSVC"}

    def test_build_isa_is_a_subset_of_cpu_simd(self):
        """The binary cannot use an ISA the machine does not have.

        The two are different facts and the gap is the point: `cpu_simd` is what
        the machine supports, `build_isa` is what this binary was compiled to
        use. Our wheels build with MTL5_NATIVE_ARCH=OFF, so on any modern x86
        box build_isa is a PROPER subset -- SSE2 against SSE2/AVX/AVX2/FMA. The
        reverse containment would mean we emitted instructions the CPU cannot
        run, which is a crash, not a slowdown.
        """
        isa = mtl5.build_info()["build_isa"]
        if isa == "baseline":
            pytest.skip("no recognised ISA flags on this target")
        simd = set(mtl5.system_info()["cpu_simd"].split())
        if not simd:
            pytest.skip("no SIMD features reported (non-x86)")
        assert set(isa.split()) <= simd, (
            f"build_isa {isa!r} is not supported by cpu_simd {sorted(simd)}"
        )


class TestBackendReporting:
    def test_get_backend_is_first_in_dispatch_order(self):
        assert mtl5.get_backend() == mtl5.backends()[0]

    def test_get_backend_is_a_real_backend(self):
        assert mtl5.get_backend() in {"kpu", "blas", "native", "reference"}

    def test_set_backend_accepts_compiled_in(self):
        for name in mtl5.backends():
            mtl5.set_backend(name)  # must not raise

    def test_set_backend_accepts_cpu_alias(self):
        mtl5.set_backend("cpu")

    def test_set_backend_unknown(self):
        with pytest.raises(RuntimeError, match="Unknown backend"):
            mtl5.set_backend("nonexistent")

    def test_set_backend_rejects_uncompiled(self):
        """A backend that is not in this build must fail loudly, not no-op."""
        missing = [b for b in ("blas", "kpu") if b not in mtl5.backends()]
        if not missing:
            pytest.skip("every candidate backend is compiled into this build")
        with pytest.raises(RuntimeError, match="not available in this build"):
            mtl5.set_backend(missing[0])


class TestThreading:
    def test_get_num_threads_positive(self):
        assert mtl5.get_num_threads() >= 1

    def test_default_is_serial(self):
        r = run_fresh("import mtl5; print(mtl5.get_num_threads())")
        assert r.returncode == 0, r.stderr
        assert int(r.stdout.strip()) == 1, "MTL5 must stay serial by default"

    def test_env_var_honoured(self):
        if os.cpu_count() is None or os.cpu_count() < 2:
            pytest.skip("needs >= 2 logical cores")
        r = run_fresh(
            "import mtl5; print(mtl5.get_num_threads())",
            env_extra={"MTL5_NUM_THREADS": "2"},
        )
        assert r.returncode == 0, r.stderr
        assert int(r.stdout.strip()) == 2

    def test_set_before_first_use(self):
        if os.cpu_count() is None or os.cpu_count() < 2:
            pytest.skip("needs >= 2 logical cores")
        r = run_fresh("import mtl5;n = mtl5.set_num_threads(2);print(n, mtl5.get_num_threads())")
        assert r.returncode == 0, r.stderr
        assert r.stdout.split() == ["2", "2"]

    def test_clamped_to_hardware_concurrency(self):
        r = run_fresh("import os, mtl5;print(mtl5.set_num_threads(10_000), os.cpu_count())")
        assert r.returncode == 0, r.stderr
        got, cpus = (int(x) for x in r.stdout.split())
        assert got == cpus

    def test_rejects_zero(self):
        r = run_fresh(
            "import mtl5\n"
            "try:\n"
            "    mtl5.set_num_threads(0)\n"
            "except ValueError:\n"
            "    print('rejected')\n"
        )
        assert r.stdout.strip() == "rejected", r.stderr

    def test_too_late_raises_instead_of_silently_ignoring(self):
        """The pool is sized once; asking to resize it must be an error."""
        if os.cpu_count() is None or os.cpu_count() < 2:
            pytest.skip("needs >= 2 logical cores")
        r = run_fresh(
            "import numpy as np, mtl5\n"
            "mtl5.norm(np.ones(4))          # materializes the pool at size 1\n"
            "try:\n"
            "    mtl5.set_num_threads(2)\n"
            "except RuntimeError as e:\n"
            "    print('raised' if 'already sized' in str(e) else 'wrong-message')\n"
            "else:\n"
            "    print('silently-ignored')\n"
        )
        assert r.stdout.strip() == "raised", (r.stdout, r.stderr)


class TestGilRelease:
    """The kernels must not hold the interpreter for their whole duration."""

    def _progress_during(self, work) -> int:
        started = threading.Event()
        done = threading.Event()
        error = []

        def worker():
            started.set()
            try:
                work()
            except Exception as exc:  # pragma: no cover - surfaced via assert
                error.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=worker)
        t.start()
        assert started.wait(30), "worker never started"
        spins = 0
        while not done.is_set() and spins < 50_000_000:
            spins += 1
        t.join(120)
        assert not error, error
        return spins

    def test_matmul_releases_gil(self):
        n = 600
        rng = np.random.default_rng(0)
        A = rng.standard_normal((n, n))

        spins = self._progress_during(lambda: [mtl5.matmul(A, A) for _ in range(3)])
        # Holding the GIL for the whole call would leave the main thread at ~0.
        assert spins > 1000, f"main thread made almost no progress ({spins} spins)"

    @pytest.mark.parametrize("shape", [(2_000_000,), (2000, 1000)], ids=["vector", "matrix"])
    def test_universal_to_numpy_releases_gil(self, shape):
        """DenseVector.to_numpy decodes element by element (about 1.8 s for 1e7
        posit32), and held the GIL for it while DenseMatrix.to_numpy did not
        (#291). spins > 1000 cannot tell the two apart (the interpreter's
        switch interval gives a GIL-held call about 1% of the main thread), so
        compare the main thread's rate with its rate beside a sleeping worker:
        about 0.01 with the GIL held, about 1 without."""
        import time

        # The matrix's snapshot path (#294) was untested (#312).
        v = mtl5.convert(np.random.default_rng(2).random(shape), "posit32")

        def rate(work):
            t0 = time.perf_counter()
            spins = self._progress_during(work)
            return spins / (time.perf_counter() - t0)

        free = rate(lambda: time.sleep(0.3))
        busy = rate(lambda: [v.to_numpy() for _ in range(2)])
        assert busy > 0.2 * free, f"main thread ran at {busy / free:.3f} of its free rate"

    @pytest.mark.parametrize("dtype", ["qd_cascade", "posit32"])
    def test_universal_lu_releases_gil(self, dtype):
        """The Universal lu held the GIL for the whole factorization, where the
        native lu and solve released it; mtl5.properties factors with it in
        quad-double since #320 (CodeRabbit review, #323). Rates as above."""
        import time

        n = 160 if dtype == "qd_cascade" else 120
        rng = np.random.default_rng(3)
        A = mtl5.convert(rng.standard_normal((n, n)) + n * np.eye(n), dtype)

        def rate(work):
            t0 = time.perf_counter()
            spins = self._progress_during(work)
            return spins / (time.perf_counter() - t0)

        free = rate(lambda: time.sleep(0.3))
        busy = rate(lambda: [mtl5.lu(A) for _ in range(2)])
        assert busy > 0.2 * free, f"main thread ran at {busy / free:.3f} of its free rate"

    def test_solve_releases_gil(self):
        n = 400
        rng = np.random.default_rng(1)
        A = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)

        spins = self._progress_during(lambda: [mtl5.solve(A, b) for _ in range(5)])
        assert spins > 1000, f"main thread made almost no progress ({spins} spins)"
