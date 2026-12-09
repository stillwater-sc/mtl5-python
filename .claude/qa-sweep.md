# QA sweep config for mtl5-python

Read by the `/qa-sweep` skill and the `qa-reviewer` agent, which are synced
from [stillwater-sc/claude-plugins](https://github.com/stillwater-sc/claude-plugins/tree/main/plugins/qa-sweep).
This file is mtl5-python's own; edit it here.

## Repository

`stillwater-sc/mtl5-python`

## Project

mtl5-python is a nanobind extension module (`mtl5._core`) over MTL5, the C++20
header-only linear algebra library, plus pure-Python packages on top of it:
zero-copy NumPy/PyTorch/JAX interop, 26 element types (IEEE, complex, integer,
and Universal's posit, cfloat, fixpnt, lns, takum and float cascades), dense
and sparse factorizations and solvers, Krylov and multigrid, a benchmark
analysis package (`mtl5.bench`) and example notebooks. `CLAUDE.md` describes
the layout, the element types and which entry points cover which of them;
judge the findings against it.

## Build and test

At most `-j4`, passed to the extension build with `-C build.tool-args=-j4`.
The build happens in pip's temporary directory; nothing is written to the
checkout except `__pycache__`.

```bash
pip install ".[dev,notebooks,bench]" -C build.tool-args=-j4
pip install ruff==0.16.1
ruff check .
ruff format --check .
pytest
```

The install mirrors CI's `build-and-test` job. It takes 5-8 minutes, so run
it in the background. CI pins ruff 0.16.1: other versions format the Python
inside Markdown differently, so an unpinned ruff reports false lint findings.

`tests/test_notebooks.py` executes the notebooks and is the slowest file. The
`perf` marker selects timing guards that assert ratios within one run; they
are meant to hold on a shared runner, so a `perf` failure is a finding too.

## Docs-only paths

`docs/`, and Markdown files and images outside `.claude/`. The notebooks
under `notebooks/` are not docs-only: the tests execute them and the
documentation site publishes them.

## Areas

| # | Area | Sources | Test selection |
|---|---|---|---|
| 0 | Dense types, operations and factorizations | `python/src/`: `mtl5_module.cpp`, `mtl5_dense_ops.cpp`, `mtl5_dense_factor.cpp`, `mtl5_complex.cpp`, `mtl5_views.cpp`, `mtl5_ndarray.cpp`; `mtl5/__init__.py`, `mtl5/_array_protocol.py` | `tests/test_dense_*.py tests/test_matrix.py tests/test_vector.py tests/test_views.py tests/test_ndarray.py tests/test_complex.py tests/test_linalg.py tests/test_lu_factors.py tests/test_read_only.py tests/test_array_protocol.py tests/test_import.py tests/test_runtime_config.py` |
| 1 | Sparse formats and direct solvers | `python/src/`: `mtl5_sparse_formats.cpp`, `mtl5_sparse_direct.cpp`, `mtl5_sparse_refine.hpp`; `mtl5/sparse/` | `tests/test_sparse*.py tests/test_sklearn_interop.py` |
| 2 | Iterative solvers, multigrid, mixed precision | `python/src/`: `mtl5_krylov.cpp`, `mtl5_multigrid.cpp`, `mtl5_mixed_precision.cpp` | `tests/test_iterative_solvers.py tests/test_krylov_*.py tests/test_multigrid.py tests/test_mixed_precision.py` |
| 3 | Element types and Universal interop | `python/src/`: `mtl5_types.hpp`, `mtl5_accurate.cpp`; `mtl5/_universal_interop.py`, `mtl5/pandas_ext.py` | `tests/test_universal*.py tests/test_extended_number_types.py tests/test_pandas_ext.py tests/test_accurate_sum_dot.py` |
| 4 | Benchmark analysis | `mtl5/bench/`, `benchmarks/*.py` | `tests/test_bench_*.py tests/test_benchmark*.py` |
| 5 | Properties, generators, plots, I/O, tensors | `python/src/`: `mtl5_generators.cpp`, `mtl5_io.cpp`, `mtl5_tensor.cpp`; `mtl5/properties.py`, `mtl5/plot.py`, `mtl5/io.py`, `mtl5/tensor.py` | `tests/test_properties.py tests/test_generators.py tests/test_plot.py tests/test_io.py tests/test_tensor.py` |
| 6 | Notebooks and examples | `notebooks/*.ipynb`, `notebooks/examples/`, `applications/*.py` | `tests/test_notebooks.py tests/test_examples_index.py tests/test_applications.py` |

Run an area's tests with `pytest <selection>`. Every file under `tests/` is
in exactly one area.

## Sanitizers

none. An ASan build of a Python extension needs the sanitizer runtime
preloaded into the interpreter, which the pre-approved commands can't do.
MTL5's own sweep runs ASan and UBSan over the C++ these bindings call.

## Review focus

- **Zero-copy at the boundary:** where `CLAUDE.md` promises zero-copy (the
  native types), a silent copy or cast for some dtype, stride or memory
  order; a returned view that outlives its owner; a view that writes into the
  caller's array when it should not. `mtl5.matrix` refusing a column-major
  array instead of copying it is a recorded decision, not a bug.
- **Element-type coverage:** a function documented for a set of element
  types that is missing one, or accepts one it computes wrongly. The coverage
  differences in `CLAUDE.md` are intended: integer types are left out of
  `dtypes()`/`convert()` on purpose, `fp8` and `cfloat32` are not in the
  `universal_dtypes` interop, and only `posit16` is a pandas dtype.
- **Universal types:** round trips through `universal_dtypes` that are not
  bit-exact; `fp8` taken as OCP e5m2 (it is `cfloat<8,2>`); a conversion
  through `double` where the type has more precision (the cascades).
- **Errors:** a C++ failure (a singular matrix, a shape mismatch, a solver
  that did not converge) that reaches Python as a crash, a wrong exception
  type, or a silent result.
- **`mtl5.bench`:** ingest or analysis that pairs runs from different
  sweeps, commits or machines, or drops rows without saying so.
- **Notebooks:** code that needs `universal_dtypes` (CI's notebook job does
  not install it); prose whose numbers no longer match the cells.
- **Docstrings:** a `|x|` in a docstring is an RST substitution and breaks the
  `-W` Sphinx build.
- **Tests:** a bound function, overload or element type that no test under
  `tests/` reaches; an `importorskip` or `skipif` that hides a test on every
  platform CI runs.
