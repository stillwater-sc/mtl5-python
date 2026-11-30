# User guide

The guides are executed when the site is built, so their numbers come from the
current release. Some are pages of this site, and some are Jupyter notebooks
from the repository's `notebooks/` directory. To run a notebook yourself,
`pip install -e ".[notebooks]"` and open it with `jupyter lab notebooks/`.

```{toctree}
:maxdepth: 1
:caption: Sparse direct solvers

direct-solvers
../notebooks/sparse_direct_orderings
how-orderings-work
spd-example
mixed-precision
diagnostics
scipy-interop
```

The test-matrix notebooks start with
[the generator catalog](../notebooks/generators.ipynb). Each of the seven that
follow takes one property those generators control and plots what it does to a
computation:

- [conditioning](../notebooks/conditioning.ipynb): the digits a solve keeps;
- [spectra and inertia](../notebooks/spectra_inertia.ipynb): the eigenvalues
  and their signs;
- [non-normality](../notebooks/nonnormality.ipynb): when the eigenvalues
  mislead;
- [stability](../notebooks/stability.ipynb): whether the factorization or the
  problem loses the accuracy;
- [convergence](../notebooks/convergence.ipynb): the iterations CG and MINRES
  take;
- [structure and dynamic range](../notebooks/structure_range.ipynb): whether a
  format can hold the entries;
- [componentwise conditioning](../notebooks/componentwise.ipynb): when the
  scaling of a system matters.

```{toctree}
:maxdepth: 1
:caption: Test matrices

../notebooks/generators
../notebooks/conditioning
../notebooks/spectra_inertia
../notebooks/nonnormality
../notebooks/stability
../notebooks/convergence
../notebooks/structure_range
../notebooks/componentwise
```

```{toctree}
:maxdepth: 1
:caption: Benchmark data

../notebooks/benchmark_analysis
../notebooks/vendor_gap
```
