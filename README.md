# bonobench

`bonobench` is a Python package for structured benchmarking of bi-objective numerical optimizers.

<p align="center">
  <img src="figures/R2-Unimodal-10D.svg" alt="Runtime profile for unimodal problems measured with the exact R2 indicator targets" width="49%">
  <img src="figures/R2-StructuredMultimodal-10D.svg" alt="Runtime profile for structured multimodal problems measured with the exact R2 indicator targets" width="49%">
  <img src="figures/R2-RandomMultimodal-10D.svg" alt="Runtime profile for random multimodal problems measured with the exact R2 indicator targets" width="49%">
  <img src="figures/R2-AxisAligned-10D.svg" alt="Runtime profile for axis-aligned problems measured with the exact R2 indicator targets" width="49%">
</p>

## Installation

To install the most recent (unreleased) version of bonobench, you can run:

```sh
pip install git+https://github.com/schaepermeier/bonobench.git
```

To install a specific previous version (e.g., v0.0.1, v0.0.2, ...), replace TAGNAME with the version tag in the following command:

```sh
pip install git+https://github.com/schaepermeier/bonobench.git@TAGNAME
```

A log of all versions and changes is maintained in [CHANGELOG.md](CHANGELOG.md).

## Testing

To run all unittests contained in the [tests](./tests) folder, you can run the following command:

```sh
python -m unittest discover -s tests
```

## BONO-Bench Publication

If you find this package useful, please consider citing our [ACM TELO publication](https://doi.org/10.1145/3795775):

```bibtex
@article{schaepermeier2026bonobench,
    author = {Sch{\"a}permeier, Lennart and Kerschke, Pascal},
    title = {BONO-Bench: A Comprehensive Test Suite for Bi-Objective Numerical Optimization with Traceable Pareto Sets},
    year = {2026},
    issue_date = {September 2026},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    volume = {6},
    number = {3},
    issn = {2688-299X},
    url = {https://doi.org/10.1145/3795775},
    doi = {10.1145/3795775},
    journal = {ACM Trans. Evol. Learn. Optim.},
    month = sep,
    articleno = {21},
    numpages = {30},
    keywords = {Multi-objective Optimization, Benchmarking, Performance Assessment, Pareto-optimal}
}
```

Further supplementary material of the publication can be found at: <https://zenodo.org/records/18403177>
