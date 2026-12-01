# pyMOR: Do MOR with Python (FrontUQ 2026)

Jupyter notebook presentation for the pyMOR short course at the workshop
[Frontiers of Uncertainty Quantification: Digital Twins and Model Reduction (FrontUQ 2026)](https://www.events.tum.de/frontend/index.php?folder_id=1735&page_id=),
organized by the GAMM Activity Group on Uncertainty Quantification,
December 1-4, 2026, in Garching near Munich, Germany.

Contents of [`pymor_frontuq_2026.py`](pymor_frontuq_2026.py):

- pyMOR history, structure, and interfaces (`VectorArray`, `Operator`, `Model`, `Reductor`)
- Operators and VectorArrays, parameters (`Parameters`, `Mu`, `ParameterSpace`, parameter functionals)
- Parametric PDEs (thermal block): reduced basis method and Monte Carlo with the ROM,
  offline (weak greedy) and on the fly (`ModelHierarchy`),
  control variates (multifidelity Monte Carlo),
  certified failure probabilities using the ROM error estimator,
  and Bayesian inversion with MCMC and an on-the-fly ROM
- LTI systems (mass-spring-damper chain): balanced truncation, time-domain simulation,
  and Kalman filtering with a BT ROM (following Qian et al., J. Sci. Comput. 2022)
- Transfer functions and data-driven methods: Loewner, AAA,
  and bootstrap confidence intervals for resonances identified from noisy data
- Parametric LTI systems (heat equation on the thermal block): interpolation-based global bases

All models are generated in the notebook; no external data is needed.

## Installation

The notebook needs pyMOR 2026.1, Slycot, Matplotlib, ipympl, ipywidgets,
JupyterLab, and Jupytext (see [`pyproject.toml`](pyproject.toml)).
Each option below installs pinned versions.
Run all commands in this directory.

### uv

To launch a JupyterLab server using [uv](https://docs.astral.sh/uv/)
with the exact versions from `uv.lock`, execute

```
uv run jupyter lab
```

### pip

With Python 3.10 or newer, create and activate a virtual environment,
install the packages, and launch JupyterLab:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
[`requirements.txt`](requirements.txt) is exported from `uv.lock`,
so pip installs the same versions as uv.

### conda

To install the packages from [conda-forge](https://conda-forge.org)
into a new conda environment and launch JupyterLab, execute

```
conda env create -f environment.yml
conda activate pymor-frontuq26
jupyter lab
```

[`environment.yml`](environment.yml) pins Python and the packages listed above;
conda picks the versions of their dependencies when creating the environment.

### pixi

To launch JupyterLab using [pixi](https://pixi.sh)
with the exact versions from `pixi.lock`, execute

```
pixi run jupyter lab
```

The packages come from conda-forge, with the same versions as in `environment.yml`.

## Opening the notebook

The notebook is stored as a Python script in
[jupytext](https://jupytext.readthedocs.io) percent format.
In JupyterLab, right-click `pymor_frontuq_2026.py` and choose
"Open With" > "Notebook".
Alternatively, convert it to an `.ipynb` file using

```
jupytext --to ipynb pymor_frontuq_2026.py
```

With uv or pixi, prefix the command with `uv run` or `pixi run`, respectively.
