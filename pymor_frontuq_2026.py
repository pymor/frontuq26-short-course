# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # pyMOR: Do MOR with Python
#
# ### Petar Mlinarić (University of Zagreb)
#
# #### Short course at the workshop<br>*Frontiers of Uncertainty Quantification: Digital Twins and Model Reduction* (FrontUQ 2026)
#
# #### December 1, 2026, TUM-IAS Auditorium, Garching near Munich, Germany
#
# #### Course materials: [github.com/pymor/frontuq26-short-course](https://github.com/pymor/frontuq26-short-course)

# %% [markdown]
# ## What is pyMOR?
#
# * #### A software library for building model order reduction applications with *Python*
# * #### Free and open source (BSD license)
#
# ## How did pyMOR start?
#
# * #### Project started in October 2012
# * #### Founding members were based at the University of Münster, Germany
# * #### Started off as a library for applying reduced basis methods
# * #### Original motivation: Decouple MOR algorithms from large-scale models
#     * #### Proprietary code for battery simulation models could not be shared with MOR experts
#     * #### Can we still do model reduction without access to the model?
#
# <table width=70%>
#     <tr>
#         <td><img src="figs/renefritze.jpg"></td>
#         <td><img src="figs/sdrave.jpg"></td>
#         <td><img src="figs/ftschindler.jpg"></td>
#     </tr>
#     <tr>
#         <td>René Fritze</td>
#         <td>Stephan Rave</td>
#         <td>Felix Schindler</td>
#     </tr>
# </table>
# <br>

# %% [markdown]
# ## Where is pyMOR now?
#
# * #### 45 people have contributed, 5 of them are current main developers
# * #### General purpose software library for MOR algorithm prototyping and large-scale computations
# * #### Linear algebra and MOR algorithms from various research communities:
#     * #### Randomized linear algebra (SVD, eigenvalue solvers, ...)
#     * #### Reduced basis method (RBM), POD, HAPOD
#     * #### Empirical interpolation (EI, DEIM)
#     * #### Balanced truncation, IRKA, modal truncation
#     * #### Data-driven methods: Loewner, (p-)AAA, DMD, neural networks, ...
#     * #### ...
#
# <table width=70%>
#     <tr>
#         <td><img src="figs/HenKlei.jpg"></td>
#         <td><img src="figs/pmli.jpg"></td>
#         <td><img src="figs/sdrave.jpg"></td>
#         <td><img src="figs/ftschindler.jpg"></td>
#         <td><img src="figs/ullmannsven.jpg"></td>
#     </tr>
#     <tr>
#         <td>Hendrik Kleikamp</td>
#         <td>Petar Mlinarić</td>
#         <td>Stephan Rave</td>
#         <td>Felix Schindler</td>
#         <td>Sven Ullmann</td>
#     </tr>
# </table>
#
# #### Former main developers: René Fritze (2012&ndash;2024), Linus Balicki (2020&ndash;2026)
# <br>

# %% [markdown]
# ## Imports and Settings

# %%
import numpy as np
import scipy.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pymor.core.defaults import set_defaults
from pymor.core.logger import set_log_levels

plt.rcParams['axes.grid'] = True
set_log_levels({
    'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING',
    'pymor.reductors.basic.LTIPGReductor': 'WARNING',
    'pymor.reductors.basic.StationaryRBReductor': 'WARNING',
    'pymor.models.hierarchy.ModelHierarchy': 'WARNING',
})
set_defaults({
    'pymor.tools.plot.adaptive.initial_num': 100,
    'pymor.tools.plot.adaptive.min_rel_dist': 1e-3,
})

# %% [markdown]
# ## pyMOR Structure

# %% [markdown]
# <img src="figs/pyMOR-structure.png">

# %% [markdown]
# ## Interfaces
#
# * #### `VectorArray`: collection of vectors from a `VectorSpace`
#     * #### linear combinations, inner products, norms, ...
# * #### `Operator`: (non)linear, (non)parametric map between `VectorSpaces`
#     * #### `apply`, `apply_adjoint`, `apply_inverse`, `jacobian`, ...
# * #### `Model`: collection of `Operators` and `VectorArrays` describing the full-order or reduced-order model
#     * #### `solve`, `output`, `transfer_function`, ...
# * #### `Reductor`: turns a `Model` (or data) into a reduced-order `Model`
#
# #### MOR algorithms only use these interfaces:<br>the same code works for NumPy/SciPy, FEniCS(x), NGSolve, deal.II, MPI-distributed solvers, ...

# %% [markdown]
# ## Operators and VectorArrays
#
# #### Wrap a NumPy or SciPy matrix as a pyMOR `Operator`

# %%
from pymor.operators.numpy import NumpyMatrixOperator

rng = np.random.default_rng(0)
op = NumpyMatrixOperator(rng.random((10, 10)))
op

# %%
op.matrix

# %% [markdown]
# #### What are these NumpyMatrixOperators?
#
# * #### pyMOR supports various Operators which can handle many different things
#     * #### "Black-box" evaluations coupled to an external PDE solver
#     * #### MPI distributed computations
#     * #### Structured matrices (banded, block, Hankel, ...)
#     * #### Nonlinear operators (e.g. quadratic $\mathbf{H} (\mathbf{x}(t) \otimes \mathbf{x}(t))$)
#     * #### Simply a NumPy or SciPy matrix &#8594; NumpyMatrixOperator
# * #### Operators allow for decoupling the MOR algorithms from the linear algebra backend of the large-scale model

# %% [markdown]
# #### Operators act on VectorArrays

# %%
V = op.source.random(3)
V

# %%
AV = op.apply(V)
AV

# %%
V.inner(AV)

# %%
(op.apply_inverse(AV) - V).norm()

# %% [markdown]
# ## Parameters
#
# * #### `Parameters`: names and dimensions, e.g., `{diffusion: 4}`
# * #### `Mu`: parameter values, passed as `mu=...` to `apply`, `solve`, `output`, ...
# * #### `ParameterFunctional`: maps parameter values to numbers
# * #### `ParameterSpace`: parameters with ranges, used for sampling
#
# #### Affinely parametrized operators are `LincombOperator`s, e.g., $\mathbf{A}(\mu) = \mathbf{A}_0 + \mu \mathbf{I}$

# %%
from pymor.parameters.functionals import ProjectionParameterFunctional

A_mu = op + ProjectionParameterFunctional('mu') * NumpyMatrixOperator(np.eye(10))
A_mu

# %%
A_mu.parameters

# %%
mu = A_mu.parameters.parse(0.5)
mu

# %%
A_mu.assemble(mu)

# %%
A_mu.apply(V, mu=mu)

# %% [markdown]
# #### Parameter spaces for sampling

# %%
parameter_space = A_mu.parameters.space(0, 1)
parameter_space

# %%
parameter_space.sample_uniformly(3)

# %%
parameter_space.sample_randomly(2)

# %% [markdown]
# #### General parameter functionals, e.g., a lower bound for the coercivity constant of the thermal block

# %%
from pymor.parameters.functionals import ExpressionParameterFunctional

theta = ExpressionParameterFunctional('min(diffusion)', {'diffusion': 4})
theta.evaluate(theta.parameters.parse([0.2, 0.8, 0.5, 0.3]))

# %% [markdown]
# ## Parametric PDEs
#
# #### Stationary thermal block with random diffusivities
#
# $$
# \begin{align*}
#   -\nabla \cdot \big(d(x, \mu) \nabla u(x, \mu)\big) &= 1, & x &\in \Omega = (0, 1)^2, \\
#   u(x, \mu) &= 0, & x &\in \partial\Omega,
# \end{align*}
# $$
#
# #### with $d(x, \mu) = \mu_i$ for $x \in \Omega_i$ (2x2 blocks) and output
#
# $$
# s(\mu) = \int_\Omega u(x, \mu) \,\mathrm{d}x.
# $$
#
# #### UQ question: for $\mu_i \sim \mathcal{U}(0.1, 1)$ i.i.d., what is the distribution of $s(\mu)$?

# %%
from pymor.analyticalproblems.functions import ConstantFunction
from pymor.analyticalproblems.thermalblock import thermal_block_problem
from pymor.discretizers.builtin import discretize_stationary_cg

problem = thermal_block_problem(num_blocks=(2, 2))
problem = problem.with_(outputs=[('l2', ConstantFunction(1., dim_domain=2))])
tb_fom, tb_data = discretize_stationary_cg(problem, diameter=1/100)

# %%
print(tb_fom)

# %%
tb_fom.parameters

# %%
tb_fom.operator

# %% [markdown]
# ## FOM Solution

# %%
mu = tb_fom.parameters.parse([0.12, 0.9, 0.7, 0.15])
U = tb_fom.solve(mu)
U

# %%
tb_fom.visualize(U)

# %% [markdown]
# ## Reduced Basis Method
#
# * #### Galerkin projection onto $V_N = \mathrm{span}\{u(\mu_1), \dots, u(\mu_N)\}$
# * #### Residual-based a posteriori error estimator:
# $$
# \Vert u(\mu) - u_N(\mu) \Vert \leq \frac{\Vert r_N(\mu) \Vert}{\alpha_{\mathrm{LB}}(\mu)}
# $$
# * #### Weak greedy algorithm: add snapshot where the estimated error is largest

# %%
from pymor.algorithms.greedy import rb_greedy
from pymor.reductors.coercive import CoerciveRBReductor

coercivity_estimator = ExpressionParameterFunctional('min(diffusion)', tb_fom.parameters)
tb_reductor = CoerciveRBReductor(
    tb_fom,
    product=tb_fom.h1_0_semi_product,
    coercivity_estimator=coercivity_estimator,
)

# %%
training_set = problem.parameter_space.sample_uniformly(5)
len(training_set)

# %%
greedy_data = rb_greedy(tb_fom, tb_reductor, training_set, max_extensions=10)
tb_rom = greedy_data['rom']

# %%
print(tb_rom)

# %% [markdown]
# ## Greedy Convergence

# %%
fig, ax = plt.subplots()
_ = ax.semilogy(greedy_data['max_errs'], '.-')
_ = ax.set(xlabel='Basis size', title='Max. estimated error over the training set')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

# %% [markdown]
# ## ROM Solution

# %%
U_rb = tb_reductor.reconstruct(tb_rom.solve(mu))
tb_fom.visualize((U, U_rb, U - U_rb), legend=('FOM', 'ROM', 'Error'),
                 separate_colorbars=True, columns=3)

# %%
s_rb, s_est = tb_rom.output(mu, return_error_estimate=True)
s_fom = tb_fom.output(mu)
print(f'FOM output:  {s_fom.item():.8f}')
print(f'ROM output:  {s_rb.item():.8f}')
print(f'Error:       {abs(s_fom - s_rb).item():.2e}')
print(f'Estimate:    {s_est.item():.2e}')

# %% [markdown]
# ## Monte Carlo with the ROM

# %%
from time import perf_counter

mus = problem.parameter_space.sample_randomly(10_000)
num_fom = 100

tic = perf_counter()
s_rom = np.array([tb_rom.output(mu).item() for mu in mus])
t_rom = (perf_counter() - tic) / len(mus)

tic = perf_counter()
s_fom = np.array([tb_fom.output(mu).item() for mu in mus[:num_fom]])
t_fom = (perf_counter() - tic) / num_fom

print(f'FOM: {t_fom * 1e3:.2f} ms per sample')
print(f'ROM: {t_rom * 1e3:.3f} ms per sample')
print(f'Speedup: {t_fom / t_rom:.0f}')


# %%
def mc(s):
    return f'{s.mean():.6f} ± {s.std(ddof=1) / np.sqrt(len(s)):.6f}'

print(f'Max. output error (first {num_fom} samples): {np.max(np.abs(s_fom - s_rom[:num_fom])):.2e}')
print()
print('MC estimates of E[s] (± standard error):')
print(f'  FOM, {num_fom:6d} samples: {mc(s_fom)}')
print(f'  ROM, {num_fom:6d} samples: {mc(s_rom[:num_fom])}')
print(f'  ROM, {len(mus):6d} samples: {mc(s_rom)}')

# %% [markdown]
# #### ROM error $\ll$ Monte Carlo sampling error &#8594; 100x more samples at a fraction of the FOM cost

# %%
fig, ax = plt.subplots()
_ = ax.hist(s_rom, bins=50, density=True)
_ = ax.set(xlabel=r'$s(\mu)$', title=f'Output distribution (ROM, {len(mus)} samples)')

# %% [markdown]
# ## Control Variates: Multifidelity Monte Carlo
#
# #### Use the ROM output $s_N$ as a control variate and correct its bias with a few FOM samples
#
# $$
# \mathbb{E}[s]
# = \mathbb{E}[s_N] + \mathbb{E}[s - s_N]
# \approx \frac{1}{M} \sum_{j = 1}^{M} s_N(\mu'_j) + \frac{1}{m} \sum_{i = 1}^{m} \big(s(\mu_i) - s_N(\mu_i)\big)
# $$
#
# #### Unbiased for any ROM, no error estimator needed
#
# #### Variance $\frac{1}{M} \mathrm{Var}[s_N] + \frac{1}{m} \mathrm{Var}[s - s_N]$: the better the ROM, the fewer FOM samples are needed

# %%
print(f'FOM only ({num_fom} samples): {mc(s_fom)}')
print()
print('Basis size   ROM only              Control variate')
for N in [1, 2, 5, tb_rom.solution_space.dim]:
    rom_N = tb_reductor.reduce(N)
    s_N = np.array([rom_N.output(mu).item() for mu in mus])
    s_lo = s_N[num_fom:]  # ROM on the M remaining samples
    corr = s_fom - s_N[:num_fom]  # FOM minus ROM on the m FOM samples
    cv_mean = s_lo.mean() + corr.mean()
    cv_se = np.sqrt(s_lo.var(ddof=1) / len(s_lo) + corr.var(ddof=1) / num_fom)
    print(f'{N:10d}   {mc(s_N)}   {cv_mean:.6f} ± {cv_se:.6f}')

# %% [markdown]
# #### Small basis: the ROM-only estimate is biased, the control variate estimate is not
#
# #### Full basis: the accuracy of 10,000 samples for the cost of 100 FOM solves

# %% [markdown]
# ## On-the-Fly Model Reduction
#
# #### Monte Carlo as the outer loop, model reduction as the inner loop: for each sample $\mu_i$
#
# 1. #### solve the ROM and estimate the output error $\Delta(\mu_i)$
# 2. #### if $\Delta(\mu_i) > \mathrm{tol}$: solve the FOM and extend the reduced basis by $u(\mu_i)$
#
# #### No offline phase, no training set: the FOM is only solved where the ROM is not yet certified
#
# #### In pyMOR: `ModelHierarchy` (FOM &#8594; RB, can be extended by a machine-learning surrogate)

# %%
from pymor.models.hierarchy import ModelHierarchy

hierarchy = ModelHierarchy(
    tb_fom,
    [lambda model: CoerciveRBReductor(model, product=model.h1_0_semi_product,
                                      coercivity_estimator=coercivity_estimator)],
    tol=1e-4,
)

# %% [markdown]
# #### Starts with an empty reduced basis

# %%
print(hierarchy.models[1])

# %%
mus_otf = problem.parameter_space.sample_randomly(10_000)
s_otf = np.empty(len(mus_otf))
used_fom = np.empty(len(mus_otf), dtype=bool)

tic = perf_counter()
for i, mu in enumerate(mus_otf):
    data = hierarchy.compute(output=True, output_error_estimate=True, mu=mu)
    s_otf[i] = data['output'].item()
    used_fom[i] = data['used_model'] == 0
t_otf = perf_counter() - tic

# %%
print(f'Samples:          {len(mus_otf)}')
print(f'FOM solves:       {used_fom.sum()}')
print(f'Final basis size: {hierarchy.models[1].solution_space.dim}')
print(f'Total time:       {t_otf:.1f} s (FOM only: ~{len(mus_otf) * t_fom:.0f} s)')
print(f'MC estimate of E[s] (± standard error): {mc(s_otf)}')

# %%
sample_counts = np.arange(1, len(mus_otf) + 1)
running_mean = np.cumsum(s_otf) / sample_counts
running_se = np.sqrt(np.maximum(np.cumsum(s_otf**2) / sample_counts - running_mean**2, 0) / sample_counts)

fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
_ = ax[0].semilogx(sample_counts, np.cumsum(used_fom), drawstyle='steps-post')
_ = ax[0].set(xlabel='Monte Carlo sample', title='Cumulative number of FOM solves')
ax[0].yaxis.set_major_locator(MaxNLocator(integer=True))
_ = ax[1].semilogx(sample_counts, running_mean)
_ = ax[1].fill_between(sample_counts, running_mean - 2 * running_se, running_mean + 2 * running_se, alpha=0.3)
_ = ax[1].set(xlabel='Monte Carlo sample', title='Running MC estimate of E[s] (± 2 standard errors)')

# %% [markdown]
# #### Certified: check the outputs accepted from the ROM against the FOM

# %%
idx = np.flatnonzero(~used_fom)[:20]
errors = [abs(tb_fom.output(mus_otf[i]).item() - s_otf[i]) for i in idx]
print(f'Max. output error on {len(idx)} ROM samples: {max(errors):.1e} (tol = {hierarchy.tol:.0e})')

# %% [markdown]
# ## Rare Events: Certified Failure Probability
#
# #### Failure probability $P_f = \mathbb{P}[s(\mu) > s_{\mathrm{crit}}]$: Monte Carlo needs many samples, relative standard error $\approx 1 / \sqrt{M P_f}$
#
# #### Classify each sample with the ROM output $s_N(\mu)$ and its error estimate $\Delta_s(\mu)$:
#
# * #### $|s_N(\mu) - s_{\mathrm{crit}}| > \Delta_s(\mu)$: the ROM decides (failure or safe)
# * #### otherwise: solve the FOM
#
# #### Exactly the same classification as with the FOM, at a fraction of the cost

# %%
s_crit = 0.15

tic = perf_counter()
s_N = np.empty(len(mus))
Delta = np.empty(len(mus))
for i, mu in enumerate(mus):
    s, d = tb_rom.output(mu, return_error_estimate=True)
    s_N[i], Delta[i] = s.item(), d.item()
fom_needed = np.abs(s_N - s_crit) <= Delta
fail = s_N > s_crit
fail[fom_needed] = [tb_fom.output(mus[i]).item() > s_crit for i in np.flatnonzero(fom_needed)]
t_pf = perf_counter() - tic

# %%
P_f = fail.mean()
fail_rom = s_N > s_crit
print(f'Samples:                     {len(mus)}')
print(f'FOM solves:                  {fom_needed.sum()}')
print(f'P_f (certified):             {P_f:.4f} ± {np.sqrt(P_f * (1 - P_f) / len(mus)):.4f}')
print(f'P_f (ROM only, uncertified): {fail_rom.mean():.4f} ({np.sum(fail_rom != fail)} samples misclassified)')
print(f'Total time:                  {t_pf:.1f} s (FOM only: ~{len(mus) * t_fom:.0f} s)')

# %%
fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
for mask, label in [(~fom_needed & ~fail, 'safe (ROM)'),
                    (~fom_needed & fail, 'failure (ROM)'),
                    (fom_needed, 'FOM solve')]:
    _ = ax.semilogy(s_N[mask], Delta[mask], '.', markersize=3, label=label)
d = np.geomspace(Delta.min(), Delta.max())
_ = ax.plot(s_crit - d, d, 'k:', s_crit + d, d, 'k:')
_ = ax.axvline(s_crit, color='k', linestyle='--')
_ = ax.set(xlabel=r'ROM output $s_N(\mu)$', ylabel=r'Error estimate $\Delta_s(\mu)$',
           title=rf'Certified classification for $s_{{\mathrm{{crit}}}} = {s_crit}$')
_ = ax.legend(loc='upper right', markerscale=4)

# %% [markdown]
# ## Inverse UQ: Bayesian Inference
#
# #### Infer the diffusivities $\mu$ from noisy measurements of the mean temperatures of the four blocks
#
# $$
# y = s(\mu^*) + \eta, \qquad \eta \sim \mathcal{N}(0, \sigma^2 I)
# $$
#
# #### Posterior via Bayes' theorem with uniform prior $\pi_0 = \mathcal{U}([0.1, 1]^4)$
#
# $$
# \pi(\mu \mid y) \propto \exp\left(-\frac{\Vert y - s(\mu) \Vert^2}{2 \sigma^2}\right) \pi_0(\mu)
# $$
#
# #### Sampled with Markov chain Monte Carlo (MCMC): many thousands of sequential model evaluations

# %%
from pymor.analyticalproblems.functions import ExpressionFunction

block_indicators = [
    '(x[0] < 0.5) * (x[1] < 0.5)',
    '(x[0] >= 0.5) * (x[1] < 0.5)',
    '(x[0] < 0.5) * (x[1] >= 0.5)',
    '(x[0] >= 0.5) * (x[1] >= 0.5)',
]
inv_problem = problem.with_(
    outputs=[('l2', ExpressionFunction(f'4 * {ind}', 2)) for ind in block_indicators],
)
inv_fom, _ = discretize_stationary_cg(inv_problem, diameter=1/100)

# %%
mu_true = inv_fom.parameters.parse([0.2, 0.8, 0.5, 0.3])
sigma = 2e-3
rng = np.random.default_rng(0)
y_obs = inv_fom.output(mu_true).ravel() + sigma * rng.normal(size=4)
y_obs

# %% [markdown]
# ## MCMC with On-the-Fly Model Reduction
#
# #### Random-walk Metropolis: propose $\mu' = \mu + \delta \xi$, accept with probability $\min\{1, \pi(\mu' \mid y) / \pi(\mu \mid y)\}$
#
# #### Likelihood evaluated with a `ModelHierarchy` with $\mathrm{tol} = 0.01 \sigma$: ROM error negligible compared to the noise

# %%
inv_hierarchy = ModelHierarchy(
    inv_fom,
    [lambda model: CoerciveRBReductor(model, product=model.h1_0_semi_product,
                                      coercivity_estimator=coercivity_estimator)],
    tol=1e-2 * sigma,
)


def log_likelihood(x):
    data = inv_hierarchy.compute(output=True, output_error_estimate=True, mu=inv_fom.parameters.parse(x))
    misfit = y_obs - data['output'].ravel()
    return -0.5 * np.sum(misfit**2) / sigma**2, data['used_model'] == 0


# %%
num_steps = 20_000
step_size = 0.02
lower, upper = 0.1, 1.0

x = np.full(4, 0.55)  # start at the prior mean
logl, used_fom = log_likelihood(x)
fom_steps = [1] if used_fom else []
chain = np.empty((num_steps, 4))
num_accepted = 0

tic = perf_counter()
for k in range(num_steps):
    x_new = x + step_size * rng.normal(size=4)
    if np.all((lower <= x_new) & (x_new <= upper)):  # uniform prior
        logl_new, used_fom = log_likelihood(x_new)
        if used_fom:
            fom_steps.append(k + 1)
        if np.log(rng.uniform()) < logl_new - logl:
            x, logl = x_new, logl_new
            num_accepted += 1
    chain[k] = x
t_mcmc = perf_counter() - tic

# %%
print(f'MCMC steps:       {num_steps}')
print(f'Acceptance rate:  {num_accepted / num_steps:.2f}')
print(f'FOM solves:       {len(fom_steps)}')
print(f'Final basis size: {inv_hierarchy.models[1].solution_space.dim}')
print(f'Total time:       {t_mcmc:.1f} s (FOM only: ~{num_steps * t_fom:.0f} s)')

# %%
fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
for i in range(4):
    _ = ax.semilogx(np.arange(1, num_steps + 1), chain[:, i], label=rf'$\mu_{i + 1}$')
_ = ax.plot(fom_steps, np.full(len(fom_steps), 0.05), '|', color='k', markersize=12, label='FOM solve')
_ = ax.set(xlabel='MCMC step', ylim=(0, 1), title='Markov chain')
_ = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

# %% [markdown]
# ## Posterior

# %%
burn_in = num_steps // 10
posterior = chain[burn_in:]

fig, ax = plt.subplots(1, 4, figsize=(16, 3.5), constrained_layout=True)
for i in range(4):
    _ = ax[i].hist(posterior[:, i], bins=40, density=True)
    _ = ax[i].axvline(mu_true['diffusion'][i], color='k', linestyle='--', label='true value')
    _ = ax[i].set(xlabel=rf'$\mu_{i + 1}$')
_ = ax[0].legend()
_ = fig.suptitle('Posterior marginals')

# %%
for i in range(4):
    print(f"mu_{i + 1}: {posterior[:, i].mean():.3f} ± {posterior[:, i].std():.3f} (true: {mu_true['diffusion'][i]})")

# %% [markdown]
# #### FOM only solved during burn-in; large diffusivities are least informed by the data (temperatures scale roughly like $1 / \mu_i$)

# %% [markdown]
# ## LTI Models in pyMOR
#
# #### How do we create a basic LTI model?
#
# $$
# \begin{align*}
# \dot{\mathbf{x}}(t) &= \mathbf{A} \mathbf{x}(t) + \mathbf{B} u(t) \\
# y(t) &= \mathbf{C} \mathbf{x}(t)
# \end{align*}
# $$

# %%
from pymor.models.iosys import LTIModel

rng = np.random.default_rng(0)
A = rng.random((10, 10))
B = rng.random((10, 1))
C = rng.random((1, 10))

lti = LTIModel.from_matrices(A, B, C)

# %%
print(lti)

# %%
lti

# %%
lti.A

# %% [markdown]
# ## Mass-Spring-Damper Chain
#
# #### Chain of $n$ masses $1/n$ connected by springs with stiffness $n$ (a discretized string), first mass attached to a wall
#
# $$
# \begin{align*}
# \mathbf{M} \ddot{\mathbf{q}}(t) + \mathbf{D} \dot{\mathbf{q}}(t) + \mathbf{K} \mathbf{q}(t) &= \mathbf{B} u(t) \\
# y(t) &= \mathbf{C}_p \mathbf{q}(t)
# \end{align*}
# $$
#
# #### Light Rayleigh damping $\mathbf{D} = \alpha \mathbf{M} + \beta \mathbf{K}$ &#8594; many resonances
#
# #### Input: force on the last mass, output: its displacement

# %%
import scipy.sparse as sps
from pymor.models.iosys import SecondOrderModel

n = 400  # number of masses
alpha, beta = 5e-2, 5e-4  # Rayleigh damping coefficients

M = sps.eye(n, format='csc') / n
d = 2 * np.ones(n)
d[-1] = 1  # free end
K = n * sps.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1], format='csc')
D = alpha * M + beta * K

B = np.zeros((n, 1))
B[-1, 0] = 1
Cp = B.T

msd_so = SecondOrderModel.from_matrices(M, D, K, B, Cp)

# %%
print(msd_so)

# %%
msd_so.K

# %%
msd_so.K.matrix

# %% [markdown]
# #### First-order form with $\mathbf{x}(t) = [\mathbf{q}(t); \dot{\mathbf{q}}(t)]$

# %%
msd_fom = msd_so.to_lti()

print(msd_fom)

# %%
msd_fom.A

# %% [markdown]
# ## Transfer Function
# $$
# \mathbf{H}(s) = \mathbf{C}(s\mathbf{E} - \mathbf{A})^{-1} \mathbf{B}
# = \mathbf{C}_p (s^2 \mathbf{M} + s \mathbf{D} + \mathbf{K})^{-1} \mathbf{B}
# $$

# %%
print(msd_fom.transfer_function)

# %%
msd_fom.transfer_function.eval_tf(1j)

# %%
w = (1e-1, 1e3)
_ = msd_fom.transfer_function.mag_plot(w)

# %% [markdown]
# ## Hankel Singular Values

# %%
msd_hsv = msd_fom.hsv()

fig, ax = plt.subplots()
_ = ax.semilogy(msd_hsv, '.')
_ = ax.set_title('Hankel singular values')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

# %% [markdown]
# ## Balanced Truncation

# %%
from pymor.reductors.bt import BTReductor

msd_bt = BTReductor(msd_fom)
msd_rom_bt = msd_bt.reduce(20)

print(msd_rom_bt)

# %%
# msd_bt.reduce?

# %%
msd_rom_bt.A.matrix

# %% [markdown]
# ## BT Poles

# %%
fig, ax = plt.subplots()
poles = msd_rom_bt.poles()
_ = ax.plot(poles.real, poles.imag, '.')
_ = ax.set_title('BT poles')

# %%
poles.real.max()

# %% [markdown]
# ## FOM and BT Magnitude Plots

# %%
fig, ax = plt.subplots()
_ = msd_fom.transfer_function.mag_plot(w, ax=ax, label='FOM')
_ = msd_rom_bt.transfer_function.mag_plot(w, ax=ax, linestyle='--', label='BT')
_ = ax.legend()

# %% [markdown]
# ## Time-Domain Simulations
#
# #### Chirp input $u(t) = \sin(t^2 / 5)$ sweeping through the first resonances

# %%
from pymor.algorithms.timestepping import ImplicitEulerTimeStepper

T = 50
nt = 5000
msd_fom_t = msd_fom.with_(T=T, time_stepper=ImplicitEulerTimeStepper(nt))
msd_rom_bt_t = msd_rom_bt.with_(T=T, time_stepper=ImplicitEulerTimeStepper(nt))

# %%
u = 'sin(t[0]**2 / 5)'

# %time Y = msd_fom_t.output(input=u)
# %time Y_bt = msd_rom_bt_t.output(input=u)

# %%
t = np.linspace(0, T, nt + 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for i, (y, y_bt) in enumerate(zip(Y, Y_bt)):
    line, = ax[0].plot(t, y, label=f'$y_{i+1}(t)$')
    ax[0].plot(t, y_bt, '--', color=line.get_color())
    ax[1].semilogy(t, np.abs(y - y_bt), color=line.get_color())
_ = ax[0].set(xlabel='$t$', title='Outputs (FOM solid, BT dashed)')
_ = ax[0].legend()
_ = ax[1].set(xlabel='$t$', title='Output errors')

# %% [markdown]
# ## BT Error System

# %%
msd_err_bt = msd_fom - msd_rom_bt

# %%
print(msd_err_bt)

# %%
msd_err_bt

# %%
_ = msd_err_bt.transfer_function.mag_plot(w)

# %% [markdown]
# ## $\mathcal{H}_2$ Relative Error

# %%
msd_err_bt.h2_norm() / msd_fom.h2_norm()

# %%
fig, ax = plt.subplots()
_ = ax.semilogy(range(1, 21), msd_bt.error_bounds()[:20], '.-')
_ = ax.set(xlabel='Reduced order', title=r'BT $\mathcal{H}_\infty$ error bounds')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

# %% [markdown]
# ## Inverse UQ: Kalman Filter
#
# #### Setting of [Qian et al., J. Sci. Comput. 2022](https://arxiv.org/abs/2111.13246): unknown initial state, noisy output measurements
#
# $$
# \mathbf{E} \dot{\mathbf{x}}(t) = \mathbf{A} \mathbf{x}(t),
# \qquad
# \mathbf{x}(0) \sim \mathcal{N}(0, \mathbf{\Gamma}_{\mathrm{pr}}),
# \qquad
# y_k = \mathbf{C} \mathbf{x}(t_k) + \varepsilon_k,
# \quad
# \varepsilon_k \sim \mathcal{N}(0, \sigma^2)
# $$
#
# * #### Prior compatible with the dynamics: $\mathbf{\Gamma}_{\mathrm{pr}}$ = reachability Gramian (state after random forcing)
# * #### Fisher information $\approx$ observability Gramian &#8594; balanced truncation is the natural reduction
# * #### Kalman filter: Gaussian posterior updated with each measurement, $O(n^3)$ work per time step

# %%
from pymor.algorithms.to_matrix import to_matrix


def kalman_filter(lti, y_meas, h, nt, meas_every, sigma):
    E, A, C = (to_matrix(op, format='dense') for op in (lti.E, lti.A, lti.C))
    P = lti.gramian('c_dense')  # prior covariance
    Phi = spla.solve(E - h / 2 * A, E + h / 2 * A)  # trapezoidal rule
    x = np.zeros(lti.order)
    y_mean, y_std = np.empty(nt + 1), np.empty(nt + 1)
    for k in range(nt + 1):
        if k > 0:  # predict
            x = Phi @ x
            P = Phi @ P @ Phi.T
        if k > 0 and k % meas_every == 0:  # update with measurement
            CP = C @ P
            gain = CP.T / (CP @ C.T + sigma**2)
            x = x + gain[:, 0] * (y_meas[k // meas_every - 1] - (C @ x)[0])
            P = P - gain @ CP
        y_mean[k] = (C @ x)[0]
        y_std[k] = np.sqrt((C @ P @ C.T)[0, 0])
    return y_mean, y_std


# %% [markdown]
# #### Synthetic data: initial state sampled from the prior, measurements every 0.5 time units

# %%
from pymor.algorithms.timestepping import ImplicitMidpointTimeStepper

T_kf, nt_kf, meas_every = 20, 400, 10
h_kf = T_kf / nt_kf
sigma_kf = 0.5
rng = np.random.default_rng(1)

Z = msd_fom.gramian('c_lr')  # prior covariance = Z Z^T
x0 = Z.lincomb(rng.normal(size=len(Z)))
msd_fom_kf = msd_fom.with_(T=T_kf, initial_data=x0, time_stepper=ImplicitMidpointTimeStepper(nt_kf))
y_true = msd_fom_kf.output(input=np.zeros(1))[0]

t_kf = np.linspace(0, T_kf, nt_kf + 1)
t_meas = t_kf[meas_every::meas_every]
y_meas = y_true[meas_every::meas_every] + sigma_kf * rng.normal(size=len(t_meas))

# %% [markdown]
# ## Kalman Filter with the BT ROM

# %%
# %time y_fom, std_fom = kalman_filter(msd_fom, y_meas, h_kf, nt_kf, meas_every, sigma_kf)
# %time y_bt, std_bt = kalman_filter(msd_rom_bt, y_meas, h_kf, nt_kf, meas_every, sigma_kf)

# %%
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
_ = ax[0].plot(t_kf, y_true, 'k', linewidth=1, label='truth')
_ = ax[0].plot(t_meas, y_meas, 'o', markersize=4, label='measurements')
_ = ax[0].plot(t_kf, y_fom, label='Kalman filter (FOM)')
_ = ax[0].fill_between(t_kf, y_fom - 2 * std_fom, y_fom + 2 * std_fom, alpha=0.3, label=r'$\pm 2$ std (FOM)')
_ = ax[0].plot(t_kf, y_bt, '--', label='Kalman filter (BT ROM)')
_ = ax[0].set(ylabel='$y(t)$', title='Filtered output')
_ = ax[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))
_ = ax[1].semilogy(t_kf, std_fom, label='FOM')
_ = ax[1].semilogy(t_kf, std_bt, '--', label='BT ROM')
_ = ax[1].set(xlabel='$t$', title='Posterior standard deviation of $y(t)$')
_ = ax[1].legend(loc='center left', bbox_to_anchor=(1, 0.5))

# %%
print(f'Max. difference of posterior means:        {np.max(np.abs(y_fom - y_bt)):.1e}')
print(f'Max. relative difference of posterior std: {np.max(np.abs(std_fom - std_bt) / std_fom):.1e}')

# %% [markdown]
# #### The BT ROM ($r = 20$) reproduces the posterior mean and uncertainty at a fraction of the cost

# %% [markdown]
# ## Transfer Function
#
# #### Heat equation over a semi-infinite rod from \[Beattie/Gugercin '12\].
#
# $$
# \begin{align*}
#   H(s) & = e^{-\sqrt{s}}
# \end{align*}
# $$

# %%
from pymor.models.transfer_function import TransferFunction

def H(s):
    return np.array([[np.exp(-np.sqrt(s))]])

tf = TransferFunction(1, 1, H)

# %%
print(tf)

# %% [markdown]
# ## Bode Plot

# %%
w_tf = np.logspace(-3, 3, 500)
fig, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True, squeeze=False, constrained_layout=True)
_ = tf.bode_plot(w_tf, ax=ax)

# %% [markdown]
# ## Loewner
#
# #### Data-driven: only uses samples $H(s_i)$

# %%
from pymor.reductors.loewner import LoewnerReductor

sampling_values = 1j * np.logspace(-2, 2, 100)
sampling_values = np.concatenate((sampling_values, -sampling_values))
samples = np.stack([tf.eval_tf(s) for s in sampling_values])
loewner = LoewnerReductor(sampling_values, samples)

# %%
loewner_rom = loewner.reduce(r=20)

print(loewner_rom)

# %%
L, _, _, _ = loewner.loewner_quadruple()
_, S, _ = spla.svd(L)

fig, ax = plt.subplots()
_ = ax.semilogy(S / S[0], '.-')
_ = ax.set_title('Normalized singular values of the Loewner matrix')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

# %% [markdown]
# ## AAA
#
# #### Adaptive Antoulas-Anderson algorithm (barycentric form, greedy interpolation)

# %%
from pymor.reductors.aaa import PAAAReductor

aaa = PAAAReductor(sampling_values, samples)
aaa_rom = aaa.reduce(tol=1e-6)

# %%
print(aaa_rom)

# %% [markdown]
# ## Bode Plots

# %%
fig, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True, squeeze=False, constrained_layout=True)
_ = tf.bode_plot(w_tf, ax=ax, label='FOM')
_ = loewner_rom.transfer_function.bode_plot(w_tf, ax=ax, linestyle='--', label='Loewner')
_ = aaa_rom.bode_plot(w_tf, ax=ax, linestyle=':', label='AAA')
_ = ax[0, 0].legend()

# %% [markdown]
# ## Error Systems

# %%
loewner_err = tf - loewner_rom
aaa_err = tf - aaa_rom

# %%
fig, ax = plt.subplots()
_ = loewner_err.mag_plot(w_tf, ax=ax, label='Loewner')
_ = aaa_err.mag_plot(w_tf, ax=ax, label='AAA')
_ = ax.legend()

# %% [markdown]
# ## UQ for Data-Driven Models
#
# #### Noisy measurements of the mass-spring chain's frequency response (2% noise) &#8594; Loewner model
#
# #### Resonances from the poles $\lambda_j$: natural frequency $\omega_j = |\lambda_j|$, damping ratio $\zeta_j = -\operatorname{Re}(\lambda_j) / |\lambda_j|$
#
# #### How certain are the identified values? Parametric bootstrap:
#
# 1. #### fit a model to the measured data
# 2. #### simulate new noisy data from the fitted model and refit, many times
# 3. #### the spread of the refitted values estimates the uncertainty

# %%
ws_meas = np.linspace(0.5, 30, 300)
noise_level = 0.02
rng = np.random.default_rng(2)


def add_noise(Hs):
    return Hs * (1 + noise_level * (rng.normal(size=Hs.shape) + 1j * rng.normal(size=Hs.shape)) / np.sqrt(2))


def resonances(rom):
    poles = rom.poles()
    poles = poles[(poles.imag > 0) & (np.abs(poles) > ws_meas[0]) & (np.abs(poles) < ws_meas[-1])]
    omega, zeta = np.abs(poles), -poles.real / np.abs(poles)
    keep = (zeta > 0) & (zeta < 0.2)
    order = np.argsort(omega[keep])
    return omega[keep][order], zeta[keep][order]


r_id = 20  # ten resonances in the measured band
H_meas = add_noise(msd_fom.transfer_function.freq_resp(ws_meas))
msd_loewner = LoewnerReductor(1j * ws_meas, H_meas).reduce(r=r_id)
omega_id, zeta_id = resonances(msd_loewner)

# %%
fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
_ = ax.semilogy(ws_meas, np.abs(H_meas[:, 0, 0]), '.', markersize=3, label='measurements')
_ = ax.semilogy(ws_meas, np.abs(msd_loewner.transfer_function.freq_resp(ws_meas)[:, 0, 0]), label='Loewner model')
_ = ax.semilogy(ws_meas, np.abs(msd_fom.transfer_function.freq_resp(ws_meas)[:, 0, 0]), 'k--', linewidth=0.8,
                label='true')
_ = ax.set(xlabel=r'Frequency $\omega$ (rad/s)', title='Identification from noisy data')
_ = ax.legend()

# %% [markdown]
# ## Bootstrap Confidence Intervals

# %%
num_modes = 6
num_bootstrap = 50
H_fit = msd_loewner.transfer_function.freq_resp(ws_meas)
boot_omega = np.empty((num_bootstrap, num_modes))
boot_zeta = np.empty((num_bootstrap, num_modes))

tic = perf_counter()
for b in range(num_bootstrap):
    omega_b, zeta_b = resonances(LoewnerReductor(1j * ws_meas, add_noise(H_fit)).reduce(r=r_id))
    idx = [np.argmin(np.abs(omega_b - om)) for om in omega_id[:num_modes]]  # match modes
    boot_omega[b], boot_zeta[b] = omega_b[idx], zeta_b[idx]
print(f'{num_bootstrap} refits in {perf_counter() - tic:.1f} s')

zeta_lo, zeta_hi = np.percentile(boot_zeta, [2.5, 97.5], axis=0)
omega_lo, omega_hi = np.percentile(boot_omega, [2.5, 97.5], axis=0)

# %%
omega_grid = np.linspace(1, 20, 200)
fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
_ = ax.semilogy(omega_grid, alpha / (2 * omega_grid) + beta * omega_grid / 2, 'k--',
            label=r'true: $\zeta(\omega) = \alpha / (2 \omega) + \beta \omega / 2$')
_ = ax.errorbar(omega_id[:num_modes], zeta_id[:num_modes],
                yerr=[zeta_id[:num_modes] - zeta_lo, zeta_hi - zeta_id[:num_modes]],
                fmt='o', capsize=4, label='identified, 95% bootstrap interval')
_ = ax.set(xlabel=r'Natural frequency $\omega$ (rad/s)', ylabel=r'Damping ratio $\zeta$',
           title='Identified damping ratios')
_ = ax.legend()

# %%
for j in range(num_modes):
    print(f'mode {j + 1}: omega = {omega_id[j]:.3f} [{omega_lo[j]:.3f}, {omega_hi[j]:.3f}], '
          f'zeta = {zeta_id[j]:.4f} [{zeta_lo[j]:.4f}, {zeta_hi[j]:.4f}]')

# %% [markdown]
# #### The bootstrap captures uncertainty due to noise, not model-form bias (fixed order, modes outside the measured band)

# %% [markdown]
# ## Parametric LTI Models
#
# #### Heat equation on the thermal block from before: 2x2 blocks with diffusivities $\mu_1, \ldots, \mu_4$
#
# $$
# \begin{align*}
# \mathbf{E} \dot{\mathbf{x}}(t, \mu) &= \mathbf{A}(\mu) \mathbf{x}(t, \mu) + \mathbf{B} u(t) \\
# y(t, \mu) &= \mathbf{C} \mathbf{x}(t, \mu)
# \end{align*}
# $$
#
# #### where
#
# $$
# \mathbf{A}(\mu) = \mathbf{A}_0 + \sum_{i = 1}^4 \mu_i \mathbf{A}_i
# $$
#
# #### Input: uniform heat source, outputs: mean temperatures of the four blocks

# %%
from pymor.analyticalproblems.instationary import InstationaryProblem
from pymor.discretizers.builtin import discretize_instationary_cg

stationary_problem = thermal_block_problem(num_blocks=(2, 2)).with_(
    outputs=[('l2', ExpressionFunction(f'4 * {ind}', 2)) for ind in block_indicators],
)
heat_problem = InstationaryProblem(stationary_problem, initial_data=ConstantFunction(0., 2), T=1.)
heat_model, _ = discretize_instationary_cg(heat_problem, diameter=1/50, nt=100)

# %%
print(heat_model)

# %%
heat_fom = heat_model.to_lti()

print(heat_fom)

# %%
heat_fom.parameters

# %%
heat_fom.A

# %% [markdown]
# ## Magnitude Plots
#
# #### For 10 random parameter values with $\mu_i \sim \mathcal{U}(0.1, 1)$

# %%
heat_mus = stationary_problem.parameter_space.sample_randomly(10)
ws = np.logspace(-1, 4, 50)
H_fom = np.array([heat_fom.transfer_function.freq_resp(ws, mu=mu) for mu in heat_mus])
H_fom_norm = spla.norm(H_fom, axis=(2, 3))

# %%
fig, ax = plt.subplots()
_ = ax.loglog(ws, H_fom_norm.T)
_ = ax.set(xlabel=r'Frequency $\omega$ (rad/s)', title=r'$\Vert H(i \omega, \mu) \Vert$')

# %% [markdown]
# ## Global Basis via Interpolation
#
# #### For several parameters and frequencies compute
#
# $$
# \begin{align*}
# \mathbf{V} &= [(s_1\mathbf{E} - \mathbf{A}(\mu^{(1)}))^{-1} \mathbf{B} b, ... , (s_n\mathbf{E} - \mathbf{A}(\mu^{(m)}))^{-1} \mathbf{B} b] \\
# \mathbf{W} &= [(s_1\mathbf{E} - \mathbf{A}(\mu^{(1)}))^{-*} \mathbf{C}^\top c, ... , (s_n\mathbf{E} - \mathbf{A}(\mu^{(m)}))^{-*} \mathbf{C}^\top c]
# \end{align*}
# $$
#
# #### and compute the reduced order model via Petrov-Galerkin projection, e.g.,
#
# $$
# \mathbf{W}^\top \mathbf{A}(\mu) \mathbf{V} = \mathbf{W}^\top \mathbf{A}_0 \mathbf{V} + \sum_{i = 1}^4 \mu_i \mathbf{W}^\top \mathbf{A}_i \mathbf{V}
# $$

# %%
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.reductors.interpolation import LTIBHIReductor

s_samples = np.logspace(0, 3, 5)
s_samples = np.concatenate((1j * s_samples, -1j * s_samples))
mu_samples = stationary_problem.parameter_space.sample_randomly(5)
V = heat_fom.A.source.empty()
W = heat_fom.A.source.empty()
for mu in mu_samples:
    interp = LTIBHIReductor(heat_fom, mu=mu)
    interp.reduce(s_samples, np.ones((len(s_samples), 1)), np.ones((len(s_samples), 4)))
    V.append(interp.V)
    W.append(interp.W)

_ = gram_schmidt(V, copy=False)
_ = gram_schmidt(W, copy=False)

# %%
V

# %%
from pymor.reductors.basic import LTIPGReductor

pg = LTIPGReductor(heat_fom, W, V)
heat_rom = pg.reduce()

# %%
heat_rom

# %% [markdown]
# ## Relative Error

# %%
H_rom = np.array([heat_rom.transfer_function.freq_resp(ws, mu=mu) for mu in heat_mus])
rel_err = spla.norm(H_fom - H_rom, axis=(2, 3)) / H_fom_norm

# %%
fig, ax = plt.subplots()
_ = ax.loglog(ws, rel_err.T)
_ = ax.set(
    xlabel=r'Frequency $\omega$ (rad/s)',
    title=r'$\Vert H(i \omega, \mu) - H_r(i \omega, \mu) \Vert / \Vert H(i \omega, \mu) \Vert$',
)

# %% [markdown]
# ## ROM Poles
#
# #### Rightmost ROM pole for each test parameter

# %%
for mu in heat_mus:
    poles = heat_rom.poles(mu=mu)
    print(poles.real.max())

# %% [markdown]
# ## Concluding Remarks

# %% [markdown]
# ### Further MOR Methods
#
# - #### instationary and nonlinear problems, empirical interpolation (EI, DEIM)
# - #### second-order, time-delay, port-Hamiltonian, and symplectic systems
# - #### modal truncation, Hankel norm approximation, ...
# - #### data-driven methods (p-AAA, Loewner, ERA, DMD, neural network based ROMs, ...)
#
# ### External PDE Solvers
#
# - #### FEniCS(x), NGSolve, deal.II, scikit-fem, ...
# - #### MPI-distributed solvers

# %% [markdown]
# ## Using pyMOR
#
# - #### installation: `pip install pymor` or `conda install -c conda-forge pymor`
# - #### documentation: https://docs.pymor.org
# - #### GitHub issues: https://github.com/pymor/pymor/issues
# - #### GitHub discussions: https://github.com/pymor/pymor/discussions
# - #### pyMOR community meetings: https://github.com/pymor/pymor/discussions/categories/announcements
# - #### pyMOR School: https://school.pymor.org

# %% [markdown]
# ## Contributing to pyMOR
#
# - #### developer documentation: https://docs.pymor.org/latest/developer_docs.html
# - #### get attribution via `AUTHORS.md`
# - #### become contributor with push access to feature branches
# - #### become main developer with full control over the project
