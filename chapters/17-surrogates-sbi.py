# %% [markdown]
# # Surrogates and simulation-based inference {#sec-surrogates-sbi}
#
# Every method of the inference chapters simulates the model again and
# again: an optimiser a few hundred times (@sec-fitting), a sampler tens
# of thousands of times (@sec-bayesian), a global sensitivity analysis
# for every point of its design (@sec-global-sensitivity). For a small
# ODE model each simulation takes milliseconds and the count doesn't
# matter. For a large model, a stiff one, a model with many conditions,
# or a stochastic simulator that has to be run many times per parameter
# vector, the simulations are the whole cost.
#
# This chapter replaces simulations by functions learned from
# simulations, in two directions. A *surrogate* learns the forward map
# from parameters (or inputs) to outputs; it is evaluated instead of the
# model wherever the model would be. *Neural posterior estimation* learns
# the inverse map, from data to a distribution over parameters, and with
# it does Bayesian inference without ever evaluating a likelihood. Both
# are trained once on simulated pairs, after which each new evaluation is
# a forward pass through a network. Both use the networks of
# @sec-node-ude, but as plain regressions and density estimators, not
# inside an ODE.
#
# The chapter starts with surrogates and the question of how accurate
# they have to be for inference. It then covers simulation-based
# inference: approximate Bayesian computation as the baseline, neural
# posterior estimation, and the checks that an amortised posterior
# needs. It closes with MxlPy's `surrogates` and `npe` modules.
#
# ## Learned surrogates {#sec-surrogates}
#
# Let $\hat y(\theta)$ be the stacked model predictions of the $n_y$
# measurements as a function of the log parameters $\theta = \log p$
# (@sec-observation-model, @sec-fit-transform). A *surrogate* (or
# *emulator*, or *metamodel*) is a cheap function $\hat
# y_\mathrm{sur}(\theta)$ fitted to a set of $n_\mathrm{sim}$ simulations
# $(\theta^{[i]}, \hat y(\theta^{[i]}))$ [@sacks1989]. With a neural
# network (@eq-mlp),
#
# $$
# \hat y_\mathrm{sur}(\theta) = \mathrm{NN}_\Theta(\theta), \qquad
# \Theta = \arg\min_\Theta \frac{1}{n_\mathrm{sim}} \sum_{i=1}^{n_\mathrm{sim}}
# \bigl\lVert \mathrm{NN}_\Theta(\theta^{[i]}) - \hat y(\theta^{[i]}) \bigr\rVert^2 .
# $$ {#eq-surrogate}
#
# This is an ordinary regression, and the usual choices apply. Polynomials
# and Gaussian processes [@kennedy2001] are the classical alternatives to
# networks; they are better for few inputs and few training points,
# networks for many outputs and many points. Three decisions matter more
# than the function class:
#
# - **Where to simulate.** The surrogate is only trained, and only
#   trustworthy, where there are training points. The design is a
#   sampling problem like that of @sec-sampling: random or Latin
#   hypercube points over the region that later uses will visit, such as
#   the prior's bulk for Bayesian inference or the parameter box of a
#   global analysis. Like a neural ODE outside its data (@sec-node), the
#   surrogate extrapolates by its architecture.
# - **How many simulations.** The training set costs $n_\mathrm{sim}$
#   simulations up front. A surrogate pays off when the later analysis
#   needs many more evaluations than that, or when the same surrogate
#   serves many analyses.
# - **How to validate.** The training loss says how well the surrogate
#   interpolates its own points. Its error on simulations it hasn't seen,
#   a held-out test set drawn from the same design, is the number that
#   matters (@sec-cross-validation).
#
# The running example is the two-step chain of earlier chapters, written
# in species $x_1 \to x_2 \to \varnothing$ with $x_1(0) = 2$, $x_2(0) =
# 0$, and only the intermediate $x_2$ measured, at 8 times between $t =
# 0.5$ and 6, with Gaussian noise of $\sigma = 0.02$. Its solution is known
# in closed form,
#
# $$
# x_2(t) = x_1(0) \, \frac{k_1}{k_2 - k_1} \bigl(e^{-k_1 t} - e^{-k_2 t}\bigr),
# $$ {#eq-chain-solution}
#
# which we use as the "expensive" simulator: it is vectorised, so the
# examples can afford exact posteriors on a grid and hundreds of
# thousands of simulations, and the comparisons with the truth are
# exact. The prior is log-normal, independent for both rate constants,
# with medians $0.5$ and $2$ and a standard deviation of $0.5$ in $\log
# k$, so in $\theta$ it is Gaussian.
#
# As in @sec-node-ude, the networks are written in plain JAX, are
# deliberately tiny and train for a few thousand steps, so that the
# chapter builds in seconds on a CPU. Real applications use more
# simulations, wider networks and longer training.

# %%
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # no GPU needed, and no warning

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from scipy import stats

X1_0, SIGMA = 2.0, 0.02
T = np.linspace(0.5, 6, 8)
THETA_PRIOR = np.log([0.5, 2.0])  # prior medians of k1, k2, in log space
SD_PRIOR = 0.5
rng = np.random.default_rng(1)


def simulate(theta: np.ndarray) -> np.ndarray:
    """Noise-free x2 at the times T, for log rate constants theta (..., 2)."""
    k1, k2 = np.exp(theta[..., :1]), np.exp(theta[..., 1:])
    return X1_0 * k1 / (k2 - k1) * (np.exp(-k1 * T) - np.exp(-k2 * T))


def draw_prior(n: int) -> np.ndarray:
    return THETA_PRIOR + SD_PRIOR * rng.standard_normal((n, 2))


def log_prior(theta: np.ndarray) -> np.ndarray:
    return -0.5 * np.sum(((theta - THETA_PRIOR) / SD_PRIOR) ** 2, axis=-1)


theta_true = np.log([0.6, 1.6])
y_obs = simulate(theta_true) + SIGMA * rng.standard_normal(len(T))

# %% [markdown]
# Before anything is learned, the reference: the exact posterior of the
# observed data, on a $201 \times 201$ grid over $\pm 3$ prior standard
# deviations (@sec-bayes-theorem). The function takes the simulator as an
# argument, so that it can later use a surrogate instead.

# %%
g1 = THETA_PRIOR[0] + np.linspace(-1.5, 1.5, 201)
g2 = THETA_PRIOR[1] + np.linspace(-1.5, 1.5, 201)
GRID = np.stack(np.meshgrid(g1, g2, indexing="ij"), axis=-1)


def grid_posterior(sim, y: np.ndarray) -> np.ndarray:
    """Normalised posterior weights on GRID for data y."""
    log_post = -0.5 * np.sum(((sim(GRID) - y) / SIGMA) ** 2, axis=-1)
    log_post += log_prior(GRID)
    w = np.exp(log_post - log_post.max())
    return w / w.sum()


def grid_moments(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.einsum("ij,ijk->k", w, GRID)
    sd = np.sqrt(np.einsum("ij,ijk->k", w, (GRID - mean) ** 2))
    return mean, sd


post_exact = grid_posterior(simulate, y_obs)
mean_exact, sd_exact = grid_moments(post_exact)
print("exact posterior mean of theta:", mean_exact.round(3), "sd:", sd_exact.round(3))
print("true theta:                   ", theta_true.round(3))

# %% [markdown]
# The surrogate maps $\theta$ to the 8 noise-free predictions. Its network
# has two hidden layers of width 32 with $\tanh$ activations, its inputs
# are standardised by the prior, and it is trained by Adam
# [@kingma2015] on the mean squared error of @eq-surrogate, full batch,
# with the training loop compiled by `jax.lax.scan`. We train it on 50 and
# on 400 prior draws and test both on 500 further draws.


# %%
def init_mlp(key: jax.Array, sizes: list[int]) -> list[tuple[jax.Array, jax.Array]]:
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        (jax.random.normal(k, (n_out, n_in)) / np.sqrt(n_in), jnp.zeros(n_out))
        for k, n_in, n_out in zip(keys, sizes[:-1], sizes[1:], strict=True)
    ]


def mlp(params: list, x: jax.Array) -> jax.Array:
    for w, b in params[:-1]:
        x = jnp.tanh(w @ x + b)
    w, b = params[-1]
    return w @ x + b


def train(params: list, loss, steps: int, lr: float) -> tuple[list, jax.Array]:
    """Full-batch Adam, compiled as one scan over the steps."""
    opt = optax.adam(lr)

    def step(carry, _):
        p, state = carry
        value, grad = jax.value_and_grad(loss)(p)
        updates, state = opt.update(grad, state)
        return (optax.apply_updates(p, updates), state), value

    run = jax.jit(lambda p, s: jax.lax.scan(step, (p, s), None, length=steps))
    (params, _), losses = run(params, opt.init(params))
    return params, losses


def train_surrogate(n_sim: int):
    theta = draw_prior(n_sim)
    targets = jnp.asarray(simulate(theta))
    inputs = jnp.asarray((theta - THETA_PRIOR) / SD_PRIOR)

    def loss(p):
        return jnp.mean((jax.vmap(lambda u: mlp(p, u))(inputs) - targets) ** 2)

    params, _ = train(
        init_mlp(jax.random.PRNGKey(0), [2, 32, 32, len(T)]), loss, 3000, 5e-3
    )
    net = jax.jit(jax.vmap(lambda u: mlp(params, u)))

    def surrogate(theta: np.ndarray) -> np.ndarray:
        u = ((theta - THETA_PRIOR) / SD_PRIOR).reshape(-1, 2)
        return np.asarray(net(jnp.asarray(u))).reshape(*theta.shape[:-1], len(T))

    return surrogate


theta_test = draw_prior(500)
y_test = simulate(theta_test)
trained = {n: train_surrogate(n) for n in (50, 400)}
for n, sur in trained.items():
    rmse = np.sqrt(np.mean((sur(theta_test) - y_test) ** 2))
    print(f"n_sim = {n:3d}: test RMSE = {rmse:.4f} = {rmse / SIGMA:.2f} sigma")

# %% [markdown]
# Eight times more simulations reduce the test error about fourfold. With
# 50 simulations the surrogate is off by about the measurement noise,
# with 400 by a fraction of it. Whether either is good enough depends on
# what it is used for.
#
# ## How accurate must a surrogate be? {#sec-surrogate-error}
#
# A surrogate used in a likelihood replaces $\hat y$ by $\hat
# y_\mathrm{sur} = \hat y + \delta$, with a surrogate error $\delta(\theta)$.
# For Gaussian noise, the standardised residuals of @sec-gaussian-ml
# become
#
# $$
# \chi_i = \frac{\hat y_i + \delta_i - y_i}{\sigma_i} ,
# $$
#
# so the surrogate error enters exactly like a systematic error of the
# model. If $\delta_i \ll \sigma_i$, it is lost in the noise. If it is
# comparable to $\sigma_i$, it shifts the fit and the posterior by an
# amount comparable to their width, and nothing in the result reveals
# this. A surrogate's test error should therefore be judged in units of
# the measurement noise, not of the outputs. Where it can't be made small
# enough, its variance can be added to the noise variance, which widens
# the posterior instead of biasing it; Gaussian-process emulators provide
# that variance directly [@kennedy2001].
#
# @fig-surrogate-posterior shows the effect. Both surrogates give a
# posterior close to the exact one; the one trained on 50 simulations,
# whose error is about $\sigma$, is visibly displaced.


# %%
# | label: fig-surrogate-posterior
# | fig-cap: "Posterior of the log rate constants for the observed data, computed on a grid with the exact model (filled) and with the surrogates trained on 50 (dashed) and 400 (solid) simulations. Contours enclose 50 % and 95 % of the posterior mass; the cross marks the true parameters."
def mass_levels(w: np.ndarray, masses=(0.95, 0.5)) -> list[float]:
    """Density levels whose superlevel sets hold the given posterior mass."""
    sorted_w = np.sort(w.ravel())[::-1]
    cum = np.cumsum(sorted_w)
    return [sorted_w[np.searchsorted(cum, m)] for m in masses]


fig, ax = plt.subplots(figsize=(5, 3.8), layout="constrained")
ax.contourf(
    g1, g2, post_exact.T, levels=[*mass_levels(post_exact), 1], colors=["0.85", "0.6"]
)
for n, ls in ((50, "--"), (400, "-")):
    w = grid_posterior(trained[n], y_obs)
    ax.contour(g1, g2, w.T, levels=mass_levels(w), colors=f"C{n // 400}", linestyles=ls)
    ax.plot(
        [], [], f"C{n // 400}", ls=ls, label=rf"surrogate, $n_\mathrm{{sim}} = {n}$"
    )
ax.plot(*theta_true, "kx", ms=8)
ax.set(xlim=(-0.75, -0.25), ylim=(0.3, 0.65), xlabel=r"$\theta_1 = \log k_1$")
ax.set(ylabel=r"$\theta_2 = \log k_2$")
ax.legend(loc="lower right", fontsize=8)
plt.show()

# %% [markdown]
# **Surrogates inside a model.** A surrogate can also replace part of a
# model rather than all of it. A typical case is a subnetwork whose
# internal state is not of interest: its steady-state fluxes, learned as a
# function of the concentrations at its boundary, enter the rest of the
# model like a single reaction. This is the reduction of
# @sec-timescales with a learned slow manifold in place of a derived one,
# and it inherits that reduction's validity condition: the subnetwork
# must relax much faster than the rest of the model, otherwise its
# internal state carries memory that the surrogate doesn't have
# (@sec-markov). On top comes the surrogate's own error, which enters the
# model's right-hand side, and its domain: the boundary concentrations
# must stay where the surrogate was trained. @sec-surrogates-mxlpy builds
# such a model.
#
# ## Simulation-based inference {#sec-sbi}
#
# Everything so far, and all of @sec-bayesian, assumes that the
# likelihood $\operatorname{pr}(y \mid p)$ can be evaluated. For an ODE
# model with Gaussian noise it can. For many models it can't: a stochastic
# simulation of a reaction network [@gillespie1977] produces samples of
# trajectories, but the probability of a given trajectory is an integral
# over all random event sequences that could have led to it; the same
# holds for models with random initial conditions, cell-to-cell
# variability, or noise processes that act inside the dynamics. What is
# always available is a *simulator*: a program that, given $p$, draws a
# data set $y \sim \operatorname{pr}(y \mid p)$.
#
# *Simulation-based* (or *likelihood-free*) inference infers parameters
# from the simulator alone [@cranmer2020]. All its methods start from the
# same observation: drawing $p^{[i]}$ from the prior and then $y^{[i]}$ from
# the simulator gives samples $(p^{[i]}, y^{[i]})$ of the joint
# distribution $\operatorname{pr}(p, y) = \operatorname{pr}(y \mid p)
# \operatorname{pr}(p)$, and the posterior is that joint distribution
# conditioned on $y$ equal to the observed data.
#
# ### Approximate Bayesian computation {#sec-abc}
#
# The most direct way to condition on the data is to keep only the
# samples whose simulated data are close to it. *Rejection ABC*
# [@beaumont2002] draws $p^{[i]}$ from the prior, simulates $y^{[i]}$, and
# accepts $p^{[i]}$ if
#
# $$
# \bigl\lVert y^{[i]} - y \bigr\rVert \le \epsilon_\mathrm{ABC} .
# $$ {#eq-abc}
#
# The accepted samples follow the posterior given that the data lie
# within $\epsilon_\mathrm{ABC}$ of $y$, which tends to the true
# posterior as $\epsilon_\mathrm{ABC} \to 0$. The catch is the
# acceptance rate. The simulated data contain their own noise, so even at
# the true parameters $\lVert y^{[i]} - y \rVert$ is typically about
# $\sigma \sqrt{2 n_y}$, and the probability of landing within a small
# ball around $y$ falls exponentially with the dimension $n_y$. In
# practice the data are first reduced to a few *summary statistics*,
# which is a loss of information unless the summaries are sufficient,
# and $\epsilon_\mathrm{ABC}$ is chosen as a quantile of the distances.
# Rejection ABC for our example, with all 8 data points and $10^5$
# simulations, of which the closest 0.5 % are kept:

# %%
theta_abc = draw_prior(100_000)
y_abc = simulate(theta_abc) + SIGMA * rng.standard_normal((len(theta_abc), len(T)))
dist = np.linalg.norm(y_abc - y_obs, axis=1)
eps_abc = np.quantile(dist, 0.005)
accepted = theta_abc[dist <= eps_abc]
print(
    f"epsilon = {eps_abc / (SIGMA * np.sqrt(2 * len(T))):.2f} sigma sqrt(2 n_y), {len(accepted)} accepted"
)
print("ABC posterior sd:  ", accepted.std(axis=0).round(3))
print("exact posterior sd:", sd_exact.round(3))

# %% [markdown]
# 500 samples from $10^5$ simulations, and the tolerance is still three
# quarters of the typical distance at the true parameters, so the ABC
# posterior is markedly wider than the exact one (@fig-npe below).
# Halving the tolerance would cut the acceptance rate by a factor of up
# to $2^{n_y}$, and every new data set needs all the simulations again. MCMC and sequential Monte Carlo variants of ABC
# concentrate the simulations where they are accepted, but don't change
# the dependence on the dimension.
#
# ## Neural posterior estimation {#sec-npe}
#
# Instead of rejecting simulations, *neural posterior estimation* (NPE)
# uses all of them to train a conditional density estimator
# $q_\Theta(\theta \mid y)$: a network that takes a data set and returns a
# probability density over parameters [@papamakarios2016]. It is trained
# by maximising the log density of the parameters that generated each
# simulated data set,
#
# $$
# \mathcal{L}(\Theta) = -\frac{1}{n_\mathrm{sim}} \sum_{i=1}^{n_\mathrm{sim}}
# \log q_\Theta\bigl(\theta^{[i]} \mid y^{[i]}\bigr) .
# $$ {#eq-npe-loss}
#
# Why this recovers the posterior follows from the expectation of the
# loss over the joint distribution. Writing $\operatorname{pr}(\theta, y)
# = \operatorname{pr}(\theta \mid y) \operatorname{pr}(y)$,
#
# $$
# \mathbb{E}_{\theta, y}\bigl[-\log q_\Theta(\theta \mid y)\bigr]
# = \mathbb{E}_y\Bigl[ D_\mathrm{KL}\bigl(\operatorname{pr}(\theta \mid y)
# \,\big\Vert\, q_\Theta(\theta \mid y)\bigr) \Bigr]
# + \mathbb{E}_y\Bigl[\mathbb{E}_{\theta \mid y}\bigl[-\log \operatorname{pr}(\theta \mid y)\bigr]\Bigr] ,
# $$ {#eq-npe-kl}
#
# where $D_\mathrm{KL}(a \Vert b) = \mathbb{E}_a[\log a - \log b] \ge 0$ is
# the Kullback–Leibler divergence, zero only if $a = b$. The second term
# doesn't depend on $\Theta$. Minimising @eq-npe-loss therefore minimises
# the divergence between the true and the approximate posterior,
# averaged over all data sets the prior and the simulator can produce. If
# the family $q_\Theta$ contains the true posterior and the network is
# trained to the optimum on enough simulations, $q_\Theta(\theta \mid y)$
# *is* the posterior, for every $y$. No likelihood is ever evaluated; the
# simulator is only run forwards.
#
# The family $q_\Theta$ decides how far this goes. The simplest is a
# Gaussian whose mean $\mu_\Theta(y)$ and covariance $\Sigma_\Theta(y)$
# are network outputs; the covariance is parametrised by a lower
# triangular Cholesky factor with positive diagonal, so that it is always
# valid. Mixtures of Gaussians [mixture density networks, @bishop1994]
# represent skewed and multimodal posteriors, and normalising flows
# [@papamakarios2021], invertible networks that transform a Gaussian into
# almost any density, are the standard choice today.
#
# **Amortisation.** All the simulation cost is paid before any data are
# seen, and evaluating $q_\Theta$ for a new data set is one forward pass.
# The inference is *amortised* over all data sets the model can produce:
# useful when the same model is fitted to many data sets, such as
# repeated experiments, many cells or many patients, or when it has to
# answer in real time. The price is that the network has to learn the
# posterior for every plausible $y$, including the many that will never
# be observed. *Sequential* NPE [@greenberg2019] trades amortisation for
# efficiency: it draws later rounds of simulations from the current
# posterior estimate for one data set instead of from the prior, and
# corrects the resulting bias in the loss.
#
# For the chain we train a Gaussian NPE. The network takes the 8 data
# points (standardised over the training set), has two hidden layers of
# width 32, and returns 5 numbers: the two means, and the two log
# diagonal entries and the off-diagonal entry of the Cholesky factor. The
# training set is 3000 prior draws with one noisy simulated data set each.

# %%
n_sim = 3000
theta_train = draw_prior(n_sim)
y_train = simulate(theta_train) + SIGMA * rng.standard_normal((n_sim, len(T)))
y_mean, y_sd = y_train.mean(axis=0), y_train.std(axis=0)


def npe_gaussian(params: list, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Mean and Cholesky factor of q(theta | y)."""
    out = mlp(params, (y - y_mean) / y_sd)
    mu = THETA_PRIOR + SD_PRIOR * out[:2]
    chol = SD_PRIOR * jnp.array([[jnp.exp(out[2]), 0.0], [out[3], jnp.exp(out[4])]])
    return mu, chol


def npe_loss(params: list) -> jax.Array:
    def neg_log_q(y, theta):
        mu, chol = npe_gaussian(params, y)
        z = jax.scipy.linalg.solve_triangular(chol, theta - mu, lower=True)
        return 0.5 * z @ z + jnp.sum(jnp.log(jnp.diag(chol)))  # up to a constant

    return jnp.mean(jax.vmap(neg_log_q)(jnp.asarray(y_train), jnp.asarray(theta_train)))


npe_params, npe_losses = train(
    init_mlp(jax.random.PRNGKey(1), [len(T), 32, 32, 5]), npe_loss, 2000, 5e-3
)
posterior_npe = jax.jit(jax.vmap(lambda y: npe_gaussian(npe_params, y)))

mu_obs, chol_obs = (np.asarray(a[0]) for a in posterior_npe(jnp.asarray(y_obs[None])))
print(
    "NPE mean:",
    mu_obs.round(3),
    "sd:",
    np.sqrt(np.diag(chol_obs @ chol_obs.T)).round(3),
)
print("exact:   ", mean_exact.round(3), "sd:", sd_exact.round(3))

# %% [markdown]
# For the observed data, the NPE posterior is close to the exact one,
# with an error in the mean that is small against the posterior's width.
# Because the estimator is amortised, two further data sets, generated
# from quite different parameters, cost nothing but a forward pass each
# (@fig-npe).


# %%
# | label: fig-npe
# | fig-cap: "Posteriors for three data sets: exact (filled, 50 % and 95 % mass) and Gaussian NPE (ellipses, 50 % and 95 %); crosses mark the parameters that generated the data. Left, the observed data, with the 500 samples accepted by rejection ABC from $10^5$ simulations (dots). The NPE was trained once; each posterior is one evaluation of the network."
def ellipse(mu: np.ndarray, chol: np.ndarray, mass: float) -> np.ndarray:
    r = np.sqrt(stats.chi2.ppf(mass, df=2))
    phi = np.linspace(0, 2 * np.pi, 100)
    return mu[:, None] + r * chol @ np.stack([np.cos(phi), np.sin(phi)])


theta_sets = [theta_true, np.log([0.3, 3.0]), np.log([0.8, 2.6])]
y_sets = [y_obs] + [
    simulate(th) + SIGMA * rng.standard_normal(len(T)) for th in theta_sets[1:]
]
mus, chols = (np.asarray(a) for a in posterior_npe(jnp.asarray(np.array(y_sets))))

fig, axs = plt.subplots(1, 3, figsize=(9, 3.2), layout="constrained")
for ax, th, y, mu, chol in zip(axs, theta_sets, y_sets, mus, chols, strict=True):
    w = grid_posterior(simulate, y)
    ax.contourf(g1, g2, w.T, levels=[*mass_levels(w), 1], colors=["0.85", "0.6"])
    for mass in (0.95, 0.5):
        ax.plot(*ellipse(mu, chol, mass), "C1")
    ax.plot(*th, "kx", ms=8)
    m, s = grid_moments(w)
    ax.set(
        xlim=(m[0] - 5 * s[0], m[0] + 5 * s[0]), ylim=(m[1] - 5 * s[1], m[1] + 5 * s[1])
    )
    ax.set(xlabel=r"$\theta_1$")
axs[0].plot(*accepted.T, "C0.", ms=2, alpha=0.4, zorder=0)
axs[0].set(ylabel=r"$\theta_2$")
plt.show()

# %% [markdown]
# ### Point estimates {#sec-npe-point}
#
# A network trained to predict the parameters themselves, by regression
# of $\theta^{[i]}$ on $y^{[i]}$, is the special case of a point estimate.
# The same argument as for @eq-npe-kl tells what it learns. The squared
# error $\mathbb{E}_{\theta, y}\lVert \mathrm{NN}_\Theta(y) - \theta
# \rVert^2$ is minimised by the conditional mean, so a regression with a
# squared loss estimates the posterior mean $\mathbb{E}[\theta \mid y]$;
# the absolute error is minimised componentwise by the conditional median,
# so a regression with an absolute loss estimates the posterior medians.
# Such amortised point estimates are cheap and robust, and they make good
# summary statistics for ABC [@fearnhead2012]. They carry no
# uncertainty, so they are only as informative as the posterior is
# narrow: where the data leave a parameter unidentified
# (@sec-identifiability), the regression returns its prior mean and
# gives no sign that it has done so.
#
# ## Checking an amortised posterior {#sec-npe-calibration}
#
# Simulation-based posteriors can be wrong in ways that the training loss
# doesn't show: too few simulations, too small a network, or an
# approximating family too narrow for the true posterior. For a single
# data set there is no reference to compare with, but over many data sets
# there is a simple test. If the data are simulated from the prior and
# the simulator, the true parameters are a draw from the exact posterior
# of their own data, so every credible interval at level $q$ must contain
# the true parameter in a fraction $q$ of simulated data sets. This is
# *simulation-based calibration* [@talts2018]; it costs one posterior
# evaluation per test data set, which an amortised estimator provides for
# free. @fig-npe-calibration checks the central intervals of both
# marginals on 1000 fresh simulations.

# %%
# | label: fig-npe-calibration
# | fig-cap: "Calibration of the NPE on 1000 simulated data sets: fraction of data sets whose true parameter lies in the central marginal credible interval of the NPE posterior, against the nominal level. A calibrated estimator follows the diagonal; points below it mean overconfident intervals."
theta_cal = draw_prior(1000)
y_cal = simulate(theta_cal) + SIGMA * rng.standard_normal((1000, len(T)))
mu_cal, chol_cal = (np.asarray(a) for a in posterior_npe(jnp.asarray(y_cal)))
sd_cal = np.sqrt(np.einsum("nij,nij->ni", chol_cal, chol_cal))
z_cal = np.abs(theta_cal - mu_cal) / sd_cal
levels = np.linspace(0.05, 0.95, 19)
coverage = np.array(
    [np.mean(z_cal < stats.norm.ppf(0.5 + q / 2), axis=0) for q in levels]
)

fig, ax = plt.subplots(figsize=(4, 3.5), layout="constrained")
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.plot(levels, coverage[:, 0], "C0o-", ms=3, label=r"$\theta_1$")
ax.plot(levels, coverage[:, 1], "C1s-", ms=3, label=r"$\theta_2$")
ax.set(xlabel="nominal level", ylabel="empirical coverage")
ax.legend()
plt.show()
print("coverage of the 95 % intervals:", coverage[-1].round(3))

# %% [markdown]
# The toy estimator is close to calibrated but slightly overconfident:
# its 95 % intervals contain the truth a little less often than they
# should. More simulations, longer training, or a richer family would
# close the gap. Calibration is necessary, not sufficient: the prior
# itself is perfectly calibrated and ignores the data. It is therefore
# checked together with how much narrower than the prior the posteriors
# are, and, where possible, with exact posteriors for a few data sets as
# in @fig-npe.
#
# Two failures are outside what calibration on simulated data can detect.
# **Data the simulator can't produce**: an observed data set far from
# all training data is an input on which the network extrapolates
# (@sec-node), and its posterior can be confidently wrong. Checking that
# the observed data, or their summaries, fall within the cloud of
# simulated ones guards against it. **Misspecification**: if the model is
# wrong, the exact posterior is already the posterior of the wrong model,
# and NPE inherits that; posterior predictive checks of the residuals
# (@sec-residuals) apply as for any fit.
#
# ## Surrogates and NPE in MxlPy {#sec-surrogates-mxlpy}
#
# **Surrogates.** A surrogate in MxlPy is an object with named `args`
# and `outputs` that is added to a model with `add_surrogate`, like a
# reaction or a derived quantity. Outputs that are given a stoichiometry
# act as reactions, all others as derived quantities. The QSS surrogates
# of @sec-qss-mxlpy wrap a Python function; the learned ones wrap a
# trained model:
#
# - `surrogates.poly.train(feature, target, series=..., degrees=...)`
#   fits a polynomial series (power, Chebyshev, Legendre, Laguerre or
#   Hermite) of one feature to one target for each degree in `degrees`,
#   and keeps the degree with the lowest AIC (@sec-information-criteria).
#   The AIC is computed with unit residual variance, so it suits targets
#   whose errors are of order one; for other scales, pass the degree
#   directly. It returns the surrogate and a table of the error and score
#   per degree.
# - `surrogates.torch.train(features, targets, epochs, ...)` trains a
#   network on data frames of features and targets, with mini-batches,
#   any `torch` module as `model` (default: two hidden layers of 50
#   ReLU units) and the mean absolute error as default `loss_fn`.
#   `surrogates.torch.Trainer` does the same in resumable steps.
#   `surrogates.keras` and `surrogates.equinox` provide the same functions
#   for Keras and Equinox networks.
# - `surrogate.save(path)` and `surrogates.load(path)` store and restore
#   trained surrogates in each backend's native format.
#
# As an example, a substrate S is supplied at a constant rate $k_\mathrm{in}$
# and consumed by a subnetwork $S \to I \to P$ in which the intermediate
# inhibits its own production,
#
# $$
# v_1 = \frac{V_1 S}{K_1 + S} \, \frac{1}{1 + I / K_i}, \qquad
# v_2 = \frac{V_2 I}{K_2 + I},
# $$
#
# and P is removed with rate constant $k_\mathrm{out}$. We replace the
# subnetwork by its steady-state flux as a function of S. The training
# data come from a steady-state scan of the subnetwork alone, with S as a
# parameter, over the range that S will visit.

# %%
import contextlib
import io
from functools import partial

import pandas as pd
import torch
from mxlpy import Model, Simulator, fns, scan, surrogates

SUB_PARS = {"V1": 5.0, "K1": 2.0, "Ki": 0.5, "V2": 5.0, "K2": 1.0}
OUTER_PARS = {"k_in": 1.0, "k_out": 0.5}


def v_inhibited(s: float, i: float, vmax: float, km: float, ki: float) -> float:
    return vmax * s / (km + s) / (1 + i / ki)


def add_subnetwork(model: Model, stoich_s: dict[str, float]) -> Model:
    return model.add_reaction(
        "v1",
        v_inhibited,
        args=["S", "I", "V1", "K1", "Ki"],
        stoichiometry=stoich_s | {"I": 1},
    ).add_reaction(
        "v2",
        fns.michaelis_menten_1s,
        args=["I", "V2", "K2"],
        stoichiometry={"I": -1} | ({"P": 1} if stoich_s else {}),
    )


def subnetwork() -> Model:
    """The subnetwork alone, with S as a parameter."""
    model = Model().add_parameters(SUB_PARS | {"S": 1.0}).add_variables({"I": 0.0})
    return add_subnetwork(model, {})


def add_outer(model: Model) -> Model:
    return model.add_reaction(
        "v_in", fns.constant, args=["k_in"], stoichiometry={"S": 1}
    ).add_reaction(
        "v3", fns.mass_action_1s, args=["P", "k_out"], stoichiometry={"P": -1}
    )


def full_model() -> Model:
    model = Model().add_parameters(SUB_PARS | OUTER_PARS)
    model.add_variables({"S": 0.0, "I": 0.0, "P": 0.0})
    return add_outer(add_subnetwork(model, {"S": -1}))


def reduced_model(surrogate) -> Model:
    model = Model().add_parameters(OUTER_PARS).add_variables({"S": 0.0, "P": 0.0})
    model.add_surrogate(
        "subnetwork",
        surrogate,
        args=["S"],
        outputs=["j"],
        stoichiometries={"j": {"S": -1, "P": 1}},
    )
    return add_outer(model)


features = pd.DataFrame({"S": np.linspace(0, 4, 21)})
with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
    ss_scan = scan.steady_state(subnetwork(), to_scan=features, parallel=False)
targets = ss_scan.fluxes.loc[:, ["v2"]].rename(columns={"v2": "j"})

poly_surrogate, poly_info = surrogates.poly.train(features["S"], targets["j"])
poly_info[["error", "score"]].T.round(4)

# %% [markdown]
# The steady-state flux stays below 2 and its polynomial
# approximations err by hundredths, so with unit variance the AIC
# penalty dominates and the straight line wins, although the error table
# says that higher degrees fit far better. We pass the degree instead,
# and train a small network for comparison, toy-sized again: two hidden
# layers of 16 $\tanh$ units, 1000 full-batch epochs.

# %%
poly_surrogate, _ = surrogates.poly.train(features["S"], targets["j"], degrees=[5])

torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 16),
    torch.nn.Tanh(),
    torch.nn.Linear(16, 16),
    torch.nn.Tanh(),
    torch.nn.Linear(16, 1),
)
with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
    torch_surrogate, torch_loss = surrogates.torch.train(
        features=features,
        targets=targets,
        epochs=1000,
        model=net,
        optimizer_cls=partial(torch.optim.Adam, lr=1e-2),
    )
print(f"final training loss (mean absolute error): {torch_loss.iloc[-1]:.4f}")

# %%
# | label: fig-surrogate-mxlpy
# | fig-cap: "The feedback-inhibited subnetwork replaced by surrogates of its steady-state flux. Left: training data from the steady-state scan and the polynomial (degree 5) and network surrogates. Right: the full model (lines) and the reduced models with the polynomial (dashed) and network (dotted) surrogates. The reduced models miss the short initial phase in which the intermediate fills up, and then follow the full model."
time_points = np.linspace(0, 15, 151)
results = {
    name: Simulator(model)
    .simulate_time_course(time_points)
    .get_result()
    .unwrap_or_err()
    .variables
    for name, model in (
        ("full", full_model()),
        ("polynomial", reduced_model(poly_surrogate)),
        ("network", reduced_model(torch_surrogate)),
    )
}

s_fine = np.linspace(0, 4, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
ax1.plot(features["S"], targets["j"], "ko", ms=4, label="steady-state scan")
ax1.plot(s_fine, poly_surrogate.predict_raw(s_fine), "C0--", label="polynomial")
with torch.no_grad():
    net_j = torch_surrogate.model(torch.tensor(s_fine[:, None], dtype=torch.float32))
ax1.plot(s_fine, net_j.numpy()[:, 0], "C1:", label="network")
ax1.set(xlabel="$S$", ylabel="steady-state flux $j(S)$")
ax1.legend(fontsize=8)
for name, ls in (("full", "-"), ("polynomial", "--"), ("network", ":")):
    for var, color in (("S", "C0"), ("P", "C1")):
        ax2.plot(time_points, results[name][var], color=color, ls=ls)
ax2.text(14, 0.8, "$S$", color="C0", va="top")
ax2.text(14, 2.05, "$P$", color="C1", va="bottom")
ax2.set(xlabel="time", ylabel="concentration")
plt.show()

# %% [markdown]
# The steady state of the full model sits at $S$ around 0.86, where the
# flux curve is flat: $j(S^*) = k_\mathrm{in}$, so an error $\delta$ in
# the surrogate's flux moves the steady state by about $\delta /
# j'(S^*)$. A flat flux curve amplifies surrogate errors in the
# concentrations, while the fluxes, fixed by $k_\mathrm{in}$, are
# insensitive to them. It is a reason to validate a surrogate on the
# quantities the model will be used for, not only on its own outputs.
#
# **Neural posterior estimation.** `npe.torch.train_steady_state(features,
# targets, epochs, ...)` trains a network to predict `targets`, a data
# frame of parameters, from `features`, a data frame with one row of data
# per sample; `estimator.predict` returns the predicted parameters for
# new rows. `npe.torch.train_time_course` does the same for whole time
# courses, read by an LSTM. The default loss is the mean absolute error,
# so by @sec-npe-point the estimators return the posterior medians of
# the parameters given the data, amortised over all data sets. The
# `SteadyStateTrainer` and `TimeCourseTrainer` classes train in resumable
# steps and accept a custom `model` and `loss_fn`. The Keras and Equinox
# backends offer the same functions.
#
# The training set is built with the tools of the earlier chapters:
# `distributions.sample` draws the parameters from the prior (3000
# draws here), and
# `scan.time_course` or `scan.steady_state` simulates them. For the chain,
# despite the name, `train_steady_state` is the right function: its
# features are any fixed-length vector per sample, here the 8 noisy
# measurements of $x_2$. We train on the log parameters, which the
# log-normal prior makes Gaussian.

# %%
from mxlpy import npe
from mxlpy.distributions import LogNormal, sample


def chain_model() -> Model:
    return (
        Model()
        .add_parameters({"k1": 0.5, "k2": 2.0})
        .add_variables({"x1": X1_0, "x2": 0.0})
        .add_reaction(
            "v1",
            fns.mass_action_1s,
            args=["x1", "k1"],
            stoichiometry={"x1": -1, "x2": 1},
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["x2", "k2"], stoichiometry={"x2": -1}
        )
    )


prior_samples = sample(
    {
        "k1": LogNormal(mean=THETA_PRIOR[0], sigma=SD_PRIOR),
        "k2": LogNormal(mean=THETA_PRIOR[1], sigma=SD_PRIOR),
    },
    n=3000,
    rng=np.random.default_rng(2),
)
with contextlib.redirect_stderr(io.StringIO()):
    courses = scan.time_course(
        chain_model(),
        to_scan=prior_samples,
        time_points=np.concatenate([[0.0], T]),
        parallel=False,
    )
columns = [f"x2({t:.2f})" for t in T]
npe_features = pd.DataFrame(
    courses.variables["x2"].unstack().loc[:, T].to_numpy()
    + SIGMA * rng.standard_normal((len(prior_samples), len(T))),
    columns=columns,
)

torch.manual_seed(0)
with contextlib.redirect_stderr(io.StringIO()):
    estimator, npe_loss_history = npe.torch.train_steady_state(
        features=npe_features,
        targets=np.log(prior_samples),
        epochs=100,
        batch_size=100,
        optimizer_cls=partial(torch.optim.Adam, lr=3e-3),
    )

# %% [markdown]
# For the three data sets of @fig-npe, the estimator's medians against
# those of the exact posterior on the grid, in $\theta$:


# %%
def grid_median(w: np.ndarray) -> np.ndarray:
    marginals = (w.sum(axis=1), w.sum(axis=0))
    return np.array(
        [
            g[np.searchsorted(np.cumsum(m), 0.5)]
            for g, m in zip((g1, g2), marginals, strict=True)
        ]
    )


predicted = estimator.predict(pd.DataFrame(np.array(y_sets), columns=columns))
pd.DataFrame(
    {
        "true": [th[i] for th in theta_sets for i in (0, 1)],
        "exact median": [
            m for y in y_sets for m in grid_median(grid_posterior(simulate, y))
        ],
        "exact sd": [
            sd for y in y_sets for sd in grid_moments(grid_posterior(simulate, y))[1]
        ],
        "MxlPy NPE": predicted.to_numpy().ravel(),
    },
    index=pd.MultiIndex.from_product(
        [["data set 1", "data set 2", "data set 3"], ["θ1", "θ2"]]
    ),
).round(3)

# %% [markdown]
# The estimates agree with the exact medians to within less than one
# posterior standard deviation, after one training on 3000 simulations
# (of the same toy size as before). The trainers accept any network and
# loss function, so the same machinery also trains a density estimator
# such as the Gaussian NPE of @sec-npe: a network with one output per
# parameter of $q_\Theta$ and the loss of @eq-npe-loss, evaluated
# through the trainer's `model`.
#
# ## Summary
#
# - A surrogate is a regression of model outputs on parameters or inputs,
#   trained on simulations. It is valid where it was trained, and its test
#   error on held-out simulations is what counts.
# - In a likelihood, a surrogate's error acts like a model error. It must
#   be small against the measurement noise, or its variance added to the
#   noise, or posteriors and fits are shifted without warning.
# - A surrogate of a subnetwork's steady-state fluxes is a learned QSS
#   reduction: it needs the subnetwork to be fast, the boundary
#   concentrations to stay in the training range, and a check on the
#   quantities that matter, since errors can be amplified.
# - Simulation-based inference needs only a simulator. Rejection ABC keeps
#   simulations close to the data; it is simple, but its cost grows
#   exponentially with the dimension of the data, and it is repeated for
#   every data set.
# - Neural posterior estimation trains a conditional density
#   $q_\Theta(\theta \mid y)$ on simulated pairs by maximum likelihood,
#   which minimises the expected KL divergence to the true posterior. Once
#   trained, it is amortised: each new data set costs one forward pass.
#   Regression of parameters on data gives the posterior mean (squared
#   loss) or median (absolute loss).
# - Simulation-based calibration checks an amortised posterior on many
#   simulated data sets. It can't detect observed data outside the
#   simulated range, or a wrong model.
# - In MxlPy, `surrogates.poly`, `surrogates.torch` (and the Keras and
#   Equinox backends) train surrogates that `add_surrogate` inserts as
#   reactions or derived quantities; `npe.torch.train_steady_state` and
#   `train_time_course` train amortised parameter estimators on data
#   frames of simulated features and sampled parameters.
#
# **In the MxlPy documentation:** *Mechanistic learning* (*mxl-surrogates*:
# manual and trained surrogates, backends, saving and loading) and
# *Neural posterior estimation* (*mxl-npe*: steady-state and time-course
# estimators, re-entrant training, custom losses).
