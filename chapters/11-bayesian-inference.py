# %% [markdown]
# # Bayesian inference {#sec-bayesian}
#
# A fit returns one parameter vector, the minimiser $\hat p$ of the
# negative log-likelihood (@sec-fitting). It doesn't say how much else
# would fit almost as well. Often a whole region of parameter space
# explains the data within the noise, and which region that is, how it is
# shaped and how it changes with more data is exactly what one wants to
# know before trusting a prediction.
#
# Bayesian inference answers this by treating the parameters themselves as
# uncertain. Before seeing the data, what is known about them is encoded in
# a *prior* distribution. The likelihood of @sec-likelihoods updates it to
# a *posterior* distribution, which assigns every parameter vector a
# probability density given the data. The point estimate becomes a
# distribution, and intervals, correlations and the uncertainty of
# predictions follow from it by integration.
#
# The integrals are the hard part. For all but the smallest models they
# have no closed form, and grids grow exponentially with the number of
# parameters. The practical answer is to draw samples from the posterior
# and replace integrals by averages. This chapter derives Bayes' theorem
# for parameters, discusses the choice of priors, builds the two standard
# samplers by hand (Markov chain Monte Carlo and sequential Monte Carlo),
# shows how to tell whether a sampler has done its job, relates the
# posterior to the profile likelihood, and closes with MxlPy's `fit.mcmc`.
#
# ## Bayes' theorem for parameters {#sec-bayes-theorem}
#
# Let $\operatorname{pr}(p)$ be the prior density of the parameters and
# $\operatorname{pr}(y \mid p)$ the likelihood (@eq-likelihood). The rules
# of probability give the posterior density
#
# $$
# \operatorname{pr}(p \mid y)
# = \frac{\operatorname{pr}(y \mid p) \operatorname{pr}(p)}
# {\operatorname{pr}(y)}, \qquad
# \operatorname{pr}(y) = \int \operatorname{pr}(y \mid p)
# \operatorname{pr}(p) \, \mathrm{d}p .
# $$ {#eq-bayes}
#
# The denominator, the *evidence* or marginal likelihood, is the
# probability of the data averaged over the prior. It doesn't depend on
# $p$, so it doesn't change the shape of the posterior, and most methods
# never compute it. It matters when models are compared, because it
# measures how well a model predicted the data before its parameters were
# adjusted [@kass1995]. In terms of the negative log-likelihood
# $\mathcal{L}$ of @eq-nll,
#
# $$
# -\log \operatorname{pr}(p \mid y) = \mathcal{L}(p) - \log
# \operatorname{pr}(p) + \text{const} .
# $$ {#eq-log-posterior}
#
# Minimising this gives the *maximum-a-posteriori* (MAP) estimate $\hat
# p_\mathrm{MAP}$: a fit with a penalty, the negative log prior. Penalised
# fits are thus already Bayesian point estimates, as noted for the L1
# penalty in @sec-fit-conditions. A MAP estimate, though, discards what
# the posterior adds. The posterior is summarised by its marginals, the
# densities of single parameters with all others integrated out, and by
# *credible intervals*: an equal-tailed 95 % credible interval runs from
# the 2.5 % to the 97.5 % quantile of a marginal and contains the
# parameter with probability 0.95, given model, prior and data
# [@gelman2013].
#
# With one parameter, everything can be computed on a grid. We take the
# first species of the chain of @sec-fit-objective, $x(t) = x_0 e^{-k_1
# t}$, measured with $\sigma = 0.1$, and compare three priors for $k_1$: a
# uniform density on $[0, 5]$, a log-uniform density on $[0.01, 10]$ (flat
# in $\log k_1$), and an informative log-normal prior centred on $0.2$
# with a standard deviation of $0.5$ in $\log k_1$, as if a literature
# value had suggested a smaller rate. The true value is $k_1 = 0.5$. Weak
# data are three late measurements ($t$ between 4.4 and 6), where $x$ has
# decayed to about the noise level; strong data are all 24.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

T = np.linspace(0.25, 6.0, 24)
P_TRUE = np.array([0.5, 2.0])  # k1, k2
X0 = 2.0
SIGMA = np.array([0.1, 0.01])  # noise of x and y


def chain(p: np.ndarray, t: np.ndarray = T) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form x(t) and y(t) of the chain x -> y -> 0.

    `p` has shape (..., 2); both outputs have shape (..., len(t)).
    """
    k1, k2 = p[..., :1], p[..., 1:]
    d = k2 - k1
    with np.errstate(all="ignore"):  # k1 = k2 has the limit t; overflow at extreme p
        frac = np.where(np.abs(d) > 1e-9, -np.expm1(-d * t) / d, t)
        return X0 * np.exp(-k1 * t), X0 * k1 * np.exp(-k1 * t) * frac


x_true, y_true = chain(P_TRUE)
noise = np.random.default_rng(3).standard_normal((2, T.size))
data_x, data_y = x_true + SIGMA[0] * noise[0], y_true + SIGMA[1] * noise[1]

k1_grid = np.linspace(1e-3, 10.0, 20000)
priors_k1 = {
    "uniform": stats.uniform(0, 5).pdf(k1_grid),
    "log-uniform": stats.loguniform(0.01, 10).pdf(k1_grid),
    "log-normal": stats.lognorm(s=0.5, scale=0.2).pdf(k1_grid),
}
subsets = {"3 late data points": [16, 19, 23], "all 24 data points": slice(None)}


def x_nll(k1: np.ndarray, idx: list[int] | slice) -> np.ndarray:
    pred = X0 * np.exp(-k1[:, None] * T[idx])
    return 0.5 * np.sum(((pred - data_x[idx]) / SIGMA[0]) ** 2, axis=1)


def normalise(log_density: np.ndarray, grid: np.ndarray) -> np.ndarray:
    density = np.exp(log_density - log_density.max())
    return density / np.trapezoid(density, grid)


# %%
# | label: fig-prior-influence
# | fig-cap: "Posterior of $k_1$ from measurements of $x$ under three priors (dashed: the priors, scaled to the plot; the grid extends beyond the plotted range to the end of each prior). With three late data points (left), the data exclude small $k_1$ but not large ones, since any fast decay explains measurements close to zero. The posteriors differ in this upper tail: the log-normal prior cuts it off and pulls the posterior towards 0.2, and even the two flat priors disagree on it. With all 24 data points (right), the likelihood dominates and all three posteriors nearly coincide around the true value (dotted)."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained", sharey=True)
posteriors_k1 = {}
for ax, (title, idx) in zip(axs, subsets.items(), strict=True):
    nll = x_nll(k1_grid, idx)
    for i, (name, prior) in enumerate(priors_k1.items()):
        with np.errstate(divide="ignore"):
            post = normalise(-nll + np.log(prior), k1_grid)
        posteriors_k1[title, name] = post
        ax.plot(k1_grid, post, color=f"C{i}", label=name)
        ax.plot(k1_grid, prior / prior.max() * 3, color=f"C{i}", ls="--", lw=0.8)
    ax.axvline(P_TRUE[0], color="k", ls=":", lw=1)
    ax.set(xlabel="$k_1$", title=title, xlim=(0, 1.5))
axs[0].set_ylabel("posterior density")
axs[0].legend(frameon=False)
plt.show()

# %% [markdown]
# The prior matters when the data are weak and fades as they accumulate:
# the likelihood is a product over data points and sharpens with every
# one, while the prior stays fixed. This is the reassuring side of
# Bayesian inference. The other side is that, with weak data, the
# posterior is partly an assertion of the modeller, and it should be
# reported as such.
#
# ## Priors and parametrisation {#sec-priors}
#
# Priors come from what is known independently of the data: physical
# constraints (rate constants are positive), plausible ranges (a binding
# constant between nanomolar and millimolar), or earlier measurements and
# databases (a $K_m$ from BRENDA, with a spread reflecting how much the
# value varies between organisms and assay conditions). For kinetic
# parameters, a log-normal prior is the usual choice. It enforces
# positivity and expresses uncertainty as a factor ("within a factor of
# three, probably") rather than as an additive error.
#
# "Uninformative" priors are less innocent than they look. A density that
# is flat in $p$ is not flat in $\theta = \log p$ (@sec-fit-transform):
# for any change of variables, densities pick up the Jacobian
# determinant,
#
# $$
# \operatorname{pr}_\theta(\theta) = \operatorname{pr}_p\bigl(e^\theta\bigr)
# \, \prod_{j=1}^{m} e^{\theta_j} ,
# $$ {#eq-change-of-variables}
#
# so a prior that is uniform on $[0, 5]$ puts 90 % of its mass on $k_1 >
# 0.5$, and only a sliver on the decades below. The log-uniform prior
# spreads mass evenly over decades instead. Neither is "no information";
# they are different statements, and with weak data the posterior inherits
# the difference. Flat priors on unbounded ranges are *improper*: they
# don't integrate to one. Their posterior can still be proper when the
# likelihood decays fast enough, but not along directions that the data
# don't constrain (@sec-posterior-profile), and they make the evidence
# meaningless.
#
# @eq-change-of-variables also shows that the MAP estimate is not a
# property of the posterior alone. The mode of a density moves under a
# nonlinear change of variables, because the Jacobian reweights the
# neighbourhood of every point. Quantiles don't move: the median of $\log
# k_1$ is the logarithm of the median of $k_1$, and so are the bounds of
# equal-tailed credible intervals. For the three-point posterior under the
# log-normal prior above:

# %%
post = posteriors_k1["3 late data points", "log-uniform"]
cdf = np.cumsum(post) / np.sum(post)
log_k1_density = post * k1_grid  # the same posterior as a density of log k1
pd.Series(
    {
        "MAP in k1": k1_grid[np.argmax(post)],
        "MAP in log k1": k1_grid[np.argmax(log_k1_density)],
        "posterior mean": np.trapezoid(k1_grid * post, k1_grid),
        "posterior median": np.interp(0.5, cdf, k1_grid),
        "2.5 % quantile": np.interp(0.025, cdf, k1_grid),
        "97.5 % quantile": np.interp(0.975, cdf, k1_grid),
    },
    name="k1",
).round(3)

# %% [markdown]
# The posterior under the log-uniform prior is skewed, with a long tail
# towards large $k_1$. Its mode in $k_1$ and its mode in $\log k_1$
# differ, as @eq-change-of-variables predicts. Both lie below the
# median, and the mean, dragged upwards by the tail, lies far above all
# three. A single number hides most of this; the quantiles are the
# safer summary, and they don't depend on the parametrisation.
#
# ## Markov chain Monte Carlo {#sec-mcmc}
#
# A grid over $m$ parameters needs $G^m$ evaluations of the likelihood,
# each a simulation. Beyond two or three parameters, the only practical
# route is to draw samples $p^{[1]}, p^{[2]}, \dots$ whose distribution is
# the posterior, and to estimate every posterior expectation by an
# average over them. *Markov chain Monte Carlo* (MCMC) generates such
# samples as a random walk whose steps are designed so that the walk spends
# time in each region in proportion to its posterior probability
# [@gelman2013].
#
# The *Metropolis–Hastings algorithm* [@metropolis1953; @hastings1970]
# proposes a new point $p'$ from a proposal density $q(p' \mid p)$ around
# the current point and accepts it with probability
#
# $$
# \alpha_\mathrm{MH}(p, p') = \min\left(1,
# \frac{\operatorname{pr}(p' \mid y) \, q(p \mid p')}
# {\operatorname{pr}(p \mid y) \, q(p' \mid p)}\right) .
# $$ {#eq-metropolis-hastings}
#
# If the proposal is rejected, the chain stays where it is, and the
# current point is counted again. The acceptance probability makes the
# chain satisfy *detailed balance*: in the stationary state, the
# probability flow from $p$ to $p'$ equals that back. Then the posterior
# is a stationary distribution of the chain, and under mild conditions
# (every region can be reached) the chain converges to it from any start.
# Only a *ratio* of posterior densities enters, so the evidence cancels:
# MCMC needs only the right-hand side of @eq-log-posterior. For a
# symmetric proposal such as a Gaussian random walk, $q(p' \mid p) = q(p
# \mid p')$ and the ratio reduces to that of the posteriors.
#
# MCMC is exact only in the limit of infinitely many steps. In practice
# its samples come with two problems. The chain starts somewhere, not in
# the stationary distribution, so the first part (the *warm-up* or
# burn-in) has to be discarded. And consecutive samples are correlated,
# so $n_d$ draws carry less information than $n_d$ independent samples.
# Both depend on the proposal. Steps that are too small are almost always
# accepted but move slowly; steps that are too large are almost always
# rejected, and the chain stands still.
#
# We sample the posterior of the chain with both species measured (the
# data of @sec-fitting) in $\theta = \log p$, with a log-normal prior
# with median 1 and standard deviation 1 in $\log k$ for both rate
# constants. In $\theta$, that prior is simply a standard normal density,
# with the Jacobian of @eq-change-of-variables already absorbed. We run
# a random-walk Metropolis sampler with an isotropic Gaussian proposal of
# three step sizes, four chains each, all from the same start far from
# the bulk.


# %%
def log_likelihood(theta: np.ndarray) -> np.ndarray:
    """Gaussian log-likelihood of both species for log rate constants theta."""
    x, y = chain(np.exp(theta))
    with np.errstate(all="ignore"):
        ll = -0.5 * (
            np.sum(((x - data_x) / SIGMA[0]) ** 2, axis=-1)
            + np.sum(((y - data_y) / SIGMA[1]) ** 2, axis=-1)
        )
    return np.where(np.isfinite(ll), ll, -np.inf)


def log_prior(theta: np.ndarray, sd: float = 1.0) -> np.ndarray:
    return -0.5 * np.sum((theta / sd) ** 2, axis=-1)


def log_posterior(theta: np.ndarray) -> np.ndarray:
    return log_likelihood(theta) + log_prior(theta)


def metropolis(
    log_density,
    theta0: np.ndarray,
    n_steps: int,
    chol: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Random-walk Metropolis for several chains at once.

    `theta0` has shape (n_chains, m), the proposal covariance is chol @ chol.T,
    with `chol` of shape (m, m) for all chains or (n_chains, m, m) per chain.
    Returns the draws, shape (n_chains, n_steps, m), and the acceptance rate.
    """
    theta, lp = theta0.copy(), log_density(theta0)
    draws, accepted = np.empty((theta0.shape[0], n_steps, theta0.shape[1])), 0
    for i in range(n_steps):
        step = np.einsum("...ij,...j->...i", chol, rng.standard_normal(theta.shape))
        proposal = theta + step
        lp_new = log_density(proposal)
        accept = np.log(rng.uniform(size=lp.shape)) < lp_new - lp
        theta[accept], lp[accept] = proposal[accept], lp_new[accept]
        draws[:, i] = theta
        accepted += accept.sum()
    return draws, accepted / (n_steps * theta0.shape[0])


N_CHAINS, N_STEPS = 4, 3000
start = np.tile(np.log([0.2, 5.0]), (N_CHAINS, 1))
step_sizes = {"too small (0.002)": 0.002, "tuned (0.05)": 0.05, "too large (1.0)": 1.0}
rwm = {
    name: metropolis(
        log_posterior, start, N_STEPS, h * np.eye(2), np.random.default_rng(1)
    )
    for name, h in step_sizes.items()
}

# %%
# | label: fig-rwm-traces
# | fig-cap: "Traces of $\\log k_2$ for random-walk Metropolis with three proposal step sizes, four chains each from the same start (dotted: the true value). Small steps are nearly always accepted but drift slowly towards the bulk of the posterior; large steps are nearly always rejected, so the chains stand still for hundreds of draws. The tuned proposal reaches the bulk within a few hundred draws and then explores it."
fig, axs = plt.subplots(3, 1, figsize=(7.5, 5.0), layout="constrained", sharex=True)
for ax, (name, (draws, rate)) in zip(axs, rwm.items(), strict=True):
    for c in range(N_CHAINS):
        ax.plot(draws[c, :, 1], lw=0.6)
    ax.axhline(np.log(P_TRUE[1]), color="k", ls=":", lw=1)
    ax.set(ylabel=r"$\log k_2$", title=f"step size {name}, acceptance {rate:.2f}")
axs[-1].set_xlabel("draw")
plt.show()

# %% [markdown]
# For a Gaussian target in $m$ dimensions, the random walk mixes fastest
# when its proposal is the posterior's covariance scaled by $2.38^2 / m$,
# which gives an acceptance rate of about 0.44 in one and 0.23 in many
# dimensions [@roberts1997]. The posterior's covariance is unknown in
# advance, but the chain can learn it. The *adaptive Metropolis* algorithm
# [@haario2001] sets the proposal covariance to $2.38^2 / m$ times the
# empirical covariance of the draws so far. A proposal that keeps changing
# breaks the Markov property, so the common practical variant adapts only
# during the warm-up and then freezes the proposal.


# %%
def adaptive_metropolis(
    log_density,
    theta0: np.ndarray,
    n_warmup: int,
    n_samples: int,
    rng: np.random.Generator,
    interval: int = 100,
) -> tuple[np.ndarray, float]:
    """Adapt each chain's proposal covariance during the warm-up, then sample."""
    n_ch, m = theta0.shape
    chol, theta, history = np.tile(0.1 * np.eye(m), (n_ch, 1, 1)), theta0, []
    for _ in range(n_warmup // interval):
        draws, _ = metropolis(log_density, theta, interval, chol, rng)
        theta = draws[:, -1]
        history.append(draws)
        recent = np.concatenate(history, axis=1)[:, -n_warmup // 2 :]
        for c in range(n_ch):
            cov = np.cov(recent[c], rowvar=False) + 1e-10 * np.eye(m)
            if np.trace(cov) > 1e-8:  # keep the old proposal if nothing moved
                chol[c] = np.linalg.cholesky(2.38**2 / m * cov)
    return metropolis(log_density, theta, n_samples, chol, rng)


am_draws, am_rate = adaptive_metropolis(
    log_posterior, start, 2000, 2000, np.random.default_rng(2)
)
print(f"adaptive Metropolis: acceptance rate {am_rate:.2f}")

# %% [markdown]
# Each chain adapts to its own history, and only the recent half of the
# warm-up enters the covariance, so the transient from a distant start
# doesn't inflate it. Pooling the chains would give a better estimate
# sooner, but it couples chains that should be independent for the
# diagnostics of the next section.
#
# Random-walk proposals ignore the shape of the posterior beyond its
# covariance. *Hamiltonian Monte Carlo* uses the gradient of the log
# posterior to propose distant points along trajectories of a simulated
# physical system, which keeps the acceptance high in many dimensions
# [@neal2011]; the No-U-Turn sampler tunes its trajectory lengths
# automatically [@hoffman2014]. For ODE models the gradient comes from
# the sensitivities of @sec-local-sensitivities, at the cost of a forward
# or adjoint sensitivity solve per step. With a handful of parameters and
# well-adapted proposals, random walks remain competitive.
#
# ## Convergence diagnostics {#sec-mcmc-diagnostics}
#
# A chain gives no signal when it has reached the stationary distribution.
# Diagnostics can only detect that it *hasn't*, by comparing what should
# be equal. The standard tools compare several chains started from
# different points [@gelman1992; @vehtari2021]:
#
# - **Trace plots** of every chain should look like stationary noise, with
#   all chains overlapping (the tuned panel of @fig-rwm-traces after its
#   first few hundred draws).
# - **$\hat R$** compares the variance between chains with the variance
#   within them. With $n_\mathrm{ch}$ chains of $n_d$ draws each, mean
#   within-chain variance $W$ and variance of the chain means $B$,
#
#   $$
#   \hat R = \sqrt{\frac{\frac{n_d - 1}{n_d} W + B}{W}} .
#   $$ {#eq-r-hat}
#
#   If all chains sample the same distribution, $B$ is small and $\hat R
#   \to 1$. Splitting each chain into halves also catches chains that are
#   still drifting. Values below 1.01 are the current recommendation
#   [@vehtari2021].
# - The **effective sample size** (ESS) converts correlated draws into the
#   equivalent number of independent ones. With $\mathrm{ac}(\tau)$ the
#   autocorrelation of the chains at lag $\tau$,
#
#   $$
#   \mathrm{ESS} = \frac{n_\mathrm{ch} n_d}{1 + 2 \sum_{\tau=1}^{\infty}
#   \mathrm{ac}(\tau)} ,
#   $$ {#eq-ess}
#
#   where the sum is truncated once the noisy estimates of
#   $\mathrm{ac}(\tau)$ stop being positive [@geyer1992]. The Monte Carlo
#   error of a posterior mean is the posterior standard deviation divided
#   by $\sqrt{\mathrm{ESS}}$, so a few hundred effective draws suffice for
#   means and central intervals; tail quantiles need more.
#
# Both are a few lines each. We use the second half of every run, which
# discards the first half as warm-up.


# %%
def split(draws: np.ndarray) -> np.ndarray:
    """Split each chain (rows) into two halves."""
    half = draws.shape[1] // 2
    return np.concatenate([draws[:, :half], draws[:, half : 2 * half]])


def r_hat(draws: np.ndarray) -> float:
    s = split(draws)
    n = s.shape[1]
    w = s.var(axis=1, ddof=1).mean()
    b = s.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b) / w))


def ess(draws: np.ndarray) -> float:
    """Effective sample size with Geyer's initial positive sequence."""
    s = split(draws)
    n_ch, n = s.shape
    centred = s - s.mean(axis=1, keepdims=True)
    f = np.fft.rfft(centred, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    w = acov[:, 0].mean() * n / (n - 1)
    var_plus = (n - 1) / n * w + s.mean(axis=1).var(ddof=1)
    ac = 1 - (w - acov.mean(axis=0)) / var_plus
    tau, lag = -1.0, 0
    while lag + 1 < n and ac[lag] + ac[lag + 1] > 0:
        tau += 2 * (ac[lag] + ac[lag + 1])
        lag += 2
    return n_ch * n / tau


runs = {name: draws[:, N_STEPS // 2 :] for name, (draws, _) in rwm.items()}
runs["adaptive Metropolis"] = am_draws
pd.DataFrame(
    {
        name: {
            f"{stat} {par}": fn(d[:, :, j])
            for stat, fn in [("R-hat", r_hat), ("ESS", ess)]
            for j, par in enumerate(["k1", "k2"])
        }
        for name, d in runs.items()
    }
).T.round(3)

# %% [markdown]
# The badly tuned runs fail both checks: their chains disagree ($\hat R$
# well above 1.01), and their 6000 draws are worth between a few and a few
# dozen independent samples. The tuned fixed-step run passes, and the
# adaptive sampler passes with about twice as many effective draws, since
# its proposal has learned the elongated, correlated shape of the
# posterior that an isotropic proposal ignores. Its warm-up of 2000 steps
# per chain is generous; with half of that, the adaptation started from
# the distant start's transient often doesn't settle in time, which the
# same diagnostics reveal.
#
# Passing these checks is necessary, not sufficient. $\hat R$ compares the
# chains only with each other, so if all chains miss the same part of the
# posterior, nothing flags it. The next section shows the commonest
# way that happens.
#
# ## Multimodality and sequential Monte Carlo {#sec-smc}
#
# Biological measurements are often *relative*: fluorescence or Western
# blot intensities proportional to a concentration, with an unknown
# factor. Suppose only the intermediate $y$ of the chain is measured, as
# $s_y \, y(t)$ with an unknown scale $s_y$. From @eq-chain-solution,
#
# $$
# s_y \, y(t) = s_y \frac{x_0 k_1}{k_2 - k_1}
# \left( e^{-k_1 t} - e^{-k_2 t} \right),
# $$
#
# which is unchanged if $k_1$ and $k_2$ are swapped and $s_y$ is replaced
# by $s_y k_1 / k_2$. Rising and falling phase can't be told apart: one
# mode has a fast first step and a slow second one, the other the
# reverse. The posterior has two separated modes, and a local sampler,
# like a local optimiser, stays in the one it finds first. We simulate
# data with $s_y = 2$ and $\sigma = 0.02$, give $\log k_1$, $\log k_2$
# and $\log s_y$ standard normal priors (so the two modes have exactly the
# same posterior mass), and run adaptive Metropolis with four chains
# started from draws of the prior.

# %%
SIGMA_REL, SCALE_TRUE = 0.02, 2.0
data_rel = SCALE_TRUE * y_true + SIGMA_REL * np.random.default_rng(4).standard_normal(
    T.size
)


def log_likelihood_rel(theta: np.ndarray) -> np.ndarray:
    """Likelihood of the relative data; theta = log(k1, k2, s_y)."""
    _, y = chain(np.exp(theta[..., :2]))
    with np.errstate(all="ignore"):
        pred = np.exp(theta[..., 2:]) * y
        ll = -0.5 * np.sum(((pred - data_rel) / SIGMA_REL) ** 2, axis=-1)
    return np.where(np.isfinite(ll), ll, -np.inf)


def log_posterior_rel(theta: np.ndarray) -> np.ndarray:
    return log_likelihood_rel(theta) + log_prior(theta)


rng = np.random.default_rng(7)
am_rel, _ = adaptive_metropolis(
    log_posterior_rel, rng.standard_normal((4, 3)), 2000, 2000, rng
)
print(f"R-hat of log k1: {r_hat(am_rel[:, :, 0]):.2f}")
pd.DataFrame(
    {
        "fraction with k1 < k2": (am_rel[:, :, 0] < am_rel[:, :, 1]).mean(axis=1),
        "median k1": np.exp(np.median(am_rel[:, :, 0], axis=1)),
        "median k2": np.exp(np.median(am_rel[:, :, 1], axis=1)),
    },
    index=pd.Index(range(4), name="chain"),
).round(3)

# %% [markdown]
# Each chain stays in one mode for all its draws. Here the chains happen
# to have split between the modes, so $\hat R$ is far above 1 and flags
# the problem. Had all four started in the basin of the same mode, every
# diagnostic would have passed, and the result would have been half the
# posterior. More chains from more dispersed starts reduce the risk, but
# the weight of each mode can't be read off from how many chains ended up
# in it; that only reflects the sizes of the basins of attraction.
#
# *Sequential Monte Carlo* (SMC) samplers attack the problem from the
# other end [@chopin2002; @delmoral2006]. They start with a population of
# $n_\mathrm{p}$ *particles* drawn from the prior, which covers all modes,
# and move them through a sequence of distributions that bridges prior and
# posterior. The most common bridge tempers the likelihood with an
# exponent $\zeta$,
#
# $$
# \operatorname{pr}_\zeta(p) \propto \operatorname{pr}(y \mid p)^\zeta
# \operatorname{pr}(p), \qquad 0 = \zeta_0 < \zeta_1 < \dots < \zeta_{n_\zeta} = 1 ,
# $$ {#eq-tempering}
#
# (the literature usually calls the exponent $\beta$, an inverse
# temperature). Each stage has three steps:
#
# 1. **Reweight.** Particles distributed as
#    $\operatorname{pr}_{\zeta_{k-1}}$ become a weighted sample of
#    $\operatorname{pr}_{\zeta_k}$ with importance weights $W_i =
#    \operatorname{pr}(y \mid p^{[i]})^{\zeta_k - \zeta_{k-1}}$. The next
#    exponent is chosen adaptively, so that the effective sample size of
#    the weights, $(\sum_i W_i)^2 / \sum_i W_i^2$, drops to half the
#    number of particles.
# 2. **Resample.** Particles are drawn with replacement in proportion to
#    their weights: likely ones are copied, unlikely ones die out.
# 3. **Move.** A few MCMC steps that leave $\operatorname{pr}_{\zeta_k}$
#    invariant spread the copies out again. Their proposal covariance comes from the
#    current particle cloud.
#
# A particle never has to cross the valley between two modes. Both modes
# are populated from the start, and the reweighting keeps them in
# proportion to their posterior mass. As a by-product, the mean weights of
# the stages multiply to an estimate of the evidence of @eq-bayes,
#
# $$
# \operatorname{pr}(y) \approx \prod_{k=1}^{n_\zeta} \frac{1}{n_\mathrm{p}}
# \sum_{i=1}^{n_\mathrm{p}} W_i^{(k)} ,
# $$ {#eq-smc-evidence}
#
# because each factor estimates the ratio of the normalising constants of
# consecutive tempered distributions, and these ratios telescope from the
# prior (normalised) to the posterior [@neal2001; @delmoral2006].


# %%
def smc(
    log_lik,
    n_particles: int,
    m: int,
    rng: np.random.Generator,
    n_moves: int = 10,
) -> tuple[np.ndarray, list[float], float]:
    """Likelihood-tempered SMC with adaptive exponents and random-walk moves.

    Returns the final particles, the exponents and the log evidence.
    """
    theta = rng.standard_normal((n_particles, m))  # standard normal prior
    ll, zeta, zetas, log_evidence = log_lik(theta), 0.0, [0.0], 0.0

    def ess_fraction(z: float) -> float:
        w = np.exp((z - zeta) * (ll - ll.max()))
        return w.sum() ** 2 / (w**2).sum() / n_particles

    while zeta < 1:
        if ess_fraction(1.0) >= 0.5:
            new = 1.0
        else:  # bisection for ESS = n_particles / 2
            lo, hi = zeta, 1.0
            for _ in range(50):
                new = (lo + hi) / 2
                lo, hi = (new, hi) if ess_fraction(new) > 0.5 else (lo, new)
        log_w = (new - zeta) * ll
        log_evidence += logsumexp(log_w) - np.log(n_particles)
        idx = rng.choice(n_particles, n_particles, p=np.exp(log_w - logsumexp(log_w)))
        theta, ll, zeta = theta[idx], ll[idx], new
        zetas.append(zeta)

        cov = 2.38**2 / m * np.cov(theta, rowvar=False) + 1e-10 * np.eye(m)
        chol = np.linalg.cholesky(cov)
        lp = zeta * ll + log_prior(theta)
        for _ in range(n_moves):
            proposal = theta + rng.standard_normal(theta.shape) @ chol.T
            ll_new = log_lik(proposal)
            lp_new = zeta * ll_new + log_prior(proposal)
            accept = np.log(rng.uniform(size=n_particles)) < lp_new - lp
            theta[accept], ll[accept], lp[accept] = (
                proposal[accept],
                ll_new[accept],
                lp_new[accept],
            )
    return theta, zetas, log_evidence


smc_runs = [
    smc(log_likelihood_rel, 1000, 3, np.random.default_rng(seed)) for seed in range(3)
]
pd.DataFrame(
    {
        "stages": [len(z) - 1 for _, z, _ in smc_runs],
        "fraction with k1 < k2": [
            (th[:, 0] < th[:, 1]).mean() for th, _, _ in smc_runs
        ],
        "log evidence": [ev for _, _, ev in smc_runs],
    },
    index=pd.Index(range(3), name="run"),
).round(3)

# %%
# | label: fig-smc
# | fig-cap: "Relative measurements of $y$ leave the order of the two rate constants open. Left: the four adaptive Metropolis chains of the text, each confined to one mode. Right: the 1000 particles of an SMC run after the last stage populate both modes, in about equal proportions (crosses: the true values and their mirror image)."
theta_smc, zetas, _ = smc_runs[0]
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained", sharey=True)
for c in range(4):
    axs[0].plot(*np.exp(am_rel[c, ::4, :2]).T, ".", ms=2, label=f"chain {c}")
axs[1].plot(*np.exp(theta_smc[:, :2]).T, ".", ms=2, color="0.3")
for ax, title in zip(axs, ["adaptive Metropolis", "SMC"], strict=True):
    ax.plot(*P_TRUE, "kx", ms=8)
    ax.plot(*P_TRUE[::-1], "kx", ms=8)
    ax.set(xscale="log", yscale="log", xlabel="$k_1$", title=title)
axs[0].set_ylabel("$k_2$")
axs[0].legend(frameon=False, markerscale=4)
plt.show()

# %% [markdown]
# All three SMC runs put close to half of the particles in each mode, as
# they should. The log evidence agrees between runs to within a few
# tenths, which gives a sense of its Monte Carlo error. Its value says
# nothing on its own; it becomes useful when it is compared with the
# evidence of a competing model, which is a topic of model selection
# (@sec-bayes-factors).
#
# The price of SMC is its population. Every stage moves all particles
# with several MCMC steps, so each run above needed $1000 \times 10$
# likelihood evaluations per stage, 80 000 over its eight stages, against
# 16 000 for the four Metropolis chains. With a closed-form solution that
# takes a second; with ODE simulations of a few milliseconds each, it takes
# minutes and benefits from running the particles in parallel. The
# particle count also limits the resolution: a mode needs enough particles
# to be represented at all, so 1000 particles in three dimensions are
# adequate for this demonstration, not a recommendation for larger
# problems.
#
# Multimodality is not the only reason to use SMC. Because the particles
# start from the prior, SMC needs no starting point, and its evidence
# estimate comes for free. The same machinery adds data one batch at a
# time, tempering only the likelihood of the new batch, which is natural
# for sequential experimental design (@sec-oed-sequential).
#
# ## Posterior and profile likelihood {#sec-posterior-profile}
#
# Frequentist inference has its own way of handling the parameters that
# are not of interest: it optimises them out. The *profile likelihood* of
# a parameter $p_j$ is the negative log-likelihood minimised over all
# other parameters,
#
# $$
# \mathcal{L}_\mathrm{prof}(p_j) = \min_{p_{l \ne j}} \mathcal{L}(p) ,
# $$ {#eq-profile-likelihood}
#
# and its likelihood-ratio confidence interval contains all $p_j$ with
# $\mathcal{L}_\mathrm{prof}(p_j) - \mathcal{L}(\hat p) <
# \tfrac12 \chi^2_{1, 0.95} \approx 1.92$ [@pawitan2001; @raue2009]. The
# marginal posterior integrates the other parameters instead. Expanding
# the log posterior to second order around the conditional optimum for
# fixed $p_j$ (a Laplace approximation [@tierney1986]) relates the two:
#
# $$
# -\log \operatorname{pr}(p_j \mid y) \approx
# \min_{p_{l \ne j}} \left[ \mathcal{L}(p) - \log \operatorname{pr}(p)
# \right] - \frac12 \log \det \Sigma_{\sim j}(p_j) + \text{const} ,
# $$ {#eq-laplace-marginal}
#
# where $\Sigma_{\sim j}(p_j)$ is the covariance of the other parameters
# given $p_j$, the inverse Hessian of the log posterior with respect to
# them. With a flat prior, the marginal is the profile plus a *volume
# term*: values of $p_j$ for which the other parameters have a lot of
# room to fit gain posterior mass. For a linear model with Gaussian noise
# and a flat prior, the conditional covariance doesn't depend on $p_j$,
# and the negative log marginal equals the profile up to a constant;
# credible and confidence intervals then coincide. For nonlinear models
# they agree approximately when the data are informative, and they can
# differ substantially when they are not [@raue2013b].
#
# The most important difference concerns parameters that the data don't
# determine. A Michaelis–Menten rate measured only at low substrate
# concentrations, $v = V_\mathrm{max} s / (K_m + s) \approx
# (V_\mathrm{max} / K_m) \, s$ for $s \ll K_m$, fixes the ratio
# $V_\mathrm{max} / K_m$ but neither parameter alone. We measure ten
# rates at $s$ between 0.01 and 0.2 with $V_\mathrm{max} = 10$, $K_m =
# 0.5$ and $\sigma = 0.3$, and compute profile and marginal posterior of
# $K_m$ on a grid in log space: once with a prior that is flat in $\log
# V_\mathrm{max}$ and $\log K_m$ on a box, and once with log-normal priors
# (median $10$ for $V_\mathrm{max}$, $0.5$ for $K_m$, standard deviations
# of 1 and 1.5 in log space).

# %%
S_MM = np.geomspace(0.01, 0.2, 10)
SIGMA_MM = 0.3
v_mm = 10 * S_MM / (0.5 + S_MM) + SIGMA_MM * np.random.default_rng(2).standard_normal(
    S_MM.size
)
log_vmax = np.linspace(np.log(0.1), np.log(1e5), 600)
log_km = np.linspace(np.log(1e-3), np.log(1e4), 600)
LV, LK = np.meshgrid(log_vmax, log_km, indexing="ij")
pred_mm = np.exp(LV)[..., None] * S_MM / (np.exp(LK)[..., None] + S_MM)
nll_mm = 0.5 * np.sum(((pred_mm - v_mm) / SIGMA_MM) ** 2, axis=-1)
log_prior_mm = stats.norm(np.log(10), 1).logpdf(LV) + stats.norm(
    np.log(0.5), 1.5
).logpdf(LK)


def neg_log_marginal(log_post: np.ndarray) -> np.ndarray:
    """-log of the marginal of log K_m (summed over log V_max), minimum 0."""
    value = -logsumexp(log_post, axis=0)
    return value - value.min()


profile_km = nll_mm.min(axis=0) - nll_mm.min()
marginals_km = {
    "posterior, flat prior on the box": neg_log_marginal(-nll_mm),
    "posterior, log-normal priors": neg_log_marginal(-nll_mm + log_prior_mm),
}

# %%
# | label: fig-profile-posterior
# | fig-cap: "Profile likelihood of $K_m$ and negative log marginal posteriors, from Michaelis–Menten rates measured well below $K_m$ (dotted: the true value). The profile rises above the 95 % threshold (dashed) only on the left: the data give a lower bound on $K_m$, but for large $K_m$ the profile levels off below the threshold, since $V_\\mathrm{max}$ can grow along. With a flat prior in log space, the marginal follows the profile closely, and its upper tail extends to the edge of the box. The log-normal priors bound the posterior where the data don't. The profile and the flat-prior marginal rise at the far right only because $V_\\mathrm{max}$ reaches the end of the grid."
fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
ax.plot(np.exp(log_km), profile_km, "k", lw=2, label="profile likelihood")
for name, values in marginals_km.items():
    ax.plot(np.exp(log_km), values, label=name)
ax.axhline(stats.chi2.ppf(0.95, 1) / 2, color="0.5", ls="--", lw=1)
ax.axvline(0.5, color="k", ls=":", lw=1)
ax.set(xscale="log", ylim=(0, 12), xlabel="$K_m$", ylabel="increase over minimum")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# With a flat prior in log coordinates, profile and marginal nearly
# coincide here: along the ridge $V_\mathrm{max} / K_m \approx
# \text{const}$, the conditional spread of $\log V_\mathrm{max}$ is the
# same for every $K_m$, so the volume term of @eq-laplace-marginal is
# constant. The profile reports the non-identifiability honestly, as a
# confidence interval that is open to the right. The posterior has to put
# its mass somewhere, so its credible interval is always finite, and in
# the flat direction its extent is set by the prior. Widening the box
# moves the upper bound:

# %%
mm_grid_km = np.exp(log_km)


def credible_interval(neg_log_marg: np.ndarray, mask: np.ndarray) -> tuple:
    density = np.exp(-neg_log_marg[mask])
    cdf = np.cumsum(density) / density.sum()
    return tuple(np.interp([0.025, 0.975], cdf, mm_grid_km[mask]).round(3))


rows = {}
for upper in (1e2, 1e3, 1e4):
    box = (np.exp(LV) <= 10 * upper) & (np.exp(LK) <= upper)
    with np.errstate(invalid="ignore"):
        marg = neg_log_marginal(np.where(box, -nll_mm, -np.inf))
    rows[f"flat, K_m <= {upper:g}"] = credible_interval(marg, mm_grid_km <= upper)
rows["log-normal priors"] = credible_interval(
    marginals_km["posterior, log-normal priors"], np.ones_like(mm_grid_km, bool)
)
pd.DataFrame(rows, index=["2.5 %", "97.5 %"]).transpose()

# %% [markdown]
# The lower bound barely moves, because the data determine it. The upper
# bound is an artefact of the box, and a credible interval reported
# without the prior that produced it would be misleading. The profile
# likelihood and the posterior answer different questions: the profile
# asks what the data alone exclude, the posterior what remains plausible
# given data *and* prior. Using both is good practice: a profile that
# levels off below the threshold flags a direction where the posterior is
# the prior [@raue2013b]. Profiles, and how to decide which parameters
# data can determine at all, are treated in detail in
# @sec-identifiability.
#
# ## Bayesian inference in MxlPy {#sec-bayes-mxlpy}
#
# `fit.mcmc` samples the posterior of model parameters, initial values or
# condition-specific parameters. It takes the same data as the fit
# functions (a `Series` for a steady state, a `DataFrame` for a time
# course, with `protocol` a protocol time course, or a mapping of names to
# data or `fit.Condition`s for several experiments), a `prior` per sampled
# name, and the measurement `noise` as a standard deviation or a
# `fit.Noise` (@sec-likelihoods-mxlpy). The log posterior is
# @eq-log-posterior with the full Gaussian log-likelihood of the unscaled
# data.
#
# Priors are the distributions of `mxlpy.distributions` (`LogNormal`,
# `LogUniform`, `Normal`, `Uniform`, `Laplace`, `SoftBounds`, ...), or any
# object with a `log_pdf` and a `positive_support` (the `Prior`
# protocol). Parameters whose prior lives on $(0, \infty)$ are sampled as
# their logarithm, with the Jacobian of @eq-change-of-variables added to
# the log density, and the results are reported in natural units. The
# default sampler, `fit.AdaptiveMetropolis`, is the algorithm of
# @sec-mcmc: during a warm-up (as many steps as samples, by default) it
# sets the proposal covariance to $2.38^2 / m$ times the chain's
# covariance every `adaptation_interval` steps, then freezes it. Each
# chain adapts on its own, starts slightly spread around the model's
# current values (or `x0`, for example a previous fit), and runs in its
# own process. Any callable following the `fit.McmcSampler` protocol can
# replace the sampler.
#
# The result holds the chains in natural units (`chains`, shape
# `(n_chains, n_samples, m)`), the log posterior of every draw, and the
# acceptance rates. `r_hat()` returns the rank-normalised split $\hat R$
# of @vehtari2021, which applies @eq-r-hat to the ranks of the draws and
# also to their distances from the median, so heavy tails and differences
# in spread between chains are caught as well; `ess()` the bulk
# effective sample size of @eq-ess on the ranks. `credible_intervals()`
# gives equal-tailed intervals and the median, `samples()` all draws as a
# `DataFrame`, and `plot_traces()` and `plot_marginals()` the standard
# plots.
#
# We sample the chain posterior of @sec-mcmc with MxlPy. Each evaluation
# is now an ODE simulation rather than a closed-form expression, so we
# use the compiled `Native` integrator (@sec-integration),
# which makes the 2000 simulations per chain take a few seconds.

# %%
# | warning: false
from mxlpy import Model, fit, fns
from mxlpy.distributions import LogNormal
from mxlpy.integrators import Native
from mxlpy.runners import KineticRunner


def chain_model() -> Model:
    return (
        Model()
        .add_parameters({"k1": 0.5, "k2": 2.0})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


data_df = pd.DataFrame({"x": data_x, "y": data_y}, index=T)
prior = {"k1": LogNormal(mean=0, sigma=1), "k2": LogNormal(mean=0, sigma=1)}

posterior = fit.mcmc(
    chain_model(),
    data_df,
    prior=prior,
    noise=pd.Series(SIGMA, index=["x", "y"]),
    n_samples=1000,
    n_chains=4,
    runner=KineticRunner(integrator=Native),
    seed=0,
).unwrap_or_err()

hand = np.exp(am_draws.reshape(-1, 2))
posterior.credible_intervals().assign(
    r_hat=posterior.r_hat(),
    ess=posterior.ess(),
    **{
        "by hand: lower": np.quantile(hand, 0.025, axis=0),
        "by hand: upper": np.quantile(hand, 0.975, axis=0),
    },
).round(3)

# %%
print("acceptance rates:", posterior.acceptance_rates.round(2))

# %% [markdown]
# The chains converged ($\hat R$ close to 1, several hundred effective
# draws), and the credible intervals agree with those of the hand-built
# sampler to within the Monte Carlo error. With both species measured
# this posterior is close to Gaussian and only mildly correlated
# (@fig-mxlpy-posterior), so the MAP estimate, the posterior median and a
# linearised analysis around the fit would all tell the same story. The
# posterior earns its cost in cases like those of @sec-smc and
# @sec-posterior-profile.

# %%
# | label: fig-mxlpy-posterior
# | fig-cap: "Posterior samples of `fit.mcmc` for the chain (left), with the MAP estimate of `fit.time_course` with the same priors (cross), and the marginal of $k_2$ (right) compared with the exact marginal from a grid (line)."
samples = posterior.samples()
k2_grid = np.linspace(1.85, 2.15, 300)
grid_theta = np.stack(
    np.meshgrid(np.log(np.linspace(0.44, 0.56, 300)), np.log(k2_grid), indexing="ij"),
    axis=-1,
)
log_post_grid = log_posterior(grid_theta) - np.log(k2_grid)[None, :]  # density in k2
k2_marginal = normalise(logsumexp(log_post_grid, axis=0), k2_grid)

map_fit = fit.time_course(
    chain_model(),
    p0={"k1": 1.0, "k2": 1.0},
    data=data_df,
    loss_fn=fit.GaussianNll(pd.Series(SIGMA, index=["x", "y"])),
    minimizer=fit.LocalScipyMinimizer(),
    prior=prior,
).unwrap_or_err()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2), layout="constrained")
ax1.plot(samples["k1"], samples["k2"], ".", ms=1, alpha=0.3)
ax1.plot(map_fit.best_pars["k1"], map_fit.best_pars["k2"], "kx", ms=8)
ax1.set(xlabel="$k_1$", ylabel="$k_2$")
ax2.hist(samples["k2"], bins=40, density=True, color="C0", alpha=0.5)
ax2.plot(k2_grid, k2_marginal, "k", lw=1)
ax2.set(xlabel="$k_2$", ylabel="density")
plt.show()

# %% [markdown]
# **MAP estimates.** All point-estimate fit functions take the same
# `prior` mapping and add the negative log prior to the loss. With
# `fit.GaussianNll` this is @eq-log-posterior, so the fit returns $\hat
# p_\mathrm{MAP}$; `Fit.loss` is the loss of the data alone and
# `Fit.penalty` the prior's contribution at the optimum. Following
# @sec-priors, the mode depends on the parametrisation: for priors defined
# on a log scale, such as `LogNormal` and `LogUniform`, MxlPy penalises the
# density of $\log p$, so the MAP estimate is the mode in the log space
# in which `fit.mcmc` samples them. `fit.PriorPenalty(prior, weight=...)`
# weights priors against a heuristic loss, where they act as
# regularisation rather than as a posterior.
#
# **Several experiments.** Like the identifiability functions, `fit.mcmc`
# accepts a mapping of names to data or `fit.Condition`s. Every data set
# is simulated in its own condition, with its own parameters, initial
# values, protocol and noise, and the log-likelihoods add. A `local`
# mapping such as `{"k2": "k2_mutant"}` makes a parameter
# condition-specific, and the new name gets its own prior.
#
# **Multimodal posteriors.** `fit.mcmc` runs independent adaptive chains,
# so the caveats of @sec-smc apply: for posteriors with separated modes,
# start the chains at different fits with `x0` or from dispersed prior
# draws through repeated calls, check $\hat R$, and treat agreement
# between chains as evidence only about the modes they visited.
#
# **Using the samples.** Simulating the model for a subset of the
# samples propagates the parameter uncertainty to predictions, the
# subject of @sec-prediction-uncertainty.
#
# ## Summary
#
# - The posterior is likelihood times prior, normalised by the evidence.
#   Its marginals and credible intervals describe what the data and the
#   prior together say about each parameter; the evidence is needed only
#   to compare models.
# - Priors matter when data are weak. Log-normal priors suit kinetic
#   parameters. Flat priors depend on the parametrisation, and so does the
#   MAP estimate; quantiles and credible intervals don't.
# - Metropolis–Hastings needs only ratios of posterior densities. Its
#   efficiency depends on the proposal; adaptive Metropolis learns the
#   posterior covariance during the warm-up and scales it by $2.38^2/m$.
# - Several chains from dispersed starts, trace plots, $\hat R < 1.01$ and
#   a few hundred effective samples are the minimum checks. They can't
#   detect modes that no chain visited.
# - Sequential Monte Carlo moves a particle population from the prior to
#   the posterior through tempered distributions. It handles separated
#   modes and estimates the evidence, at the cost of many more
#   evaluations.
# - The marginal posterior is approximately the profile likelihood plus a
#   volume term and the log prior. Where the profile is flat, the
#   posterior reflects the prior, and credible intervals must be read with
#   it.
# - In MxlPy, `fit.mcmc` samples posteriors of single or multiple
#   experiments with adaptive Metropolis chains in parallel, sampling
#   positive parameters in log space, and reports $\hat R$, ESS and
#   credible intervals; `prior=` turns every fit into a MAP estimate.
#
# **In the MxlPy documentation:** *Bayesian inference* (priors, chains,
# convergence checks, credible intervals, several experiments, custom
# samplers) and *Fitting* (priors and penalties in point estimates).
