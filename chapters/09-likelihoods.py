# %% [markdown]
# # Likelihoods and noise models {#sec-likelihoods}
#
# Fitting a model means choosing parameters that make its predictions
# agree with data. "Agree" has to be made precise by an objective, a loss
# $\mathcal{L}(p)$ that the optimiser minimises. Squared errors are the
# usual choice, absolute errors and errors on a log scale are common
# alternatives, and they give different parameter estimates from the same
# data. The choice is not a matter of taste. Every loss corresponds to an
# assumption about how the measurements scatter around the truth, a *noise
# model*, and the loss is optimal exactly when that assumption holds.
#
# This chapter makes the correspondence explicit. Writing down the noise
# model first and deriving the loss from it, as a negative log-likelihood,
# answers several practical questions at once: how to weight observables
# with different units and precision, what to do when the error grows with
# the signal, how to keep a few outliers from dominating a fit, and how to
# tell from the residuals whether the model or the noise model is wrong.
# The likelihood is also the starting point of everything else in the
# inference part of the book: optimisation, Bayesian inference,
# identifiability and model selection all build on it.
#
# ## Measurements as random variables {#sec-observation-model}
#
# A data set consists of $n_y$ measurements $y_i$, each of some observable
# (a concentration, a flux, or a derived quantity) at a time $t_i$ or in a
# steady state. The model predicts the same quantities, $\hat y_i(p)$. The
# *observation model* states how the two are related:
#
# $$
# y_i = \hat y_i(p) + \eta_i, \qquad i = 1, \dots, n_y ,
# $$ {#eq-observation-model}
#
# where the measurement noise $\eta_i$ is a random variable. Two
# assumptions are hidden in this line. The model is assumed to be right: at
# the true parameters, all differences between data and prediction are
# noise. And the noise is a property of the measurement, not of the
# biology, so the $\eta_i$ are usually taken to be independent, each with
# a density $\operatorname{pr}(\eta_i)$ that may depend on $i$.
#
# Given the parameters, @eq-observation-model defines a probability
# density of the whole data set. Read as a function of $p$ for the data
# actually observed, it is the *likelihood*,
#
# $$
# \operatorname{pr}(y \mid p) = \prod_{i=1}^{n_y}
# \operatorname{pr}\bigl(\eta_i = y_i - \hat y_i(p)\bigr) .
# $$ {#eq-likelihood}
#
# The *maximum-likelihood estimate* $\hat p$ is the parameter vector that
# makes the observed data most probable [@pawitan2001]. Products of many
# small numbers underflow, and logarithms turn the product into a sum, so
# in practice we minimise the *negative log-likelihood*
#
# $$
# \mathcal{L}(p) = -\log \operatorname{pr}(y \mid p)
# = -\sum_{i=1}^{n_y} \log \operatorname{pr}\bigl(y_i - \hat y_i(p)\bigr),
# \qquad \hat p = \arg\min_p \mathcal{L}(p) .
# $$ {#eq-nll}
#
# This is a loss of the form of @eq-loss-gradient, one term per data
# point, so everything said about its gradient in @sec-local-sensitivities
# applies. What the likelihood adds is an interpretation. Its *value* has a
# meaning: differences in $\mathcal{L}$ between parameter sets, or between
# models, are log-ratios of probabilities, which later chapters turn into
# confidence intervals (@sec-identifiability), posterior distributions
# (@sec-bayesian) and model-selection criteria (@sec-model-selection).
# A heuristic loss has a minimum, but differences in it have no such
# calibration.
#
# ## Least squares is Gaussian maximum likelihood {#sec-gaussian-ml}
#
# The most common noise model is Gaussian: $\eta_i \sim \mathcal{N}(0,
# \sigma_i^2)$ with a known standard deviation $\sigma_i$ per data point.
# Inserting the normal density into @eq-nll gives
#
# $$
# \mathcal{L}(p) = \frac{1}{2} \sum_{i=1}^{n_y} \chi_i(p)^2
# + \sum_{i=1}^{n_y} \log \sigma_i + \frac{n_y}{2} \log 2\pi, \qquad
# \chi_i(p) = \frac{\hat y_i(p) - y_i}{\sigma_i} .
# $$ {#eq-gaussian-nll}
#
# The $\chi_i$ are the *standardised residuals*: the misfit of each point
# in units of its own noise. If the $\sigma_i$ do not depend on $p$, the
# last two terms are constants, and maximising the likelihood is the same
# as minimising the *weighted sum of squares* $\chi^2 = \sum_i \chi_i^2$,
# with weights $1/\sigma_i^2$. Least squares is therefore not just a
# convenient choice: it is the maximum-likelihood estimate for independent
# Gaussian noise of known size [@seber2003]. A point measured twice as
# precisely counts four times as much.
#
# If all points share one *unknown* $\sigma$, it can be estimated along with
# $p$. Setting $\partial \mathcal{L} / \partial \sigma = 0$ in
# @eq-gaussian-nll gives $\hat\sigma^2 = \mathrm{RSS} / n_y$, where
# $\mathrm{RSS} = \sum_i (\hat y_i - y_i)^2$ is the residual sum of squares,
# and substituting back leaves $\mathcal{L} = \tfrac{n_y}{2} \log
# \mathrm{RSS} + \text{const}$. The minimiser is still the ordinary
# least-squares estimate, so plain least squares does not need to know
# $\sigma$ to find $\hat p$. It needs $\sigma$ for everything that uses the
# value of $\mathcal{L}$. (The maximum-likelihood $\hat\sigma^2$ is biased
# low, because the fit absorbs part of the noise; the usual unbiased
# estimate divides by $n_y - m$ instead.)
#
# We use the linear chain $x \to y \to \varnothing$ of
# @sec-local-sensitivities with its closed-form solution
# (@eq-chain-solution), $x_0 = 2$, and true rate constants $k_1 = 0.5$ and
# $k_2 = 2$. Both species are measured at 24 time points, but with
# different precision: $\sigma_x = 0.1$ and $\sigma_y = 0.01$.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares, minimize

T = np.linspace(0.25, 6.0, 24)
P_TRUE = np.array([0.5, 2.0])  # k1, k2
X0 = 2.0
SIGMA = np.array([0.1, 0.01])  # noise of x and y
Q0 = np.log([1.0, 3.0])  # initial guess of (log k1, log k2); k1 = k2 is singular


def chain(p: np.ndarray, t: np.ndarray = T) -> np.ndarray:
    """Closed-form x(t) and y(t) of the chain x -> y -> 0, shape (len(t), 2)."""
    k1, k2 = p
    x = X0 * np.exp(-k1 * t)
    y = X0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    return np.column_stack([x, y])


def simulate_data(rng: np.random.Generator, sigma: np.ndarray = SIGMA) -> np.ndarray:
    return chain(P_TRUE) + sigma * rng.standard_normal((T.size, 2))


def fit_weighted(data: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Least squares with one weight (1 / sigma) per observable, in log k."""
    res = least_squares(lambda q: ((chain(np.exp(q)) - data) * weights).ravel(), x0=Q0)
    return np.exp(res.x)


data = simulate_data(np.random.default_rng(3))
p_hat = fit_weighted(data, 1 / SIGMA)
chi = (chain(p_hat) - data) / SIGMA
print(f"p_hat = {p_hat.round(3)}, chi^2 = {np.sum(chi**2):.1f} for n_y = {data.size}")

# %% [markdown]
# The fit (@fig-chain-fit) recovers the rate constants to within about
# one percent. The weighted sum of squares at the optimum, $\chi^2 \approx
# 57$, is of the order of the number of data points, $n_y = 48$, and that
# is no coincidence: if the model and the noise model are right, each
# $\chi_i$ at the true parameters is a standard normal variable, and their
# sum of squares follows a $\chi^2$ distribution with mean $n_y$ and
# standard deviation $\sqrt{2 n_y}$. At the fitted parameters, it is
# approximately $\chi^2$-distributed with $n_y - m$ degrees of freedom,
# here $46 \pm 9.6$, since the fit adapts $m$ directions to the noise.
# This is the basis of the goodness-of-fit test in @sec-residuals.

# %%
# | label: fig-chain-fit
# | fig-cap: "Weighted least-squares fit of the chain to noisy data of $x$ ($\\sigma_x = 0.1$) and $y$ ($\\sigma_y = 0.01$). Left: data with $\\pm\\sigma$ error bars and the fitted model. Right: standardised residuals $\\chi_i$, which scatter like standard normal noise for both observables, although the raw residuals of $x$ are ten times larger."
t_fine = np.linspace(0, 6, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))
for j, name in enumerate(["x", "y"]):
    ax1.errorbar(T, data[:, j], yerr=SIGMA[j], fmt="o", ms=3, color=f"C{j}")
    ax1.plot(t_fine, chain(p_hat, t_fine)[:, j], color=f"C{j}", label=name)
    ax2.plot(T, chi[:, j], "o", ms=4, color=f"C{j}", label=name)
ax1.set(xlabel="time", ylabel="concentration")
ax1.legend(frameon=False)
ax2.axhline(0, color="0.6", lw=0.8)
for level in (-2, 2):
    ax2.axhline(level, color="0.6", lw=0.8, ls=":")
ax2.set(xlabel="time", ylabel=r"$\chi_i$", ylim=(-3.5, 3.5))
plt.show()

# %% [markdown]
# ## Weighting {#sec-weighting}
#
# Weights matter as soon as the observables differ in scale or precision.
# An *unweighted* fit minimises $\sum_i (\hat y_i - y_i)^2$, which by
# @eq-gaussian-nll is the maximum-likelihood estimate if all $\sigma_i$ are
# equal. For the chain, that would mean $x$ and $y$ are measured with the
# same absolute precision. In our data the noise of $x$ is ten times
# larger, so the unweighted fit lets the noisy $x$ residuals dominate, and
# the precise information in $y$ is wasted.
#
# A frequent compromise when the noise is unknown is to scale each
# observable by the spread of its own data, that is, to divide its
# residuals by the standard deviation of its data points. This is
# *standard scaling*. In the language of @eq-gaussian-nll it assumes that
# the noise of each observable is proportional to the range of its signal.
# That makes observables with different units comparable, but the implied
# $\sigma$ is a statement about the dynamics, not about the measurement.
#
# None of the three choices biases the estimate here: with additive noise
# that has mean zero, all of them scatter around the true parameters. They
# differ in *how much* they scatter. @fig-weighting repeats the experiment
# with 300 independent data sets and fits each one with each weighting.

# %%
# | label: fig-weighting
# | fig-cap: "Estimates of $k_1$ and $k_2$ from 300 simulated data sets, fitted with three weightings. All three are centred on the truth (cross), but the unweighted fit, which treats the noisy $x$ and the precise $y$ alike, scatters about twice as widely in $k_1$ as the fit weighted by the true noise. Standard scaling lies in between."
rng = np.random.default_rng(0)
weightings = {
    "unweighted": lambda d: np.ones(2),
    "standard scaling": lambda d: 1 / d.std(axis=0),
    "true noise": lambda d: 1 / SIGMA,
}
estimates = {name: [] for name in weightings}
for _ in range(300):
    d = simulate_data(rng)
    for name, weights in weightings.items():
        estimates[name].append(fit_weighted(d, weights(d)))
estimates = {name: np.array(e) for name, e in estimates.items()}

fig, ax = plt.subplots(figsize=(6, 3.8))
for i, (name, e) in enumerate(estimates.items()):
    ax.scatter(*e.T, s=5, alpha=0.5, color=f"C{i}", label=name)
ax.plot(*P_TRUE, "kx", ms=10, mew=2)
ax.set(xlabel=r"$\hat k_1$", ylabel=r"$\hat k_2$")
ax.legend(frameon=False, markerscale=3)
plt.show()

pd.DataFrame(
    {name: e.std(axis=0) / P_TRUE for name, e in estimates.items()},
    index=["rel. sd of k1", "rel. sd of k2"],
).round(3)

# %% [markdown]
# Weighting by the true noise gives the smallest scatter, as the
# likelihood principle promises: for large data sets, no unbiased
# estimator has a smaller variance than the maximum-likelihood estimate
# (the Cramér–Rao bound, which reappears as the Fisher information in
# @sec-fim). The weights are part of the statistical model. Getting
# them wrong rarely makes a fit fail, but it throws away information, and
# it makes every uncertainty computed from the fit wrong.
#
# ## Heteroscedastic and relative noise {#sec-relative-noise}
#
# A constant $\sigma$ per observable is the exception. Fluorescence,
# Western blots, mass spectrometry and most other assays have errors that
# grow with the signal: a few percent of the value, plus a floor from the
# background that dominates near zero. The standard two-component model
# [@rocke1995; @kreutz2007] combines an absolute part $\sigma_\mathrm{abs}$
# and a relative part $\sigma_\mathrm{rel}$,
#
# $$
# \sigma_i^2 = \sigma_\mathrm{abs}^2 + \sigma_\mathrm{rel}^2 \, \hat y_i^2 .
# $$ {#eq-two-component-noise}
#
# Noise whose variance changes from point to point is called
# *heteroscedastic*. Two questions arise that do not exist for constant
# noise.
#
# **Evaluate $\sigma_i$ on the data or on the prediction?** It is tempting
# to compute the weights once from the data, $\sigma_i = \sigma_\mathrm{rel}
# y_i$, and then run an ordinary weighted fit. But the data are noisy: a
# point that happens to come out low gets a small $\sigma_i$ and a large
# weight, a point that comes out high a small one. The fit is pulled
# towards the low points, and the estimates are biased downwards. The noise
# model of @eq-two-component-noise is about the *true* value, so $\sigma_i$
# belongs on the prediction $\hat y_i(p)$ [@carroll1988].
#
# **Keep the $\log \sigma$ term.** Once $\sigma_i$ depends on $p$, the
# second sum in @eq-gaussian-nll is no longer constant. Dropping it leaves
# $\sum_i \chi_i^2$, which the optimiser can reduce by making the
# prediction *larger*: a larger $\hat y_i$ means a larger $\sigma_i$ and
# smaller standardised residuals. The $\log \sigma_i$ term is exactly what
# penalises this.
#
# A third option is to transform the data. If the noise is *multiplicative*,
# $y_i = \hat y_i e^{\eta_i}$ with Gaussian $\eta_i$ (log-normal noise),
# then $\log y_i - \log \hat y_i$ is Gaussian with constant variance, and
# least squares on the logarithms is the maximum-likelihood estimate. For
# small $\sigma_\mathrm{rel}$ this is close to relative Gaussian noise. It
# cannot handle data at or below zero, which is one reason for keeping an
# absolute part in @eq-two-component-noise.
#
# To compare the options, we fit the first observable of the chain,
# $x(t) = x_0 e^{-k_1 t}$, with both $x_0$ and $k_1$ unknown, to data
# with purely relative Gaussian noise, $\sigma_\mathrm{rel} = 0.25$, and
# repeat for 300 data sets.

# %%
SIGMA_REL = 0.25
Q_TRUE = np.array([X0, P_TRUE[0]])  # x0, k1


def log_decay(q: np.ndarray) -> np.ndarray:
    """log x(t) for log-parameters q = (log x0, log k1)."""
    return q[0] - np.exp(q[1]) * T


def relative_noise_fits(y: np.ndarray) -> dict[str, np.ndarray]:
    """Estimates of (x0, k1) with five objectives for relative noise."""

    def pred(q):
        return np.exp(log_decay(q))

    def solve(residual):
        return least_squares(residual, x0=np.zeros(2)).x

    out = {
        "unweighted": solve(lambda q: pred(q) - y),
        "sigma from data": solve(lambda q: (pred(q) - y) / (SIGMA_REL * np.abs(y))),
        "sigma from prediction,\nno log term": solve(
            lambda q: (pred(q) - y) / (SIGMA_REL * pred(q))
        ),
    }
    out["log data"] = solve(lambda q: (log_decay(q) - np.log(np.abs(y))) / SIGMA_REL)

    def nll(q):  # @eq-gaussian-nll with sigma_i = SIGMA_REL * pred_i, up to a constant
        return np.sum(
            0.5 * ((y * np.exp(-log_decay(q)) - 1) / SIGMA_REL) ** 2
        ) + np.sum(log_decay(q))

    out["likelihood"] = minimize(
        nll, out["unweighted"], method="Nelder-Mead", options={"xatol": 1e-8}
    ).x
    return {name: np.exp(q) for name, q in out.items()}


rng = np.random.default_rng(1)
runs = [
    relative_noise_fits(
        X0 * np.exp(-P_TRUE[0] * T) * (1 + SIGMA_REL * rng.standard_normal(T.size))
    )
    for _ in range(300)
]
relative_estimates = {name: np.array([r[name] for r in runs]) for name in runs[0]}

# %%
# | label: fig-relative-noise
# | fig-cap: "Estimates of $x_0$ (left) and $k_1$ (right), relative to their true values, from 300 data sets with 25 % relative Gaussian noise. Weights computed from the noisy data bias $x_0$ by about $-14\\,\\%$; evaluating $\\sigma$ on the prediction but dropping the $\\log \\sigma$ term biases it upwards. The full likelihood is unbiased and has the smallest scatter. Least squares on log data is close to it, with a small bias because the noise is Gaussian, not log-normal. Unweighted least squares is unbiased but scatters widely."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=True)
names = list(relative_estimates)
for col, (ax, label) in enumerate(
    zip(axs, (r"$\hat x_0 / x_0$", r"$\hat k_1 / k_1$"), strict=True)
):
    values = [relative_estimates[name][:, col] / Q_TRUE[col] for name in names]
    ax.boxplot(values, orientation="horizontal", showfliers=False, widths=0.6)
    ax.axvline(1, color="0.5", lw=0.8, ls="--")
    ax.set(xlabel=label)
axs[0].set_yticks(range(1, len(names) + 1), names)
axs[0].invert_yaxis()
plt.show()

pd.DataFrame(
    {
        name: np.concatenate([e.mean(axis=0) / Q_TRUE - 1, e.std(axis=0) / Q_TRUE])
        for name, e in relative_estimates.items()
    },
    index=["bias x0", "bias k1", "rel. sd x0", "rel. sd k1"],
).T.round(3)

# %% [markdown]
# Both shortcuts bias the initial value $x_0$, in opposite directions.
# The decay rate $k_1$ is a *ratio* of values at different times, so a
# bias that scales all predictions by the same factor cancels in it, but
# its scatter still depends on the weighting. The log-data fit is biased
# by about $-3.5\,\%$, close to $-\sigma_\mathrm{rel}^2 / 2 \approx -3.1\,\%$: for
# Gaussian relative noise the logarithm of the data is shifted by
# $\mathbb{E}[\log(1 + \sigma_\mathrm{rel} \xi)] \approx
# -\sigma_\mathrm{rel}^2 / 2$, with $\xi$ standard normal. Had the noise
# been log-normal, the log fit would have been the exact likelihood, and
# the Gaussian one slightly off. The general point: an estimator is only
# unbiased and efficient for the noise model it was derived from.
#
# ## Robust losses and outliers {#sec-robust}
#
# Gaussian tails are thin. A point five standard deviations from the
# prediction has a probability density $e^{-12.5} \approx 4 \cdot 10^{-6}$
# times that of a point on the curve, so the likelihood treats it as
# nearly impossible and bends the fit to reduce it. Real data contain such
# points: a pipetting error, a saturated detector, a mislabelled sample.
# One of them can move a least-squares fit far from the other data.
#
# The effect is easiest to see in the per-point loss $g(\chi)$, the
# contribution of one standardised residual to $\mathcal{L}$, and its
# derivative $g'(\chi)$, the *influence* of the point on the fit
# [@hampel1986]. Up to the factor $1/\sigma_i$, the influence is the
# cotangent $w_i$ of @eq-loss-gradient. For the Gaussian,
# $g = \chi^2 / 2$ and $g' = \chi$: a point's pull grows without bound
# with its distance. Heavier-tailed noise models give losses that grow more
# slowly:
#
# - **Laplace noise**, $\operatorname{pr}(\eta) \propto e^{-|\eta| /
#   \sigma}$, gives $g = |\chi|$: least *absolute* deviations. The influence
#   is bounded, $g' = \operatorname{sign} \chi$, so every point pulls with
#   the same strength however far away it is. For a constant model, the
#   estimate is the median instead of the mean.
# - **Huber's loss** [@huber1964] is quadratic for $|\chi| \le c$ and linear
#   beyond, $g = c|\chi| - c^2/2$. It behaves like least squares for the
#   bulk of the data and like least absolute deviations for the outliers.
#   With $c = 1.345$ it loses only $5\,\%$ of the efficiency of least
#   squares when the noise really is Gaussian.
# - **Student's $t$ noise** with $\nu$ degrees of freedom [@lange1989]
#   gives $g = \tfrac{\nu + 1}{2} \log(1 + \chi^2 / \nu)$. Its influence
#   *decreases* again for large $|\chi|$: points far away are effectively
#   ignored. The price is a non-convex loss with possible local minima.
#   $\nu = 1$ is the Cauchy distribution; as $\nu \to \infty$ the Gaussian
#   is recovered.
#
# All four are negative log-likelihoods of a noise model (Huber's is the
# density that is Gaussian in the centre and Laplace in the tails), so they
# all keep the interpretation of @sec-observation-model. All of them also
# need a scale $\sigma$, because "far away" is measured in units of the
# noise.

# %%
# | label: fig-robust-losses
# | fig-cap: "Per-point losses $g(\\chi)$ (left) and influence functions $g'(\\chi)$ (right) of four noise models, against the standardised residual $\\chi$. The Gaussian influence grows linearly, so a single distant point can dominate a fit. Laplace and Huber bound the influence; Student's $t$ ($\\nu = 3$) lets it decay for distant points."
C_HUBER, NU = 1.345, 3.0
chi_grid = np.linspace(-6, 6, 400)
robust = {
    "Gaussian": (chi_grid**2 / 2, chi_grid),
    "Laplace": (np.abs(chi_grid), np.sign(chi_grid)),
    "Huber": (
        np.where(
            np.abs(chi_grid) <= C_HUBER,
            chi_grid**2 / 2,
            C_HUBER * np.abs(chi_grid) - C_HUBER**2 / 2,
        ),
        np.clip(chi_grid, -C_HUBER, C_HUBER),
    ),
    rf"Student $t$, $\nu = {NU:.0f}$": (
        (NU + 1) / 2 * np.log1p(chi_grid**2 / NU),
        (NU + 1) * chi_grid / (NU + chi_grid**2),
    ),
}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))
for name, (g, dg) in robust.items():
    ax1.plot(chi_grid, g, label=name)
    ax2.plot(chi_grid, dg)
ax1.set(xlabel=r"$\chi$", ylabel=r"$g(\chi)$", ylim=(0, 8))
ax2.set(xlabel=r"$\chi$", ylabel=r"influence $g'(\chi)$", ylim=(-3.5, 3.5))
ax1.legend(frameon=False)
plt.show()

# %% [markdown]
# To see the difference in a fit, we corrupt two of the $y$ measurements
# of @fig-chain-fit by adding $0.15$, fifteen standard deviations, and fit
# $k_1$ and $k_2$ to $y$ alone. `scipy.optimize.least_squares` implements
# Huber's loss (`loss="huber"`, with $c$ as `f_scale`) on the standardised
# residuals. The $t$ likelihood is not a sum of squares, so we minimise it
# directly, starting from the Huber estimate.

# %%
y_obs = data[:, 1].copy()
y_obs[[6, 13]] += 0.15
sigma_y = SIGMA[1]


def chi_y(q: np.ndarray) -> np.ndarray:
    return (chain(np.exp(q))[:, 1] - y_obs) / sigma_y


robust_fits = {
    "Gaussian": least_squares(chi_y, Q0).x,
    "Huber": least_squares(chi_y, Q0, loss="huber", f_scale=C_HUBER).x,
}
robust_fits["Student $t$"] = minimize(
    lambda q: np.sum((NU + 1) / 2 * np.log1p(chi_y(q) ** 2 / NU)),
    robust_fits["Huber"],
    method="Nelder-Mead",
    options={"xatol": 1e-8},
).x
robust_fits = {name: np.exp(q) for name, q in robust_fits.items()}
pd.DataFrame(robust_fits, index=["k1", "k2"]).T.assign(
    **{"rel. error k2": lambda df: df["k2"] / P_TRUE[1] - 1}
).round(3)

# %%
# | label: fig-robust-fit
# | fig-cap: "Fits of the chain to $y$ data with two outliers (open circles). The Gaussian fit bends towards them and underestimates $k_2$ by 10 %. Huber's loss reduces their pull, the Student-$t$ likelihood almost ignores them and stays close to the true curve (dashed)."
fig, ax = plt.subplots(figsize=(6, 3.4))
is_outlier = np.isin(np.arange(T.size), [6, 13])
ax.plot(T[~is_outlier], y_obs[~is_outlier], "o", ms=3, color="0.3")
ax.plot(T[is_outlier], y_obs[is_outlier], "o", ms=6, mfc="none", color="0.3")
ax.plot(t_fine, chain(P_TRUE, t_fine)[:, 1], color="0.5", ls="--", label="truth")
for i, (name, p) in enumerate(robust_fits.items()):
    ax.plot(t_fine, chain(p, t_fine)[:, 1], color=f"C{i}", label=name)
ax.set(xlabel="time", ylabel="$y$")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# Robust losses are a safety net, not a cleaning step. An outlier that
# appears in every replicate at the same time point is probably not an
# outlier but a feature of the dynamics that the model lacks. Fit with a
# robust loss, then look at which points it down-weighted, and decide
# whether they are measurement errors or evidence.
#
# ## Censored data {#sec-censoring}
#
# Assays have limits. Below a *limit of detection* $y_\mathrm{LOD}$, an
# instrument only reports that the value is low; above a saturation limit,
# that it is high. Such data are *censored*. Dropping them throws away the
# information that the value was small, and replacing them by a guess such
# as $y_\mathrm{LOD} / 2$ pretends a precision the measurement doesn't have.
# The likelihood handles them directly [@tobin1958]: a censored point
# contributes the *probability* of lying below the limit instead of a
# density. For Gaussian noise that is
#
# $$
# \operatorname{pr}(y_i \le y_\mathrm{LOD} \mid p)
# = \frac{1}{2} \operatorname{erfc}\!\left(
# \frac{\hat y_i(p) - y_\mathrm{LOD}}{\sqrt{2}\, \sigma_i} \right),
# $$ {#eq-censored}
#
# which is close to 1 when the prediction is well below the limit, so the
# point costs nothing, and falls off like a Gaussian tail when the
# prediction rises above it. The negative logarithm of @eq-censored takes
# the place of $\chi_i^2 / 2 + \log \sigma_i$ in @eq-gaussian-nll.
#
# ## Analysing residuals {#sec-residuals}
#
# Every result so far assumed that model and noise model are right. The
# residuals are where that assumption can be checked. If it holds, the
# standardised residuals of the fit behave like independent standard
# normal samples, and each way in which they fail to do so points to a
# different problem.
#
# - **Size: the $\chi^2$ test.** As noted after @fig-chain-fit, $\chi^2 =
#   \sum_i \chi_i^2$ at the fit is approximately $\chi^2$-distributed with
#   $n_y - m$ degrees of freedom. A value far in the upper tail means the
#   model misses the data by more than the noise allows, or the assumed
#   $\sigma_i$ are too small. A value far in the lower tail means the
#   $\sigma_i$ are too large, or the model is fitting the noise. The test
#   only makes sense with independently known noise: if $\sigma$ is
#   estimated from the same residuals, $\chi^2 \approx n_y - m$ by
#   construction.
# - **Order: runs and autocorrelation.** Noise has no memory. A model that
#   misses part of the dynamics leaves residuals that stay on one side of
#   zero for long stretches. The *runs test* [@wald1940] counts sign
#   changes and compares them with the number expected for random signs.
#   The *Ljung–Box test* [@ljung1978] sums the squared autocorrelations
#   $\mathrm{ac}(\tau)$ of the residual series at lags $\tau = 1, \dots,
#   \tau_\mathrm{max}$, $Q_\mathrm{LB} = n_y (n_y + 2)
#   \sum_\tau \mathrm{ac}(\tau)^2 / (n_y - \tau)$, which is approximately
#   $\chi^2$-distributed with $\tau_\mathrm{max}$ degrees of freedom for
#   white noise.
# - **Spread: residuals against the prediction.** A funnel shape, with
#   residuals growing with $\hat y_i$, is the signature of relative noise
#   fitted as if it were constant (@sec-relative-noise).
# - **Tails: a normal quantile–quantile plot.** Sorted residuals against
#   normal quantiles lie on a straight line for Gaussian noise; heavy tails
#   bend away at both ends and call for a robust loss (@sec-robust).
#
# As an example of a wrong model, suppose we believed that both steps of
# the chain have the same rate constant, $k_1 = k_2 = k$. Then
# $y(t) = x_0 k t e^{-k t}$, the limit of @eq-chain-solution for $k_2 \to
# k_1$, with one parameter. We fit it and the correct model to the
# outlier-free $y$ data of @fig-chain-fit.

# %%
y_clean = data[:, 1]


def y_equal_rates(k: float, t: np.ndarray = T) -> np.ndarray:
    return X0 * k * t * np.exp(-k * t)


k_hat = least_squares(
    lambda q: (y_equal_rates(np.exp(q[0])) - y_clean) / sigma_y, [0.0]
).x


def chi_correct(q: np.ndarray) -> np.ndarray:
    return (chain(np.exp(q))[:, 1] - y_clean) / sigma_y


p_y = np.exp(least_squares(chi_correct, Q0).x)
residuals = {
    "two rate constants": (chain(p_y)[:, 1] - y_clean) / sigma_y,
    "equal rate constants": (y_equal_rates(np.exp(k_hat[0])) - y_clean) / sigma_y,
}
n_params = {"two rate constants": 2, "equal rate constants": 1}


def runs_p_value(r: np.ndarray) -> float:
    """Two-sided p-value of the runs test of the signs of r (normal approximation)."""
    pos, neg = np.sum(r > 0), np.sum(r < 0)
    n = pos + neg
    runs = 1 + np.sum(np.sign(r[1:]) != np.sign(r[:-1]))
    mean = 2 * pos * neg / n + 1
    var = 2 * pos * neg * (2 * pos * neg - n) / (n**2 * (n - 1))
    return 2 * stats.norm.sf(abs(runs - mean) / np.sqrt(var))


def ljung_box_p_value(r: np.ndarray, max_lag: int = 5) -> float:
    r = r - r.mean()
    n = len(r)
    ac = np.array([np.sum(r[lag:] * r[:-lag]) for lag in range(1, max_lag + 1)])
    ac /= np.sum(r**2)
    q_lb = n * (n + 2) * np.sum(ac**2 / (n - np.arange(1, max_lag + 1)))
    return stats.chi2.sf(q_lb, max_lag)


pd.DataFrame(
    {
        name: {
            "chi2": np.sum(r**2),
            "dof": len(r) - n_params[name],
            "chi2 p-value": stats.chi2.sf(np.sum(r**2), len(r) - n_params[name]),
            "runs p-value": runs_p_value(r),
            "Ljung-Box p-value": ljung_box_p_value(r),
        }
        for name, r in residuals.items()
    }
).T.round(4)

# %% [markdown]
# The correct model passes all three tests. The equal-rates model fails all
# of them: its $\chi^2$ is more than 300 times too large for 23 degrees of
# freedom, and its residuals are strongly ordered in time
# (@fig-residuals). The shape of the residuals hints at *what* is wrong:
# with a single timescale, the model cannot match the fast rise and the
# slow decay of $y$ at the same time.

# %%
# | label: fig-residuals
# | fig-cap: "Standardised residuals of the correct model (left) and of the model with equal rate constants (middle) against time, and a normal quantile–quantile plot of both (right). The correct model's residuals are scattered without order and lie on the diagonal of the Q–Q plot. The wrong model's residuals form long runs of one sign, a systematic pattern that is far larger than the noise."
fig, axs = plt.subplots(
    1, 3, figsize=(7.5, 2.8), width_ratios=[1, 1, 0.9], layout="constrained"
)
for i, (ax, (name, r)) in enumerate(zip(axs[:2], residuals.items(), strict=True)):
    ax.plot(T, r, "o-", ms=3, lw=0.6, color=f"C{i}")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(title=name, xlabel="time")
    theoretical = stats.norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
    axs[2].plot(theoretical, np.sort(r), "o", ms=3, color=f"C{i}")
axs[0].set_ylabel(r"$\chi_i$")
axs[2].plot([-2.5, 2.5], [-2.5, 2.5], color="0.6", lw=0.8)
axs[2].set(xlabel="normal quantile", ylabel=r"sorted $\chi_i$", title="Q–Q plot")
plt.show()

# %% [markdown]
# **Where $\sigma$ comes from.** All of these checks, and every later use
# of the likelihood, need the noise level, and it should not come from the
# fit itself. The best source is replicates: repeated measurements under
# the same conditions, whose pooled standard deviation estimates $\sigma$
# without any model. Without replicates, neighbouring points of a smooth
# time course can stand in for them [@gasser1986]. Each point is compared
# with the polynomial through its neighbours, which removes the smooth
# trend but not the noise. With two neighbours on each side and equal
# spacing, the cubic through them predicts the centre point as $(-y_{i-2}
# + 4 y_{i-1} + 4 y_{i+1} - y_{i+2}) / 6$, and the difference to $y_i$,
# divided by $\sqrt{35/18}$ to account for the noise of the neighbours,
# has variance $\sigma^2$:


# %%
def neighbour_sigma(y: np.ndarray) -> float:
    """Noise from pseudo-residuals against the cubic through two neighbours a side."""
    fitted = (-y[:-4] + 4 * y[1:-3] + 4 * y[3:-1] - y[4:]) / 6
    pseudo = (y[2:-2] - fitted) / np.sqrt(35 / 18)
    return float(np.sqrt(np.mean(pseudo**2)))


print("estimated sigma of x and y:", [round(neighbour_sigma(c), 4) for c in data.T])
print("true sigma:                ", SIGMA.tolist())

# %% [markdown]
# The estimates come within about 25 % of the true values from a single
# time course of 24 points, without fitting any model.
#
# ## Likelihoods in MxlPy {#sec-likelihoods-mxlpy}
#
# MxlPy's fit functions (`fit.steady_state`, `fit.time_course`,
# `fit.protocol_time_course` and their multi-start, ensemble and joint
# variants) take the objective as `loss_fn`, a function of the prediction
# and the data. The module `mxlpy.fit.losses` provides two kinds.
#
# **Heuristic losses.** `rmse` (the default), `mean_squared`, `mae`,
# `mean_absolute_percentage` and `mean_squared_logarithmic` measure the
# distance between data and prediction. By default, the fit functions
# compare them after standard scaling (`standard_scale=True`): each column
# of the data and the prediction is shifted by the mean and divided by
# the standard deviation of that column's data, as in @sec-weighting. Each
# heuristic loss corresponds to one of the noise models above:
#
# | Loss | Minimiser equals the maximum-likelihood estimate for |
# |---|---|
# | `mean_squared`, `rmse` | Gaussian noise, $\sigma$ per observable proportional to the spread of its data (with standard scaling) or one common $\sigma$ (without) |
# | `mae` | Laplace noise, scale as above |
# | `mean_absolute_percentage` | Laplace noise with scale proportional to $\lvert y_i \rvert$ (evaluated on the data, as in @fig-relative-noise) |
# | `mean_squared_logarithmic` | Gaussian noise on $\log(1 + y_i)$, approximately multiplicative noise for $y_i \gg 1$ |
#
# `rmse` and `mean_squared` have the same minimiser, since one is a
# monotone function of the other. Their values, though, are not
# log-likelihoods, and nothing in them knows the actual measurement noise.
#
# **The Gaussian likelihood.** `fit.GaussianNll(noise)` is
# @eq-gaussian-nll up to its constant, $\tfrac12 \sum_i \chi_i^2$ plus the
# $\log \sigma_i$ terms where they matter. Its `noise` is a $\sigma$ (one
# value, one per observable, or a `DataFrame` with one per data point) or
# a `fit.Noise`, which implements @eq-two-component-noise with
# `absolute` and `relative` parts (or $\sigma = \sigma_\mathrm{abs} +
# \sigma_\mathrm{rel} |\hat y|$ with `form="sd"`), evaluated on the
# prediction as @sec-relative-noise requires, and detection limits
# (`lower_limit`, `upper_limit`) for censored data as in @eq-censored. A
# likelihood loss is always compared in data units: standard scaling is
# switched off for it, because its $\sigma$ is in data units. The same
# `Noise` object is accepted wherever MxlPy needs a noise model, for
# example by `fit.Condition`, `fit.mcmc` and
# `identify.fisher_information`.
#
# We fit the chain to data with two-component noise. Here `noise.sigma`
# evaluates @eq-two-component-noise on the true trajectory to simulate the
# data.

# %%
# | warning: false
from mxlpy import Model, Simulator, fit, fns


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


truth = (
    Simulator(chain_model()).simulate_time_course(T).get_result().unwrap_or_err()
).variables.loc[T]
noise = fit.Noise(absolute=0.01, relative=0.1)
rng = np.random.default_rng(4)
noisy = truth + noise.sigma(truth) * rng.standard_normal(truth.shape)

nll_fit = fit.time_course(
    chain_model(),
    p0={"k1": 1.0, "k2": 3.0},
    data=noisy,
    loss_fn=fit.GaussianNll(noise),
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
).unwrap_or_err()
print({k: round(float(v), 4) for k, v in nll_fit.best_pars.items()})
print(f"negative log-likelihood: {nll_fit.loss:.2f}")

# %% [markdown]
# `LeastSquaresMinimizer` wraps `scipy.optimize.least_squares`, which needs
# a vector of residuals whose sum of squares is the objective. For constant
# noise that vector is $\chi$. With a relative part, MxlPy appends a second
# block of residuals, $\pm\sqrt{2 \log(\sigma_i / \sigma_\mathrm{abs})}$,
# whose squares add up to twice the $\log \sigma_i$ terms (relative to the
# constant $\log \sigma_\mathrm{abs}$). The square root exists because
# @eq-two-component-noise keeps $\sigma_i \ge \sigma_\mathrm{abs}$, so the
# least-squares form is exact. Purely relative noise, $\sigma_\mathrm{abs}
# = 0$, has no such form, and MxlPy then asks for a scalar minimizer such
# as `fit.LocalScipyMinimizer`.
#
# **Other noise models.** A `loss_fn` can be any function of the
# prediction and the data that returns a float. Setting the class
# attribute `is_likelihood = True` marks it as a negative log-likelihood:
# the fit then compares data and prediction in data units, like
# `GaussianNll`, and functions that interpret loss differences (such as
# the profile-likelihood thresholds of `mxlpy.identify`) treat it as
# calibrated. The Student-$t$ likelihood of @sec-robust takes a few lines.
# Since it is not a sum of squares, it goes with a scalar minimizer.

# %%
# | warning: false
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class StudentTNll:
    """Negative log-likelihood of Student-t noise with scale sigma, up to a constant."""

    sigma: float
    nu: float = 3.0
    is_likelihood: ClassVar[bool] = True

    def __call__(self, y_pred: pd.DataFrame, y_true: pd.DataFrame) -> float:
        chi = ((y_pred - y_true) / self.sigma).to_numpy().ravel()
        chi = chi[np.isfinite(chi)]
        return float(np.sum((self.nu + 1) / 2 * np.log1p(chi**2 / self.nu)))


outlier_data = pd.DataFrame({"y": y_obs}, index=T)
for loss_fn in (fit.GaussianNll(sigma_y), StudentTNll(sigma_y)):
    result = fit.time_course(
        chain_model(),
        p0={"k1": 1.0, "k2": 3.0},
        data=outlier_data,
        loss_fn=loss_fn,
        minimizer=fit.LocalScipyMinimizer(method="Nelder-Mead"),
        transform="log",
    ).unwrap_or_err()
    print(
        f"{type(loss_fn).__name__:12}",
        {k: round(float(v), 3) for k, v in result.best_pars.items()},
    )

# %% [markdown]
# Both agree with the hand-built fits of @sec-robust. (Huber's loss could
# be written the same way.)
#
# **Diagnostics.** `mxlpy.fit.diagnostics` implements the checks of
# @sec-residuals: `estimate_sigma` (pooled replicates, or the
# neighbouring-point pseudo-residuals above), `chi2_test` on a Gaussian
# negative log-likelihood (twice the loss is $\chi^2$), and
# `check_residuals`, which runs the runs test and the Ljung–Box test on
# every observable of every data set and flags the ones that fail at a
# Bonferroni-corrected level. Applied to the two-component-noise fit:

# %%
# | warning: false
fitted = (
    Simulator(nll_fit.model).simulate_time_course(T).get_result().unwrap_or_err()
).variables.loc[T]
standardised = (fitted - noisy) / noise.sigma(fitted)
print("estimated sigma (data only):", fit.estimate_sigma(noisy).round(4).to_dict())
check = fit.check_residuals({"chain": standardised})
print("residuals white:", check.passed)
check.table.round(3)

# %% [markdown]
# Two caveats from the implementation are worth knowing. `estimate_sigma`
# returns one $\sigma$ per observable, an average over the time course, so
# for relative noise it describes the typical point, not each point. And
# `chi2_test` is only valid for constant noise without censoring: with a
# relative part, `GaussianNll` includes the $\log \sigma_i$ terms, and
# twice its value is no longer $\chi^2$-distributed. For the constant-noise
# fit of @fig-chain-fit, the test reads:

# %%
gof = fit.chi2_test(nll=0.5 * np.sum(chi**2), n_data=data.size, n_parameters=2)
print(gof, "passed at 5 %:", gof.passed(0.05))

# %% [markdown]
# **Fuzzy fitting.** `mxlpy.fuzzy.thompson_sampling` takes a different
# route that needs no noise model at all. Every parameter gets a grid of
# candidate values, and every candidate a Beta distribution describing how
# likely a simulation with it is to be *acceptable*. Each iteration draws
# from these distributions, picks per parameter the candidate with the
# largest draw, simulates, and counts the run as a success if the RMSE
# between simulated variables and data is below a threshold (the `rtol`
# argument, in data units), else as a failure, for all chosen candidates
# alike [@thompson1933; @russo2018]. In terms of this chapter, the
# implied likelihood is an indicator, 1 inside a ball of radius `rtol`
# around the data and 0 outside, as in approximate Bayesian computation
# [@beaumont2002]. The sampler concentrates its simulations on candidates
# that keep succeeding, so the success counts show which values are
# compatible with the data at that tolerance (@fig-thompson). The result
# depends on `rtol` the way a Gaussian fit depends on $\sigma$, and since
# acceptance is all-or-nothing, the counts don't give calibrated
# likelihood ratios.

# %%
# | label: fig-thompson
# | fig-cap: "Thompson sampling of $k_1$ and $k_2$ on log-spaced grids of 21 candidates each: 600 simulations against the two-component-noise data, accepting runs with an RMSE below 0.1. Light bars: simulations run with each candidate; dark bars: accepted ones. Failing candidates are tried less and less often, and the accepted runs cluster at the true values (dashed)."
import contextlib
import io

from mxlpy.fuzzy import ThompsonState, thompson_sampling

grid = np.geomspace(0.1, 10, 21)
with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
    state = thompson_sampling(
        chain_model(),
        data=noisy,
        state=ThompsonState.from_parameter_values({"k1": grid, "k2": grid}),
        rtol=0.1,
        n=600,
        parallel=False,
    )

fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
for ax, (name, table), true in zip(axs, state.state.items(), P_TRUE, strict=True):
    accepted = table["success"] - 1  # both counts start at 1 (a flat Beta prior)
    ax.bar(
        np.log10(table["x"]),
        accepted + table["fail"] - 1,
        width=0.08,
        color="C0",
        alpha=0.3,
    )
    ax.bar(np.log10(table["x"]), accepted, width=0.08, color="C0")
    ax.axvline(np.log10(true), color="0.5", ls="--", lw=0.8)
    ax.set(xlabel=rf"$\log_{{10}} {name[0]}_{name[1]}$")
axs[0].set_ylabel("simulations")
plt.show()

# %% [markdown]
# ## Summary
#
# - Every loss is a negative log-likelihood of some noise model; choosing a
#   loss means choosing that model. Writing the noise model down first
#   makes the assumption explicit and gives the loss values a meaning.
# - Least squares weighted by $1/\sigma_i^2$ is the maximum-likelihood
#   estimate for independent Gaussian noise. Unweighted and standard-scaled
#   least squares assume equal or data-derived noise levels and waste
#   information when that is wrong.
# - Heteroscedastic noise, $\sigma_i^2 = \sigma_\mathrm{abs}^2 +
#   \sigma_\mathrm{rel}^2 \hat y_i^2$, must be evaluated on the prediction,
#   and the $\log \sigma_i$ term must be kept; shortcuts bias the
#   estimates. Least squares on log data is the likelihood for log-normal
#   noise.
# - Heavy-tailed noise models (Laplace, Huber, Student's $t$) bound or
#   remove the influence of outliers; they still need a noise scale.
# - Censored measurements enter the likelihood as probabilities of lying
#   beyond the limit.
# - Standardised residuals of a good fit look like white standard normal
#   noise. The $\chi^2$ test checks their size, runs and Ljung–Box tests
#   their order, plots against the prediction and Q–Q plots their spread
#   and tails. The noise level for these checks should come from
#   replicates or neighbouring points, not from the fit.
# - In MxlPy, `fit.GaussianNll` with `fit.Noise` makes a fit a
#   maximum-likelihood estimate, any function with `is_likelihood = True`
#   adds another noise model, and `fit.diagnostics` checks the result.
#
# **In the MxlPy documentation:** *Fitting* (loss functions, standard
# scaling, measurement noise with relative errors and detection limits,
# custom loss functions), *Fitting lab* (noise estimation, $\chi^2$ and
# residual tests in a guided workflow) and *Fuzzy fitting* (Thompson
# sampling).
