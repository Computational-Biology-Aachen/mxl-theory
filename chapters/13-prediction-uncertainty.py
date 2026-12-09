# %% [markdown]
# # Prediction uncertainty {#sec-prediction-uncertainty}
#
# Models are rarely fitted for the sake of their parameters. They are
# fitted to predict: the time course of an unmeasured species, the
# response to a perturbation that hasn't been tried, the outcome of the
# next experiment. The previous chapters quantified how well the data
# determine the parameters, through confidence intervals
# (@sec-identifiability) or a posterior (@sec-bayesian). This chapter
# carries that uncertainty through to the predictions.
#
# That step is not a formality. A prediction can be precise although
# every parameter it depends on is poorly determined, because the data
# fix exactly the combination it needs; that is the reason sloppy models
# can still be useful (@sec-sloppiness). The opposite happens as well:
# well-determined parameters can give a vague prediction far outside the
# conditions that were measured. Parameter intervals alone don't tell
# which case applies.
#
# Three routes lead from parameter to prediction uncertainty, in the same
# order as for parameters in @sec-identifiability: linearising the
# prediction around the fit (the delta method), sampling parameters and
# simulating each sample (Monte Carlo propagation), and profiling the
# likelihood along the prediction itself (the prediction profile
# likelihood). They differ in cost and in what they assume, and on a
# practically non-identifiable model they give strikingly different
# answers. The chapter then turns to bands over time, to intervals for new
# measurements rather than for the model output, and to MxlPy's
# `identify` and `mc` modules.
#
# ## Predictions as functions of the parameters {#sec-pred-setting}
#
# A *prediction* is any scalar model output that is not part of the data:
# a variable, flux or derived quantity at some time or in steady state,
# possibly in a condition with other initial values, parameters or
# inputs. Like the outputs $\hat y_i(p)$ of the fit, it is a function of
# the parameters, written $\hat y_\star(p)$. Its estimate is $\hat
# y_\star(\hat p)$, and the question is which other values are compatible
# with the data. Two kinds of interval answer different versions of that
# question:
#
# - A *confidence interval* of the prediction contains the noise-free
#   model output $\hat y_\star$ with the stated probability. It reflects
#   parameter uncertainty only and shrinks to a point for infinitely many
#   data.
# - A *prediction interval* for a new measurement $y_\star = \hat
#   y_\star + \eta_\star$ also includes that measurement's noise. It never
#   becomes narrower than the noise itself, and it is what a new data
#   point has to be compared with (@sec-validation).
#
# Most of the chapter is about the first kind. A *band* is a confidence
# interval at every time of a time course; @sec-prediction-bands
# explains why a band of pointwise intervals is not a confidence region
# for the whole curve.
#
# The running example is an enzyme assay that was designed badly, in a
# way that happens often. The substrate of a Michaelis–Menten reaction is
# consumed from $s_0 = 0.5$, $\dot s = -V_\mathrm{max} s / (K_m + s)$, and
# measured 20 times between $t = 0.5$ and $10$ with noise $\sigma = 0.01$.
# The true values are $V_\mathrm{max} = 1$ and $K_m = 5$, so all
# measurements are taken well below $K_m$, where the rate is
# approximately linear, $V_\mathrm{max} s / K_m$. As in the example of
# @sec-posterior-profile, the data determine the ratio $V_\mathrm{max} /
# K_m$ well and $K_m$ hardly at all. The equation has a closed-form
# solution [@schnell1997]: integrating $(1 + K_m / s) \, \dot s =
# -V_\mathrm{max}$ gives $s + K_m \ln s = s_0 + K_m \ln s_0 -
# V_\mathrm{max} t$, which the Lambert $W$ function, the inverse of $w
# e^w$, solves for $s$:
#
# $$
# s(t) = K_m \, W\!\left( \frac{s_0}{K_m}
# \exp \frac{s_0 - V_\mathrm{max} t}{K_m} \right) .
# $$ {#eq-mm-integrated}
#
# SciPy's `wrightomega` evaluates $W(e^z)$ directly, which avoids
# overflowing the exponential for small $K_m$. We fit $\log V_\mathrm{max}$
# and $\log K_m$ within the box $[10^{-3}, 10^4]$.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares
from scipy.special import wrightomega

T = np.linspace(0.5, 10.0, 20)
SIGMA = 0.01
P_TRUE = np.array([1.0, 5.0])  # (V_max, K_m)
LOG_BOUNDS = tuple(np.log([1e-3, 1e4]))


def substrate(p: np.ndarray, t: float | np.ndarray, s0: float = 0.5) -> np.ndarray:
    """s(t) of @eq-mm-integrated for p = (V_max, K_m); p may hold arrays."""
    vmax, km = p
    with np.errstate(all="ignore"):
        z = np.log(s0 / km) + (s0 - vmax * np.asarray(t)) / km
        return km * wrightomega(z).real


def residuals(theta: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (substrate(np.exp(theta), T) - y) / SIGMA


def loss(theta: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * float(np.sum(residuals(theta, y) ** 2))


def fit_assay(y: np.ndarray) -> np.ndarray:
    """Least-squares fit of theta = log(V_max, K_m) to substrate data."""
    return least_squares(residuals, np.log([0.5, 2.0]), args=(y,), bounds=LOG_BOUNDS).x


rng = np.random.default_rng(0)
data = substrate(P_TRUE, T) + SIGMA * rng.standard_normal(T.size)
theta_hat = fit_assay(data)
loss_hat = loss(theta_hat, data)
print("V_max, K_m:", np.exp(theta_hat).round(3))
print("V_max / K_m:", round(float(np.exp(theta_hat[0] - theta_hat[1])), 4))

# %% [markdown]
# The fit puts $K_m$ at about half its true value, and the ratio
# $V_\mathrm{max} / K_m$ close to its true $0.2$. To see what this means
# for predictions, we refit $V_\mathrm{max}$ with $K_m$ fixed at a few
# values along its profile and predict two new experiments: the same assay
# started from $s_0 = 0.2$, and a high-substrate assay from $s_0 = 20$,
# both at $t = 10$.


# %%
def low_assay(p: np.ndarray, t: float | np.ndarray = 10.0) -> np.ndarray:
    return substrate(p, t, s0=0.2)


def high_assay(p: np.ndarray, t: float | np.ndarray = 10.0) -> np.ndarray:
    return substrate(p, t, s0=20.0)


PREDICTIONS = {"low, s0 = 0.2": low_assay, "high, s0 = 20": high_assay}


def refit_vmax(km: float) -> np.ndarray:
    """Best theta with K_m fixed."""

    def res(u: np.ndarray) -> np.ndarray:
        return residuals(np.array([u[0], np.log(km)]), data)

    u = least_squares(res, [np.log(km) + theta_hat[0] - theta_hat[1]]).x
    return np.array([u[0], np.log(km)])


along = {km: refit_vmax(km) for km in (1.3, np.exp(theta_hat[1]), 10.0, 1000.0)}
pd.DataFrame(
    {
        f"K_m = {km:.3g}": {
            "V_max": np.exp(theta[0]),
            "loss increase": loss(theta, data) - loss_hat,
            **{name: g(np.exp(theta)) for name, g in PREDICTIONS.items()},
        }
        for km, theta in along.items()
    }
).round(3)

# %%
# | label: fig-same-fit
# | fig-cap: "Left: the substrate data (dots) and the best fits with $K_m$ fixed at four values along its profile, with $V_\\mathrm{max}$ refitted. All four describe the data within the noise. Right: their predictions for an assay started from $s_0 = 20$, which spread over most of the possible range. The dotted line is the truth."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
t_fine = np.linspace(0, 20, 201)
ax1.plot(T, data, "k.", ms=4)
for km, theta in along.items():
    ax1.plot(t_fine[:101], substrate(np.exp(theta), t_fine[:101]), lw=1)
    ax2.plot(t_fine, high_assay(np.exp(theta), t_fine), lw=1, label=f"$K_m$ = {km:.3g}")
ax2.plot(t_fine, high_assay(P_TRUE, t_fine), "k:", lw=1)
ax1.set(xlabel="$t$", ylabel="$s$", title="fit, $s_0 = 0.5$")
ax2.set(xlabel="$t$", ylabel="$s$", title="prediction, $s_0 = 20$")
ax2.legend(frameon=False, fontsize="small")
plt.show()

# %% [markdown]
# The four parameter sets fit the data within the noise (the loss
# increases stay below the 95 % threshold of 1.92 from @sec-profile-ident).
# Their low-substrate predictions differ by about a third. At high
# substrate they disagree completely, by a factor of almost six. There
# the enzyme is saturated, and the substrate is consumed at a rate close
# to $V_\mathrm{max}$, which the data don't determine. The low-substrate
# prediction depends mostly on the well-determined ratio, the
# high-substrate one on $V_\mathrm{max}$ itself. The rest of the chapter
# quantifies this.
#
# ## Linearisation: the delta method {#sec-delta-method}
#
# The cheapest route expands the prediction to first order around the
# estimate, $\hat y_\star(p) \approx \hat y_\star(\hat p) + \nabla \hat
# y_\star^\top (p - \hat p)$ with the gradient $\nabla \hat y_\star =
# \partial \hat y_\star / \partial p$ at $\hat p$. A linear function of an
# approximately Gaussian estimate with covariance $\Sigma$ is itself
# approximately Gaussian, with variance
#
# $$
# \operatorname{Var}\bigl(\hat y_\star(\hat p)\bigr) \approx
# \nabla \hat y_\star^\top \, \Sigma \, \nabla \hat y_\star ,
# \qquad
# \operatorname{se}(\hat y_\star) = \sqrt{\nabla \hat y_\star^\top \,
# \Sigma \, \nabla \hat y_\star} .
# $$ {#eq-delta-method}
#
# This is the *delta method* [@pawitan2001]. With $\Sigma =
# \mathcal{I}^{-1}$ from @eq-asymptotic-covariance it costs one
# sensitivity evaluation of the data (for $\mathcal{I}$) and one of the
# prediction (for its gradient, @sec-local-sensitivities), and the Wald
# interval of the prediction is $\hat y_\star(\hat p) \pm 1.96 \,
# \operatorname{se}(\hat y_\star)$. Positive predictions are better
# linearised in $\log \hat y_\star$ and $\theta = \log p$, which gives
# intervals that are symmetric in relative terms.
#
# In the eigenbasis of the Fisher information (@eq-fim-eigen),
# @eq-delta-method becomes
#
# $$
# \operatorname{Var}\bigl(\hat y_\star(\hat p)\bigr) \approx
# \sum_{k=1}^{m} \frac{\bigl(\nabla \hat y_\star^\top \psi_k\bigr)^2}
# {\varsigma_k^2} .
# $$ {#eq-delta-eigen}
#
# A small eigenvalue $\varsigma_k^2$ only matters if the prediction's
# gradient has a component along its eigenvector. A prediction that
# depends only on stiff combinations of the parameters is precise however
# sloppy the model is: this is the formal version of the observation of
# @gutenkunst2007 quoted in @sec-sloppiness. For the assay, the stiff
# direction is $\log V_\mathrm{max} - \log K_m$, and the sloppy one moves
# both parameters together.


# %%
def log_gradient(g, theta: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Gradient of log g with respect to theta = log p, by central differences."""
    return np.array(
        [
            (np.log(g(np.exp(theta + h * e))) - np.log(g(np.exp(theta - h * e))))
            / (2 * h)
            for e in np.eye(theta.size)
        ]
    )


def delta_interval(g, theta: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """95 % delta-method interval of g, linearised in log g and log p."""
    grad = log_gradient(g, theta)
    se = np.sqrt(grad @ cov @ grad)
    value = float(g(np.exp(theta)))
    return value * np.exp(-1.96 * se), value * np.exp(1.96 * se)


s_chi = least_squares(
    residuals, theta_hat, args=(data,), bounds=LOG_BOUNDS
).jac  # residual Jacobian in theta at the optimum
cov_hat = np.linalg.inv(s_chi.T @ s_chi)
eigenvalues, eigenvectors = np.linalg.eigh(s_chi.T @ s_chi)
print("eigenvalues of I:", eigenvalues.round(3))
print("sloppy eigenvector:", eigenvectors[:, 0].round(3))

intervals = {
    name: {
        "truth": float(g(P_TRUE)),
        "estimate": float(g(np.exp(theta_hat))),
        "delta method": delta_interval(g, theta_hat, cov_hat),
    }
    for name, g in PREDICTIONS.items()
}
for name, g in PREDICTIONS.items():
    grad = log_gradient(g, theta_hat)
    print(f"{name}: gradient . sloppy eigenvector = {grad @ eigenvectors[:, 0]:.3f}")

# %% [markdown]
# The two eigenvalues differ by almost four orders of magnitude, and the
# sloppy eigenvector, $\pm(0.66, 0.75)$, moves $\log V_\mathrm{max}$ and
# $\log K_m$ together. Locally, the two predictions look alike: their
# gradients have components of similar size along the sloppy direction,
# so the delta method gives both a relative standard error of 12 to 14 %.
# @fig-same-fit showed that globally they are very different. Along the
# valley, the low-substrate prediction soon levels off, while the
# high-substrate prediction keeps changing over three orders of magnitude
# of $K_m$. A first-order expansion at $\hat p$ cannot see this. The
# intervals are collected below, together with those of the other
# methods.
#
# The delta method has two weaknesses, and they compound. It linearises
# the prediction, which fails when $\hat y_\star$ is strongly curved over
# the range of plausible parameters. And it relies on $\Sigma$, the
# linearised parameter uncertainty, which @sec-fim showed to be
# misleading for poorly determined parameters: its ellipse is symmetric
# around $\hat p$ in whatever coordinates it is computed, while the actual
# confidence region of $K_m$ is bounded on one side only. Where the
# linearisation is good, the delta method is accurate and by far the
# cheapest option, and it is what optimal experimental design builds on
# (@sec-experimental-design).
#
# ## Monte Carlo propagation {#sec-mc-propagation}
#
# Monte Carlo propagation removes the linearisation of the prediction.
# Draw $n_\mathrm{MC}$ parameter vectors $p^{[i]}$ from a distribution
# that represents the parameter uncertainty, simulate each, and read off
# the empirical quantiles of $\hat y_\star(p^{[i]})$. The model is
# evaluated exactly, so curvature and saturation of the prediction are
# captured, and quantiles transform correctly under monotone maps: the
# median of $\log \hat y_\star$ is the logarithm of the median of $\hat
# y_\star$. The price is $n_\mathrm{MC}$ simulations, and a Monte Carlo
# error that decreases only as $1 / \sqrt{n_\mathrm{MC}}$. The standard
# error of an estimated quantile $q_\alpha$ is $\sqrt{\alpha (1 - \alpha)
# / n_\mathrm{MC}} / \operatorname{pr}(q_\alpha)$ [@efron1993], so the
# tails of a 95 % interval need a few thousand samples to be stable to a
# few per cent.
#
# The method is only as good as the distribution it samples. Three
# choices are common.
#
# - **The Gaussian approximation** $p \sim \mathcal{N}(\hat p, \Sigma)$,
#   or in log coordinates, with the covariance of @sec-fim. It removes the
#   linearisation of the prediction, but not that of the parameters.
# - **Posterior samples** from MCMC or SMC (@sec-bayesian). These follow
#   the actual shape of the likelihood, and the quantiles of $\hat
#   y_\star(p^{[i]})$ are the credible interval of the prediction. In
#   directions that the data don't constrain, the prior determines the
#   result, exactly as for parameters (@sec-posterior-profile).
# - **The parametric bootstrap**: simulate new data sets from $\hat p$,
#   refit each, and use the refitted parameters as samples [@efron1993].
#   This needs one fit per sample, which makes it expensive, and it
#   inherits the difficulties of the fits in flat directions that
#   @fig-fim-ellipse showed.
#
# We propagate the Gaussian approximation in log coordinates and the
# posterior with log-normal priors of median 1 and standard deviation 2
# in $\log V_\mathrm{max}$ and $\log K_m$. With two parameters, the
# posterior doesn't need MCMC. We evaluate it on a fine grid in $\log K_m$
# and $\log (V_\mathrm{max} / K_m)$, coordinates that follow the valley
# (the change of coordinates has unit Jacobian), and draw grid points in
# proportion to their posterior mass. The tail of this posterior in $K_m$
# is long and thin, which makes it a hard case for random-walk samplers:
# short chains undersample it, and with it the lower end of the
# high-substrate prediction. The closed form makes each prediction a
# vectorised function evaluation.

# %%
N_MC = 4000


def gaussian_sample(theta: np.ndarray, cov: np.ndarray, n: int) -> np.ndarray:
    """Draws of p from N(theta, cov) in log coordinates, clipped to the box."""
    return np.exp(np.clip(rng.multivariate_normal(theta, cov, n), *LOG_BOUNDS))


gaussian_draws = gaussian_sample(theta_hat, cov_hat, N_MC)

PRIOR_SD = 2.0
log_km = np.linspace(np.log(0.2), LOG_BOUNDS[1], 1200)
log_ratio = theta_hat[0] - theta_hat[1] + np.linspace(-0.5, 0.5, 500)
LK, LR = np.meshgrid(log_km, log_ratio, indexing="ij")
grid = np.exp(np.stack([LK + LR, LK]))  # (V_max, K_m) on the grid
grid_delta = (
    0.5 * np.sum(((substrate(grid[..., None], T) - data) / SIGMA) ** 2, axis=-1)
    - loss_hat
)
log_post = -grid_delta - 0.5 * ((LK + LR) ** 2 + LK**2) / PRIOR_SD**2
weights = np.exp(log_post - log_post.max()).ravel()
picked = rng.choice(weights.size, N_MC, p=weights / weights.sum())
posterior_draws = grid.reshape(2, -1)[:, picked].T

print(
    "posterior 95 % interval of K_m:",
    np.quantile(posterior_draws[:, 1], [0.025, 0.975]).round(2),
)
for name, g in PREDICTIONS.items():
    for method, draws in [
        ("Gaussian MC", gaussian_draws),
        ("posterior", posterior_draws),
    ]:
        intervals[name][method] = tuple(np.quantile(g(draws.T), [0.025, 0.975]))

# %% [markdown]
# The comparison follows once the last method is in place.
#
# ## Prediction profile likelihood {#sec-prediction-profile}
#
# The profile likelihood of @sec-profile-ident applies to any function of
# the parameters, not only to a parameter itself [@kreutz2012]. The
# *prediction profile* is the best objective among all parameters that
# predict a given value $y_\star$,
#
# $$
# \mathcal{L}_\mathrm{prof}(y_\star) =
# \min_{p \,:\, \hat y_\star(p) = y_\star} \mathcal{L}(p) ,
# $$ {#eq-prediction-profile}
#
# and the likelihood-ratio confidence interval of the prediction contains
# all $y_\star$ with $\mathcal{L}_\mathrm{prof}(y_\star) -
# \mathcal{L}(\hat p) < \tfrac12 \chi^2_{1, 0.95}$. For a parameter,
# $\hat y_\star(p) = p_j$, this is @eq-profile-likelihood. Like the
# parameter profile, it makes no linearisation, it is invariant to
# reparametrisation of both the parameters and the prediction, and its
# coverage is close to nominal in nonlinear models, including
# non-identifiable ones [@kreutz2012; @villaverde2023].
#
# An equivalent description is often more intuitive. The interval
# contains exactly the values that $\hat y_\star$ takes on the set
# $\{p : \mathcal{L}(p) - \mathcal{L}(\hat p) < \tfrac12 \chi^2_{1,
# 0.95}\}$, so its bounds are the minimum and maximum of the prediction
# over that set. The threshold is that of one degree of freedom, however
# many parameters the model has, because the interval concerns one scalar
# quantity.
#
# The constraint in @eq-prediction-profile is awkward for an optimiser.
# @kreutz2012 replace it by a *pseudo data point*: the prediction is
# added to the fit as if it had been measured with value $z$ and standard
# deviation $\sigma_\star$,
#
# $$
# p^\dagger(z) = \arg\min_p \left[ \mathcal{L}(p) + \frac12
# \left( \frac{\hat y_\star(p) - z}{\sigma_\star} \right)^{\!2} \right] .
# $$ {#eq-pseudo-data}
#
# The minimiser $p^\dagger$ predicts some value $\hat y_\star(p^\dagger)$,
# usually between $\hat y_\star(\hat p)$ and $z$. Every other $p$ with the
# same prediction pays the same penalty, so none has a lower
# $\mathcal{L}$: $p^\dagger$ solves @eq-prediction-profile for $y_\star =
# \hat y_\star(p^\dagger)$. Each refit therefore gives an exact point
# $\bigl(\hat y_\star(p^\dagger), \mathcal{L}(p^\dagger)\bigr)$ of the
# profile, whatever $\sigma_\star$ is; stepping $z$ away from the
# estimate in both directions traces it. $\sigma_\star$ only controls how
# closely the prediction follows $z$. We step $z$ in $\log \hat y_\star$,
# with $\sigma_\star = 0.05$ on that scale, warm-starting each refit from
# the previous one, and stop each side once the profile crosses the
# threshold or the prediction stops moving because the parameters reached
# the box.

# %%
THRESHOLD = stats.chi2.ppf(0.95, 1) / 2


def prediction_profile(
    g, theta0: np.ndarray, y: np.ndarray, step: float = 0.05, max_steps: int = 100
) -> tuple[pd.Series, dict[int, str]]:
    """Profile of g by pseudo data points in log g (@eq-pseudo-data).

    Returns the loss increase indexed by the predicted value, and why each
    side stopped.
    """
    loss0, log_g0 = loss(theta0, y), np.log(g(np.exp(theta0)))
    points, status = {float(np.exp(log_g0)): 0.0}, {}
    for side in (-1, 1):
        start, previous, status[side] = theta0, log_g0, "max_steps"
        for k in range(1, max_steps + 1):
            z = log_g0 + side * k * step

            def res(theta: np.ndarray, z: float = z) -> np.ndarray:
                pseudo = (np.log(g(np.exp(theta))) - z) / 0.05
                return np.append(residuals(theta, y), pseudo)

            start = least_squares(res, start, bounds=LOG_BOUNDS).x
            log_g, delta = np.log(g(np.exp(start))), loss(start, y) - loss0
            points[float(np.exp(log_g))] = delta
            if delta > THRESHOLD:
                status[side] = "threshold"
                break
            if abs(log_g - previous) < 1e-3 * step:
                status[side] = "bound"
                break
            previous = log_g
    return pd.Series(points).sort_index(), status


def profile_interval(profile: pd.Series, status: dict[int, str]) -> tuple[float, float]:
    """Crossings of the threshold, or the most extreme prediction reached."""
    bounds = []
    centre = profile.idxmin()
    for side in (-1, 1):
        part = (
            profile[profile.index <= centre][::-1]
            if side < 0
            else profile[profile.index >= centre]
        )
        x, delta = part.index.to_numpy(), part.to_numpy()
        if status[side] == "threshold":
            i = int(np.argmax(delta > THRESHOLD))
            bounds.append(
                float(np.interp(THRESHOLD, delta[i - 1 : i + 1], x[i - 1 : i + 1]))
            )
        else:
            bounds.append(float(x[-1]))
    return bounds[0], bounds[1]


profiles = {}
for name, g in PREDICTIONS.items():
    profiles[name] = prediction_profile(g, theta_hat, data)
    intervals[name]["profile"] = profile_interval(*profiles[name])
    print(
        f"{name}: {len(profiles[name][0])} points, sides stopped at", profiles[name][1]
    )

# %%
# | label: fig-prediction-profiles
# | fig-cap: "Prediction profiles of the substrate at $t = 10$ in the two new assays, with the 95 % threshold (dashed), the estimate (dotted) and the truth (solid vertical line). Each dot is one refit with a pseudo data point. The low-substrate prediction has a narrow, nearly parabolic profile. The high-substrate profile is strongly asymmetric: it rises steeply above the estimate, where $K_m$ would have to be smaller than the data allow, and stays low far below it, where large $K_m$ make the assay behave almost linearly."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained", sharey=True)
for ax, (name, g) in zip(axs, PREDICTIONS.items(), strict=True):
    profile = profiles[name][0]
    ax.plot(profile.index, profile, ".-", ms=3, color="C0")
    ax.axhline(THRESHOLD, color="0.5", ls="--", lw=1)
    ax.axvline(g(np.exp(theta_hat)), color="k", ls=":", lw=1)
    ax.axvline(g(P_TRUE), color="k", lw=1)
    ax.set(xlabel=r"$y_\star$", title=name, ylim=(0, 6))
axs[0].set_ylabel("increase over minimum")
plt.show()

# %% [markdown]
# The table collects the 95 % intervals of all methods.

# %%
pd.DataFrame(
    {
        (name, method): (
            {"lower": value[0], "upper": value[1]}
            if isinstance(value, tuple)
            else {"lower": value, "upper": value}
        )
        for name, row in intervals.items()
        for method, value in row.items()
    }
).transpose().round(4)

# %% [markdown]
# For the low-substrate assay, all intervals agree to within about ten
# per cent: it changes little along the valley, the
# likelihood is close to Gaussian in the directions that matter, and every
# method is accurate. For the high-substrate assay they disagree. The
# profile reaches far down, because $K_m$ can grow almost without bound
# while the data still fit, and with large $K_m$ the enzyme never
# saturates, so the high concentration is consumed as fast, relative to
# its size, as a low one. The prediction is nevertheless bounded below.
# For $K_m \to \infty$ the rate law becomes linear and $s(t) \to s_0
# e^{-(V_\mathrm{max} / K_m) t}$, with a ratio that the data still fix;
# the profile levels off at this linear limit, about 3, and rises to the
# threshold just below it. A non-identifiable parameter doesn't imply an
# unbounded prediction.
#
# The delta method and the Gaussian samples both rely on the symmetric
# ellipse around $\hat p$, which covers large $K_m$ poorly and puts mass
# on small $K_m$ that the data exclude, so their intervals sit too high.
# The upper end of the delta interval even exceeds $s_0 = 20$, a value
# that no parameter set can produce: substrate is only consumed. The
# posterior follows the likelihood, but above $K_m \approx 25$ its tail is
# set by the prior, which cuts off the lower end of the prediction.
#
# Which interval is right? For confidence intervals the question has a
# precise meaning: a 95 % interval should contain the true value in 95 %
# of repeated experiments. We check this directly, by generating 300 data
# sets from the true parameters and computing the delta-method, Gaussian
# Monte Carlo and profile intervals of the high-substrate prediction for
# each. The posterior interval is a credible interval, which doesn't
# claim this frequentist property and depends on the prior, so we leave it
# out.

# %%
n_rep, truth_high = 300, float(high_assay(P_TRUE))
outcomes = {m: [] for m in ("delta method", "Gaussian MC", "profile")}
for _ in range(n_rep):
    y = substrate(P_TRUE, T) + SIGMA * rng.standard_normal(T.size)
    fit = least_squares(residuals, np.log([0.5, 2.0]), args=(y,), bounds=LOG_BOUNDS)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac)
    draws = gaussian_sample(fit.x, cov, 1000)
    found = {
        "delta method": delta_interval(high_assay, fit.x, cov),
        "Gaussian MC": tuple(np.quantile(high_assay(draws.T), [0.025, 0.975])),
        "profile": profile_interval(
            *prediction_profile(high_assay, fit.x, y, step=0.1)
        ),
    }
    for method, (lower, upper) in found.items():
        outcomes[method].append(
            "too high"
            if lower > truth_high
            else "too low"
            if upper < truth_high
            else "covered"
        )
pd.DataFrame(
    {m: pd.Series(o).value_counts() / n_rep for m, o in outcomes.items()}
).fillna(0).transpose().round(3)

# %% [markdown]
# Only the profile interval keeps its promise, if anything slightly
# conservatively. The linearised intervals miss the truth in 12 to 17 %
# of the experiments instead of 5 %, and always by lying too high: they
# undersample large $K_m$, the direction in which the likelihood valley
# extends. @villaverde2023 found the same
# pattern in a systematic comparison on larger systems biology models:
# intervals from the Fisher information were unreliable, while profile
# likelihoods were reliable but became expensive when many predictions
# were needed.
#
# A prediction profile costs a few dozen fits, the same as a parameter
# profile. Its paths, the parameters $p^\dagger$ along it, show which
# parameter changes move the prediction; here, the lower end of the
# high-substrate interval is reached by $K_m$ and $V_\mathrm{max}$ growing
# together to the edge of the box.
#
# ## Bands over time {#sec-prediction-bands}
#
# A time course is a prediction at every time point. Computing the
# confidence interval at each time separately gives a *pointwise band*:
# at every single time, it contains the true output with 95 %
# probability. It does *not* contain the whole true curve with that
# probability, since the curve can leave the band at some time even if
# it rarely does at any given one. A *simultaneous band* contains the
# whole curve with the stated probability. By the description of the
# interval as the range of the prediction over a likelihood region, a
# simultaneous band follows from the region of the full parameter
# vector, $\mathcal{L}(p) - \mathcal{L}(\hat p) < \tfrac12 \chi^2_{m,
# 0.95}$: if the true parameters are in the region, which happens with
# probability 95 %, the true curve lies between the minimum and maximum
# over the region at every time. This band is conservative, since it
# guards against all functions of the parameters at once.
#
# Computing a pointwise profile at every time multiplies the cost by the
# number of times. Since neighbouring times have similar profiles, the
# bound at one time is a good start for the next; @hass2016 turn this
# into a differential equation for the band's boundary, integrated along
# time, and MxlPy's band method follows the same idea with
# predictor–corrector refits (@sec-pred-mxlpy). @simpson2023 take a
# cheaper route in the opposite direction. Instead of profiling every
# prediction, they profile every parameter (or every pair of
# parameters), predict along these profiles, and take the union of the
# predicted ranges as a *profile-wise* prediction set. It needs no
# refits per prediction, and it approximates the band of the full
# likelihood region from the inside.
#
# For two parameters, the grid of @sec-mc-propagation covers the
# likelihood region as well, and it gives both bands at once:
# thresholding the loss at $\tfrac12 \chi^2_{1, 0.95}$ gives the
# pointwise band, at $\tfrac12 \chi^2_{2, 0.95}$ the simultaneous one. We
# compare them with the profile band from @eq-pseudo-data at ten times
# and with the bands of the other methods.

# %%
T_BAND = np.linspace(2.0, 20.0, 10)
grid_pred = high_assay(grid[..., None], T_BAND)


def grid_band(threshold: float) -> np.ndarray:
    inside = grid_pred[grid_delta < threshold]
    return np.stack([inside.min(axis=0), inside.max(axis=0)])


bands = {
    "profile": np.array(
        [
            profile_interval(
                *prediction_profile(lambda p, t=t: high_assay(p, t), theta_hat, data)
            )
            for t in T_BAND
        ]
    ).T,
    "delta method": np.array(
        [
            delta_interval(lambda p, t=t: high_assay(p, t), theta_hat, cov_hat)
            for t in T_BAND
        ]
    ).T,
    "Gaussian MC": np.quantile(
        high_assay(gaussian_draws.T[..., None], T_BAND), [0.025, 0.975], axis=0
    ),
    "posterior": np.quantile(
        high_assay(posterior_draws.T[..., None], T_BAND), [0.025, 0.975], axis=0
    ),
}
pointwise_grid = grid_band(THRESHOLD)
print(
    "profile band vs pointwise grid band, max difference:",
    np.abs(bands["profile"] - pointwise_grid).max().round(3),
)
simultaneous = grid_band(stats.chi2.ppf(0.95, 2) / 2)

# %%
# | label: fig-prediction-bands
# | fig-cap: "95 % bands of the high-substrate assay. Shaded: the pointwise profile-likelihood band; dashed: the simultaneous band from the joint likelihood region. Lines: the delta method, Gaussian Monte Carlo and the posterior. The dotted line is the truth, and the black line the estimate. The linearised bands are too narrow below the estimate and too wide above it; the posterior band is cut off below by the prior."
fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
ax.fill_between(
    T_BAND, *bands["profile"], color="C0", alpha=0.25, lw=0, label="profile"
)
ax.plot(T_BAND, simultaneous.T, color="C0", ls="--", lw=1)
for color, method in zip(
    ("C1", "C2", "C3"), ("delta method", "Gaussian MC", "posterior"), strict=True
):
    ax.plot(T_BAND, bands[method].T, color=color, lw=1.2, label=[method, None])
ax.plot(t_fine, high_assay(np.exp(theta_hat), t_fine), "k", lw=1)
ax.plot(t_fine, high_assay(P_TRUE, t_fine), "k:", lw=1)
ax.set(xlabel="$t$", ylabel="$s$, assay from $s_0 = 20$", ylim=(0, 21))
ax.legend(frameon=False, fontsize="small", loc="lower left")
plt.show()

# %% [markdown]
# The profile band and the pointwise band from the grid agree, as the
# equivalence above says they must. The simultaneous band is wider at
# the upper end; at the lower end, both reach the linear limit. All bands start narrow, because every parameter set starts at
# $s_0 = 20$, and widen as the uncertainty in the consumption rate
# accumulates. The linearised bands are shifted upwards throughout.
#
# ## New measurements: validation and predictive intervals {#sec-validation}
#
# A confidence interval of the prediction says where the model output
# lies. A new measurement $y_\star$ scatters around it with its own noise
# $\sigma_\star$, and whether a measured value is consistent with the
# calibrated model is a different question. @kreutz2012 answer it with
# the *validation profile*: add the new point to the data and profile its
# value,
#
# $$
# \mathcal{L}_\mathrm{val}(y_\star) = \min_p \left[ \mathcal{L}(p) +
# \frac12 \left( \frac{\hat y_\star(p) - y_\star}{\sigma_\star}
# \right)^{\!2} \right] .
# $$ {#eq-validation-profile}
#
# This is @eq-pseudo-data with $z = y_\star$ and $\sigma_\star$ the
# actual measurement error. A value $y_\star$ is consistent with the model
# at level 95 % if adding it raises the minimal objective by less than
# $\tfrac12 \chi^2_{1, 0.95}$, a likelihood-ratio test of the new data
# point. The consistent values form the *validation interval*. It is wider
# than the prediction's confidence interval and approaches it as
# $\sigma_\star \to 0$; for a linear model, the two are related by adding
# variances, $\operatorname{se}^2 + \sigma_\star^2$. A measured value
# outside the validation interval rejects the model, or the parameter
# region it was calibrated to.
#
# The Bayesian counterpart is the *posterior predictive distribution*,
#
# $$
# \operatorname{pr}(y_\star \mid y) = \int \operatorname{pr}(y_\star
# \mid p) \, \operatorname{pr}(p \mid y) \, \mathrm{d}p ,
# $$ {#eq-posterior-predictive}
#
# sampled by adding a draw of the measurement noise to the prediction of
# each posterior sample. Its quantiles give a prediction interval for the
# new measurement; posterior predictive checks compare such intervals
# with data that were actually measured [@gelman2013].
#
# ## Prediction uncertainty in MxlPy {#sec-pred-mxlpy}
#
# MxlPy offers all routes of this chapter:
#
# | Function | Method | Cost |
# |---|---|---|
# | `identify.prediction_profile` | prediction profile and its interval (@sec-prediction-profile) | a few dozen fits |
# | `identify.prediction_band` | pointwise profile band over time (@sec-prediction-bands) | 2–4 fits per time and side, or one profile per time |
# | `identify.validation_profile` | validation profile and interval of a new data point (@sec-validation) | a few dozen fits |
# | `identify.fisher_information` | $\Sigma$ for the delta method (@sec-delta-method) | one sensitivity evaluation |
# | `fit.mcmc` + `mc.time_course` | posterior samples, propagated (@sec-mc-propagation) | MCMC plus one simulation per sample |
#
# The `identify` functions take the same arguments as the profile
# likelihood of @sec-ident-mxlpy: the model, the data, the fit, the loss
# and its transform and bounds. A `identify.Prediction` names the
# predicted output, its `time` (`None` for the steady state) and,
# optionally, the condition: `y0`, `parameters` or a `protocol` that
# override the fitted model's. We fit the assay with MxlPy, in log
# coordinates and within the same box as above.

# %%
# | warning: false
import contextlib
import io

from mxlpy import Model, fit, fns, identify, mc, plot
from mxlpy.distributions import LogNormal
from mxlpy.integrators import Native
from mxlpy.runners import KineticRunner


def assay() -> Model:
    return (
        Model()
        .add_parameters({"vmax": 1.0, "km": 5.0})
        .add_variables({"s": 0.5})
        .add_reaction(
            "v",
            fns.michaelis_menten_1s,
            args=["s", "vmax", "km"],
            stoichiometry={"s": -1},
        )
    )


data_df = pd.DataFrame({"s": data}, index=T)
nll = fit.GaussianNll(SIGMA)
box = {"vmax": (1e-3, 1e4), "km": (1e-3, 1e4)}
assay_fit = fit.time_course(
    assay(),
    p0={"vmax": 0.5, "km": 2.0},
    data=data_df,
    loss_fn=nll,
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
    bounds=box,
).unwrap_or_err()
print({k: round(float(v), 3) for k, v in assay_fit.best_pars.items()})

# %% [markdown]
# **Prediction profiles.** `identify.prediction_profile` traces
# @eq-prediction-profile with the pseudo data points of @eq-pseudo-data,
# stepping $z$ in both directions in parallel with the adaptive step
# control of the parameter profiles. $\sigma_\star$ is set to half the
# delta-method standard error of the prediction, which only affects how
# the points are spaced. A side stops at the threshold, after `max_steps`
# fits, or when the prediction stops moving because parameters reached
# their bounds; then the most extreme prediction found bounds the
# interval (status `bound`). The result holds the profile (`delta`,
# indexed by the predicted value), the parameters along it
# (`parameters`) and the interval (`ci`).

# %%
# | warning: false
mxlpy_profiles = {}
for name, s0 in [("low, s0 = 0.2", 0.2), ("high, s0 = 20", 20.0)]:
    with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
        mxlpy_profiles[name] = identify.prediction_profile(
            assay(),
            data_df,
            assay_fit,
            prediction=identify.Prediction("s", time=10.0, y0={"s": s0}),
            loss_fn=nll,
            transform="log",
            bounds=box,
        )
pd.DataFrame(
    {
        name: {
            "MxlPy lower": pp.ci[0],
            "MxlPy upper": pp.ci[1],
            "by hand lower": intervals[name]["profile"][0],
            "by hand upper": intervals[name]["profile"][1],
            "status": f"{pp.lower_status} / {pp.upper_status}",
        }
        for name, pp in mxlpy_profiles.items()
    }
).transpose()

# %% [markdown]
# The intervals agree with the hand-built ones. For the high-substrate
# assay, the lower side ends at the box (`bound`): $K_m$ reaches $10^4$
# before the profile crosses the threshold, and the interval's lower end
# is then the most extreme prediction within the box. There the
# prediction is already at the linear limit, so this end and the
# hand-built crossing nearly coincide.
#
# **Bands.** `identify.prediction_band` computes the interval at every
# time in `times`. With `method="pointwise"` it runs a full prediction
# profile per time, in parallel, and keeps them in `profiles`. The default
# `method="integrated"` follows the idea of @hass2016: the refit at the
# bound of one time predicts the bound at the next, and a few corrective
# refits move it onto the threshold, which costs two to four fits per
# time and side instead of a few dozen. Times where the tracking fails
# get a full profile. The prediction is given without a time, here as a
# `Prediction` in the high-substrate condition.

# %%
# | label: fig-mxlpy-band
# | fig-cap: "Pointwise 95 % band of `identify.prediction_band` for the high-substrate assay (shaded) around the estimate, with the hand-built profile band of @fig-prediction-bands (dots)."
# | warning: false
with contextlib.redirect_stderr(io.StringIO()):
    band = identify.prediction_band(
        assay(),
        data_df,
        assay_fit,
        prediction=identify.Prediction("s", y0={"s": 20.0}),
        times=np.linspace(0, 20, 21),
        loss_fn=nll,
        transform="log",
        bounds=box,
        method="pointwise",
    )
fig, ax = plot.prediction_band(band)
ax.plot(T_BAND, bands["profile"].T, "k.", ms=4)
ax.set(xlabel="$t$", ylabel="$s$, assay from $s_0 = 20$")
plt.show()

# %% [markdown]
# **Validation.** `identify.validation_profile` adds the new data point
# with its measurement error `noise` and profiles its value
# (@eq-validation-profile). `validation_ci` gives the values consistent
# with the model, and `is_consistent` performs the likelihood-ratio test
# for a measured value. We suppose the high-substrate assay is measured
# at $t = 10$ with $\sigma_\star = 0.5$.

# %%
# | warning: false
with contextlib.redirect_stderr(io.StringIO()):
    validation = identify.validation_profile(
        assay(),
        data_df,
        assay_fit,
        prediction=identify.Prediction("s", time=10.0, y0={"s": 20.0}),
        noise=0.5,
        loss_fn=nll,
        transform="log",
        bounds=box,
    )
print("confidence interval:", np.round(mxlpy_profiles["high, s0 = 20"].ci, 2))
print("validation interval:", np.round(validation.validation_ci, 2))
print("true value consistent:", validation.is_consistent(truth_high))
print("measured 19 consistent:", validation.is_consistent(19.0))

# %% [markdown]
# The validation interval is the confidence interval widened by the
# measurement error. The true value is consistent with the calibrated
# model, a measurement of 19 is not: no parameter set that fits the
# low-substrate data consumes so little substrate in ten time units.
# Such a measurement would reject the model, or show that $K_m$ is
# smaller than the low-substrate data allow.
#
# **Monte Carlo propagation.** `mc.time_course` simulates the model for
# every row of a `DataFrame` of parameter values (`mc_to_scan`), for
# example draws from `mxlpy.distributions.sample` or the posterior
# samples of `fit.mcmc` (@sec-bayes-mxlpy), in parallel. `y0` sets the
# condition. The result is indexed by sample and time, and quantiles over
# the samples give the band. `mc.steady_state`, `mc.protocol_time_course`
# and the MCA functions of the `mc` module propagate samples the same way
# to steady states, protocols and response coefficients. We sample the
# posterior with the priors of @sec-mc-propagation and propagate every
# fourth draw.

# %%
# | warning: false
posterior = fit.mcmc(
    assay(),
    data_df,
    prior={"vmax": LogNormal(mean=0, sigma=2), "km": LogNormal(mean=0, sigma=2)},
    noise=SIGMA,
    n_samples=2000,
    n_chains=4,
    runner=KineticRunner(integrator=Native),
    seed=0,
).unwrap_or_err()
print("R-hat:", posterior.r_hat().round(3).to_dict())
print("ESS:", posterior.ess().round(0).to_dict())

with contextlib.redirect_stderr(io.StringIO()):
    ensemble = mc.time_course(
        assay(),
        time_points=T_BAND,
        mc_to_scan=posterior.samples().iloc[::8].reset_index(drop=True),
        y0={"s": 20.0},
    )
mc_band = (
    ensemble.variables["s"].groupby(level="time").quantile([0.025, 0.975]).unstack()
).loc[T_BAND]
mc_band.assign(
    **{
        "by hand: 0.025": bands["posterior"][0],
        "by hand: 0.975": bands["posterior"][1],
    }
).round(2)

# %% [markdown]
# The upper ends agree with the grid posterior. The lower ends of MxlPy's
# band lie up to 10 % higher: with about 300 effective samples, the 2.5 %
# quantile rests on a handful of draws, and adaptive Metropolis chains
# visit the long, thin tail of $K_m$ too rarely, as discussed in
# @sec-mc-propagation. Longer chains (`n_samples`) reduce the
# discrepancy; checking that quantiles of interest are stable is part of
# the convergence checks of @sec-mcmc-diagnostics. Adding a draw of the measurement noise to each
# simulated value turns it into the posterior predictive interval of
# @eq-posterior-predictive.
#
# **Delta method.** `identify.fisher_information` returns $\Sigma$ as
# `covariance`, in natural or (with `transform="log"`) log10 units. With
# the gradient of the prediction from the forward sensitivities of
# @sec-forward, @eq-delta-method is one matrix product. MxlPy uses this
# linearised standard deviation internally to scale the steps of the
# prediction profiles.
#
# **Profile-wise prediction sets.** The current development version of
# MxlPy adds `identify.profile_wise_prediction`, the profile-wise
# prediction sets of @simpson2023 (@sec-prediction-bands): it profiles
# every pair of fitted parameters jointly with `identify.profile_likelihood_2d`,
# predicts the targets at the points of each pair's confidence set, and
# returns the union of the ranges as a band. It will be available in a
# release after 0.77, the version this book is built with.
#
# ## Summary
#
# - A prediction is a function $\hat y_\star(p)$ of the parameters. Its
#   uncertainty can be small when the parameters are poorly determined,
#   if it depends only on stiff combinations, and large when they are
#   well determined, far outside the measured conditions.
# - The delta method, $\nabla \hat y_\star^\top \Sigma \nabla \hat
#   y_\star$, costs one sensitivity evaluation. It linearises both the
#   prediction and the parameter uncertainty, and it fails, often on one
#   side, when the likelihood is far from Gaussian.
# - Monte Carlo propagation evaluates the model exactly but is only as
#   good as its samples: a Gaussian approximation inherits the errors of
#   the Fisher information, posterior samples are correct but depend on
#   the prior in unconstrained directions. Tails of 95 % intervals need
#   thousands of samples.
# - The prediction profile likelihood is the range of the prediction over
#   the likelihood region with one degree of freedom. Pseudo data points
#   trace it with ordinary refits. It keeps its coverage for
#   non-identifiable models, at the cost of a few dozen fits per
#   prediction.
# - Pointwise bands contain the true output at each time; simultaneous
#   bands contain the whole curve and follow from the region with $m$
#   degrees of freedom. Integration-based bands and profile-wise
#   prediction sets reduce the cost of bands.
# - A new measurement is compared with the validation interval, which
#   includes its noise; the Bayesian counterpart is the posterior
#   predictive distribution.
# - In MxlPy, `identify.prediction_profile`, `identify.prediction_band`
#   and `identify.validation_profile` compute likelihood-based intervals,
#   bands and validation tests for any output in any condition, and
#   `mc.time_course` propagates samples, for example from `fit.mcmc`.
#
# **In the MxlPy documentation:** *Prediction uncertainty* (prediction
# profiles, bands, validation profiles, two-dimensional profiles) and
# *Monte Carlo* (propagating parameter samples through time courses,
# steady states and MCA).
