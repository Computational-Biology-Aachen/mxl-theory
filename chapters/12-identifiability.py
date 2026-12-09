# %% [markdown]
# # Identifiability {#sec-identifiability}
#
# A fit always returns numbers. Whether those numbers mean anything is a
# separate question: if other parameter values reproduce the data equally
# well, the estimate $\hat p$ is one arbitrary point among many, and its
# value says more about the start point and the optimiser than about the
# biology. *Identifiability* asks which parameters, or which combinations
# of them, the data can determine.
#
# The question comes in two forms. *Structural* identifiability is a
# property of the model and of what is measured: even with perfect,
# noise-free and continuous data, some parameters may only enter the
# observables through a combination, and then no experiment of that kind
# can separate them. *Practical* identifiability is a property of the
# actual data: a structurally identifiable parameter can still be so
# poorly constrained by a finite set of noisy measurements that its
# confidence interval is unbounded. Structural non-identifiability implies
# practical non-identifiability; the converse does not hold.
#
# This chapter treats both. Structural identifiability is decided
# symbolically, from the model equations alone, by expanding the output in
# time derivatives. Practical identifiability is assessed numerically
# around a fit: cheaply but approximately through the Fisher information,
# reliably but at the cost of many fits through the profile likelihood.
# Between the two lies *sloppiness*, the observation that the Fisher
# information of many biological models has eigenvalues spread over many
# orders of magnitude. The chapter closes with what to do about
# non-identifiable parameters and with MxlPy's `symbolic` and `identify`
# modules.
#
# ## Two questions {#sec-ident-definitions}
#
# The observables are functions of the state and the parameters, $\hat
# y(t; p) = o(x(t; p), p)$, with an *observation function* $o$. In most of
# this book $o$ simply picks some species; scale factors, sums of species
# or fluxes are other common cases. The data of @sec-likelihoods are noisy
# samples $y_i$ of $\hat y$ at times $t_i$.
#
# A parameter $p_j$ is *globally structurally identifiable* if
#
# $$
# \hat y(t; p) = \hat y(t; p') \text{ for all } t
# \quad \Longrightarrow \quad p_j = p'_j
# $$ {#eq-structural-ident}
#
# for almost all $p$, and *locally* structurally identifiable if this
# holds for all $p'$ in a neighbourhood of $p$
# [@bellman1970; @villaverde2016]. A locally but not globally identifiable
# parameter has finitely many values that produce the same output; a
# parameter that is not even locally identifiable has a continuum of them.
# Unknown initial values are treated the same way; for states the
# property is called *observability*. "Almost all" excludes special
# parameter values, such as $k_1 = k_2$ for the chain below, where the
# output may lose information that it carries everywhere else.
#
# *Practical identifiability* replaces "for all $t$" by the actual
# measurement times and "equal" by "equal within the noise". A parameter
# is practically identifiable if its likelihood-based confidence interval
# (@sec-posterior-profile) is finite on both sides [@raue2009;
# @wieland2021].
#
# The running example is again the chain $x \to y \to \varnothing$ of
# @eq-chain-solution, but now only the intermediate $y$ is measured, and the
# initial amount $x_0$ of the precursor is unknown and has to be estimated
# along with $k_1$ and $k_2$:
#
# $$
# \hat y(t) = \frac{x_0 k_1}{k_2 - k_1}
# \left( e^{-k_1 t} - e^{-k_2 t} \right) .
# $$ {#eq-chain-y}
#
# Three numbers are to be determined from a curve that has, essentially,
# three features: a rise, a fall and a height.
#
# ## Structural identifiability {#sec-structural-ident}
#
# ### Taylor series: local and global {#sec-taylor}
#
# The oldest approach expands the output in a Taylor series around $t = 0$
# [@pohjanpalo1978]. A smooth output is determined by its derivatives
# $\hat y^{(k)}(0)$, so the parameters are identifiable exactly when the
# map from $p$ to these coefficients can be inverted. With $y(0) = 0$, the
# first three derivatives of @eq-chain-y are
#
# $$
# \hat y'(0) = k_1 x_0, \qquad
# \hat y''(0) = -k_1 x_0 (k_1 + k_2), \qquad
# \hat y'''(0) = k_1 x_0 (k_1^2 + k_1 k_2 + k_2^2) .
# $$
#
# Three equations for three unknowns. Solving them symbolically for the
# values the true parameters produce shows how many parameter sets fit:

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from scipy import stats
from scipy.optimize import least_squares

k1, k2, x0 = sp.symbols("k1 k2 x0", positive=True)
taylor = [k1 * x0, -k1 * x0 * (k1 + k2), k1 * x0 * (k1**2 + k1 * k2 + k2**2)]
truth = {k1: sp.Rational(1, 2), k2: 2, x0: 2}
solutions = sp.solve([c - c.subs(truth) for c in taylor], [k1, k2, x0], dict=True)
print(solutions)

# %% [markdown]
# There are two. Next to the true values, $k_1 = 2$, $k_2 = 1/2$ and $x_0
# = 1/2$ produce the same three coefficients, and in fact the same curve:
# swapping $k_1$ and $k_2$ in @eq-chain-y and replacing $x_0$ by $x_0 k_1
# / k_2$ leaves $\hat y$ unchanged. Either the first step is slow and the
# second fast, or the other way round, and a measurement of $y$ alone
# can't tell which. All three parameters are *locally* identifiable,
# since the two solutions are isolated points, but none is *globally*
# identifiable. This is the mirror symmetry that gave the posterior of
# @sec-smc its two modes; there the unknown scale factor $s_y$ played the
# role of the unknown $x_0$, which enters @eq-chain-y in the same way.
#
# For nonlinear models, the Taylor coefficients are polynomials of growing
# degree, and it is not known in advance how many are needed. Methods
# based on *differential algebra* eliminate the unobserved states from the
# model equations to obtain input–output relations whose coefficients play
# the role of the Taylor coefficients, and decide global identifiability
# with computer algebra [@ljung1994; @hong2019]. They are exact, but their
# cost grows quickly with model size; @chis2011 compare the approaches on
# biological models.
#
# ### Lie derivatives and the rank condition {#sec-lie-derivatives}
#
# Local identifiability has a simpler and much cheaper test. Treat the
# parameters as additional states that don't change, $\dot p = 0$. Along a
# trajectory, the time derivatives of the output are again functions of
# state and parameters, the *Lie derivatives* of $o$ along $f$:
#
# $$
# \hat y^{(k)}(t) = o_k\bigl(x(t), p\bigr), \qquad
# o_0 = o, \qquad
# o_{k+1} = \frac{\partial o_k}{\partial x} \, f(x, p) .
# $$ {#eq-lie-derivatives}
#
# If the map from $(x, p)$ to $(o_0, o_1, \dots, o_K)$ is locally
# injective, then a short piece of output trajectory determines state and
# parameters locally; by the inverse function theorem this is the case
# when its Jacobian, the *observability–identifiability matrix*
#
# $$
# \mathcal{O} = \frac{\partial (o_0, o_1, \dots, o_K)}{\partial (x, p)}
# \in \mathbb{R}^{n_o (K + 1) \times (n + m)},
# $$ {#eq-observability-matrix}
#
# with $n_o$ the number of observables, has full column rank $n + m$. This
# is the *observability rank condition* of nonlinear control theory
# [@hermann1977], applied to the system augmented by the parameters
# [@villaverde2016]. If the rank is lower, a parameter is locally
# non-identifiable when removing its column leaves the rank unchanged:
# its effect on the output can be produced by the others. The null space
# of $\mathcal{O}$ gives the directions in which state and parameters can
# change together without changing any output derivative. Lie
# derivatives are added until the rank stops growing; once one more
# derivative adds nothing, no later one will.
#
# The rank is generic: it is the rank for almost all $(x, p)$. Computing
# it symbolically is expensive, but evaluating $\mathcal{O}$ at a random
# rational point and computing the exact rank there gives the generic
# rank with probability one. We build $\mathcal{O}$ for the chain twice:
# observing $y$ with unknown initial state, and observing $s_y \, y$
# with an additional unknown scale $s_y$.


# %%
def lie_derivatives(o: sp.Expr, states: list, rhs: sp.Matrix, n: int) -> list:
    """o and its first n - 1 Lie derivatives along rhs (@eq-lie-derivatives)."""
    out = [o]
    for _ in range(n - 1):
        out.append(sp.expand((sp.Matrix([out[-1]]).jacobian(states) @ rhs)[0]))
    return out


x, y, s_y = sp.symbols("x y s_y", positive=True)
rhs = sp.Matrix([-k1 * x, k1 * x - k2 * y])
point = {
    x: sp.Rational(3, 2),
    y: sp.Rational(1, 3),
    k1: sp.Rational(1, 2),
    k2: sp.Rational(7, 3),
    s_y: sp.Rational(5, 4),
}
cases = {"y": (y, [x, y, k1, k2]), "s_y y": (s_y * y, [x, y, k1, k2, s_y])}
for name, (output, unknowns) in cases.items():
    lie = lie_derivatives(output, [x, y], rhs, len(unknowns))
    obs = sp.Matrix(lie).jacobian(unknowns).subs(point)
    print(f"output {name}: rank {obs.rank()} of {len(unknowns)}")
    for v in obs.nullspace():
        print("  null space:", dict(zip(unknowns, list(v), strict=True)))

# %% [markdown]
# With $y$ observed, $\mathcal{O}$ has full rank: $k_1$, $k_2$ and the
# whole initial state are locally identifiable, as the Taylor series
# showed. With the scale factor, the rank stays at four of five. The null
# vector at the chosen point is proportional to $(x, y, 0, 0, -s_y)$:
# scaling both concentrations up by some factor and $s_y$ down by the
# same factor leaves every output derivative unchanged. Only the products
# $s_y x$ and $s_y y$ are determined, while the rate constants remain
# identifiable.
#
# Two caveats come with this test. First, it treats every initial value
# as unknown. Known initial values add information: with $x_0$ known,
# $s_y$ becomes identifiable from the scaled output. The test is
# therefore conservative in that direction. In the other direction,
# special initial values can destroy identifiability that holds
# generically; starting the chain at $x_0 = 0$, nothing ever happens. The
# second caveat is cost. Each Lie derivative differentiates the previous
# one, so the expressions grow quickly with the number of derivatives,
# and the rank of large symbolic matrices is expensive. STRIKE-GOLDD
# [@villaverde2016], whose algorithm MxlPy reimplements
# (@sec-ident-mxlpy), therefore stops as early as possible and can split
# large models.
#
# Structural analysis answers a yes-or-no question for idealised data. It
# doesn't say how *well* a parameter is determined by the data one
# actually has, and the remaining sections turn to that.
#
# ## Fisher information {#sec-fim}
#
# Near the optimum, @eq-ls-derivatives approximates the Hessian of the
# negative log-likelihood by $S_\chi^\top S_\chi$. For Gaussian noise of
# known size this matrix is the *Fisher information*,
#
# $$
# \mathcal{I}(p) = S_\chi^\top S_\chi
# = \sum_{i=1}^{n_y} \frac{1}{\sigma_i^2}
# \frac{\partial \hat y_i}{\partial p}^{\!\top}
# \frac{\partial \hat y_i}{\partial p} ,
# $$ {#eq-fisher}
#
# the expected curvature of $\mathcal{L}$, which for the Gaussian model
# depends on the sensitivities alone [@pawitan2001]. It measures how much
# information the data carry about the parameters. Its inverse bounds the
# covariance of every unbiased estimator (the Cramér–Rao bound of
# @sec-weighting), and the maximum-likelihood estimate attains the bound
# for large data sets:
#
# $$
# \operatorname{Cov}(\hat p) \approx \Sigma = \mathcal{I}(\hat p)^{-1} .
# $$ {#eq-asymptotic-covariance}
#
# The standard errors $\sqrt{\Sigma_{jj}}$ give *Wald intervals*, $\hat
# p_j \pm 1.96 \sqrt{\Sigma_{jj}}$ at $95\,\%$, and $\Sigma$ normalised by
# the standard errors gives the correlations between the estimates. In
# log coordinates $\theta = \log p$, @eq-log-jacobian turns the
# information into $\operatorname{diag}(p) \, \mathcal{I} \,
# \operatorname{diag}(p)$, and the Wald intervals become intervals for
# $\log p$, that is, relative errors.
#
# The eigendecomposition of $\mathcal{I}$ is what makes it a tool for
# identifiability. Write the singular values of $S_\chi$ as $\varsigma_1
# \ge \dots \ge \varsigma_m$ and its right singular vectors as $\psi_k$;
# then
#
# $$
# \mathcal{I} = \sum_{k=1}^{m} \varsigma_k^2 \, \psi_k \psi_k^\top .
# $$ {#eq-fim-eigen}
#
# The confidence region of the linearised problem is an ellipsoid with
# axes along the $\psi_k$ and half-lengths proportional to $1 /
# \varsigma_k$. A large eigenvalue $\varsigma_k^2$ belongs to a *stiff*
# parameter combination, tightly determined by the data; a small one to a
# *sloppy* combination, along which the parameters can move far before
# the fit gets noticeably worse. An eigenvalue of zero means that
# $S_\chi$ is rank deficient: a combination of parameter changes leaves
# every prediction unchanged to first order. That is the local, numerical
# counterpart of the rank test of @sec-lie-derivatives [@rothenberg1971],
# with two differences: it is evaluated at one parameter point rather
# than generically, and for the actual measurement times rather than a
# continuous output. A badly placed set of time points can make a
# structurally identifiable model rank deficient.
#
# We simulate two data sets of $y$ alone, 24 points between $t = 0.25$
# and 6 with $\sigma = 0.01$, from $k_1 = 0.5$ and $x_0 = 2$. In the
# first, the two steps have comparable rates, $k_2 = 2$. In the second,
# the second step is fast, $k_2 = 20$. We fit $(k_1, k_2, x_0)$ in log
# coordinates and compute $\mathcal{I}$ at the optimum from the exact
# sensitivities of @eq-chain-y.

# %%
T = np.linspace(0.25, 6.0, 24)
SIGMA = 0.01
P_TRUE = {"comparable, k2 = 2": (0.5, 2.0, 2.0), "fast, k2 = 20": (0.5, 20.0, 2.0)}


def chain_y(p: np.ndarray, t: np.ndarray = T) -> np.ndarray:
    """y(t) of @eq-chain-y for p = (k1, k2, x0)."""
    k1, k2, x0 = p
    return x0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))


def chain_y_sens(p: np.ndarray, t: np.ndarray = T) -> np.ndarray:
    """Exact sensitivities d y / d log(k1, k2, x0), shape (len(t), 3)."""
    k1, k2, x0 = p
    e1, e2, d = np.exp(-k1 * t), np.exp(-k2 * t), k2 - k1
    dk1 = x0 * (k2 / d**2 * (e1 - e2) - k1 / d * t * e1)
    dk2 = x0 * (-k1 / d**2 * (e1 - e2) + k1 / d * t * e2)
    return np.column_stack([dk1 * k1, dk2 * k2, chain_y(p, t)])


def fit_chain(data: np.ndarray, theta0: np.ndarray) -> np.ndarray:
    """Least-squares fit of log(k1, k2, x0) to measurements of y."""

    def residuals(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return (chain_y(np.exp(theta)) - data) / SIGMA

    return least_squares(residuals, theta0).x


datasets, fits, fims = {}, {}, {}
for seed, (name, p) in enumerate(P_TRUE.items()):
    rng = np.random.default_rng(seed)
    datasets[name] = chain_y(np.array(p)) + SIGMA * rng.standard_normal(T.size)
    fits[name] = fit_chain(datasets[name], np.log(p))
    s_chi = chain_y_sens(np.exp(fits[name])) / SIGMA
    fims[name] = s_chi.T @ s_chi

rows = {}
for name, fim in fims.items():
    eigenvalues, eigenvectors = np.linalg.eigh(fim)
    se = np.sqrt(np.diag(np.linalg.inv(fim)))
    rows[name] = {
        **{
            f"{k}: estimate [Wald 95 % CI]": (
                f"{np.exp(t):.3g} [{np.exp(t - 1.96 * s):.3g}, {np.exp(t + 1.96 * s):.3g}]"
            )
            for k, t, s in zip(("k1", "k2", "x0"), fits[name], se, strict=True)
        },
        "eigenvalues": np.array2string(eigenvalues[::-1], precision=3),
        "smallest eigenvector": np.array2string(eigenvectors[:, 0], precision=2),
    }
pd.DataFrame(rows)

# %% [markdown]
# With comparable rates, all three parameters are determined to within a
# few per cent, and the eigenvalues span little more than two orders of
# magnitude. With a fast second step, $k_1$ is still well determined, but
# the smallest eigenvalue drops by more than three orders of magnitude,
# and its
# eigenvector moves $\log k_2$ and $\log x_0$ together in equal parts. The
# reason is the timescale separation of @sec-singular-perturbation: after
# an initial layer of duration $1 / k_2 = 0.05$, over before the first
# measurement, $y$ is in quasi-steady state, $\hat y \approx k_1 x /
# k_2$, and the data only fix the amplitude $x_0 k_1 / (k_2 - k_1)
# \approx x_0 k_1 / k_2$, that is, the ratio $x_0 / k_2$. The Wald
# intervals of $k_2$ and $x_0$ span several orders of magnitude.
#
# @eq-asymptotic-covariance is an asymptotic statement, and whether it
# describes a given data set is easy to check by simulation. We refit 300
# synthetic data sets of each scenario, generated from the fitted
# parameters, and compare the scatter of the estimates with the
# ellipse of the Fisher information.

# %%
n_rep = 300
replicates = {}
for name, theta_hat in fits.items():
    rng = np.random.default_rng(10)
    y_hat = chain_y(np.exp(theta_hat))
    replicates[name] = np.array(
        [
            fit_chain(y_hat + SIGMA * rng.standard_normal(T.size), theta_hat)
            for _ in range(n_rep)
        ]
    )

# %%
# | label: fig-fim-ellipse
# | fig-cap: "Estimates from 300 synthetic data sets (dots) and the 95 % confidence ellipse of the Fisher information (line), for comparable rates (left) and a fast second step (right), in the coordinates $\\log_{10} k_2$ and $\\log_{10} (x_0 / k_2)$. Note the different axis ranges. With comparable rates the ellipse describes the scatter well. With a fast second step the ratio $x_0 / k_2$ is well determined, but $k_2$ is only bounded from below. Above that bound the objective is so flat that each fit stops wherever its convergence tolerance is met, which spreads the estimates far to the right, beyond the edge of the plot for some data sets. The ellipse, symmetric around the optimum, describes neither side."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained")
angles = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(angles), np.sin(angles)])
radius = np.sqrt(stats.chi2.ppf(0.95, 2))
to_plot = np.array([[1.0, 0.0], [-1.0, 1.0]]) / np.log(10)  # (log k2, log x0) -> plot
for ax, (name, theta_hat) in zip(axs, fits.items(), strict=True):
    cov = to_plot @ np.linalg.inv(fims[name])[1:, 1:] @ to_plot.T
    centre = to_plot @ theta_hat[1:]
    ellipse = centre[:, None] + radius * np.linalg.cholesky(cov) @ circle
    rep = replicates[name][:, 1:] @ to_plot.T
    ax.plot(rep[:, 0], rep[:, 1], ".", ms=2, alpha=0.5, color="C0")
    ax.plot(*ellipse, color="k", lw=1)
    ax.set(xlabel=r"$\log_{10} k_2$", ylabel=r"$\log_{10} (x_0 / k_2)$", title=name)
axs[1].set_xlim(-5, 12)
plt.show()
print(
    "fast step: estimates with k2 > 1e12:",
    int(np.sum(replicates["fast, k2 = 20"][:, 1] > 12 * np.log(10))),
)

# %% [markdown]
# For comparable rates the linearisation works: the estimates scatter
# inside the ellipse as predicted. For the fast step it doesn't. The
# estimates of $k_2$ and $x_0$ are bounded from below, because the rise
# of $y$ must have been over before the first measurement, but not from
# above. There the objective is so flat that each fit stops wherever the
# optimiser's tolerance is met, and some put $k_2$ at absurdly large
# values; the scatter on that side reflects the optimiser more than the
# data. The Fisher information sees only the local curvature and reports
# a symmetric interval in a situation that is anything but symmetric. It
# is a cheap first look, one sensitivity evaluation, and reliable when the parameters are well
# determined; when it reports large uncertainties, the region they
# describe has to be explored with a method that doesn't linearise.
#
# ## Profile likelihood {#sec-profile-ident}
#
# The profile likelihood of @eq-profile-likelihood is that method. It
# fixes one parameter at a sequence of values and refits all others at
# each, so it follows the valley of $\mathcal{L}$ wherever it goes, with
# no assumption about its shape. Its likelihood-ratio interval, all values
# with $\mathcal{L}_\mathrm{prof}(p_j) - \mathcal{L}(\hat p) < \tfrac12
# \chi^2_{1, 0.95} \approx 1.92$, keeps its coverage in nonlinear models
# where Wald intervals fail, and it is invariant to reparametrisation: the
# interval of $\log p_j$ is the logarithm of the interval of $p_j$
# [@pawitan2001; @raue2009].
#
# The shape of the profile classifies the parameter [@raue2009]:
#
# - **Identifiable:** the profile crosses the threshold on both sides of
#   the optimum, and the confidence interval is finite.
# - **Practically non-identifiable:** the profile stays below the threshold
#   on at least one side, but it isn't flat. The data bound the parameter
#   on one side at most; more or better data might bound it.
# - **Structurally non-identifiable:** the profile is flat. Other
#   parameters compensate for every change exactly, and no data of the same
#   kind can help.
#
# Numerically, "flat" and "almost flat" can't be told apart, so a flat
# profile is a strong hint, which a structural analysis confirms. We
# profile $k_2$ for both data sets, on a grid from $0.05$ to $500$. A
# profile is only as good as its refits, so each point is refitted from
# three starts: the previous point's optimum, and both branches of the
# mirror symmetry.

# %%
K2_GRID = np.geomspace(0.05, 500, 141)


def profile_k2(data: np.ndarray, theta_hat: np.ndarray) -> np.ndarray:
    """Profile of k2: minimal loss over (log k1, log x0) at each k2 on the grid."""

    def loss_at(log_k2: float, start: np.ndarray) -> tuple[float, np.ndarray]:
        def residuals(u: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                theta = np.array([u[0], log_k2, u[1]])
                return (chain_y(np.exp(theta)) - data) / SIGMA

        res = least_squares(residuals, start)
        return res.cost, res.x

    values, previous = [], theta_hat[[0, 2]]
    for log_k2 in np.log(K2_GRID):
        starts = [previous, np.log([0.5, 2.0]), np.log([2.0, 0.5])]
        cost, previous = min((loss_at(log_k2, s) for s in starts), key=lambda r: r[0])
        values.append(cost)
    return np.array(values)


profiles_k2 = {}
for name, data in datasets.items():
    optimum = 0.5 * np.sum(((chain_y(np.exp(fits[name])) - data) / SIGMA) ** 2)
    profiles_k2[name] = profile_k2(data, fits[name]) - optimum

# %%
# | label: fig-profiles-k2
# | fig-cap: "Profile likelihood of $k_2$ from measurements of $y$ alone, with the 95 % threshold (dashed) and the true value (dotted). Left, comparable rates: the profile has two minima of equal depth, at the true $k_2 = 2$ and at the mirror solution $k_2 = 0.5$ with $k_1$ and $k_2$ swapped. Each is a finite interval: $k_2$ is locally, but not globally, identifiable. Right, fast second step: besides the mirror minimum, the profile falls below the threshold at $k_2 \\approx 4$ and stays flat for all larger values. $k_2$ is bounded from below but not from above, which makes it practically non-identifiable."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained", sharey=True)
for ax, (name, profile) in zip(axs, profiles_k2.items(), strict=True):
    ax.plot(K2_GRID, profile, color="C0")
    ax.axhline(stats.chi2.ppf(0.95, 1) / 2, color="0.5", ls="--", lw=1)
    ax.axvline(P_TRUE[name][1], color="k", ls=":", lw=1)
    ax.set(xscale="log", ylim=(0, 25), xlabel="$k_2$", title=name)
axs[0].set_ylabel("increase over minimum")
plt.show()

# %% [markdown]
# The profiles show what the Fisher information missed. With comparable
# rates, the mirror solution appears as a second minimum of exactly the
# same depth; the Fisher information, computed at one optimum, cannot
# know about the other. A profile computed with a local method from one
# optimum, stopping at the threshold, would not find it either: the two
# intervals are separated by a barrier. With a fast second step, the
# profile shows the one-sided bound that the replicate fits suggested,
# and a Wald interval cannot. Here, the interval would even be open to
# the right for noise-free data: for $k_2 \to \infty$, @eq-chain-y
# approaches $x_0 k_1 / k_2 \, e^{-k_1 t}$ with the fixed ratio $x_0 / k_2$
# at all measured times, so the loss approaches a limit that lies within
# the noise.
#
# Profiles cost one optimisation per point, and a few dozen points per
# side and parameter, which is a lot for large models. In exchange they
# are reliable where it matters, and the paths of the other parameters
# along a profile show which ones compensate for the profiled one. Along
# the right-hand profile above, $x_0$ grows in proportion to $k_2$;
# regressing such paths on each other recovers the identifiable
# combination [@hengl2007].
#
# ## Sloppiness {#sec-sloppiness}
#
# The fast chain had one small eigenvalue for one obvious reason. Larger
# models tend to have many small eigenvalues, for no single reason.
# @brown2003 and @gutenkunst2007 computed the eigenvalues of the Fisher
# information, in log parameters, for many published systems-biology
# models, and found the same picture in all of them: eigenvalues spread
# roughly evenly over many orders of magnitude, often ten or more, with
# eigenvectors that mix many parameters. They called such models
# *sloppy*.
#
# A linear pathway $x_1 \to x_2 \to \dots \to x_6 \to \varnothing$ with
# rate constants between $0.4$ and $2$ shows the effect of what is
# measured. We compare the spectrum when all six species are measured,
# when two are ($x_3$ and $x_6$), and when only the end product $x_6$ is,
# each at 48 times up to $t = 12$ with $\sigma = 0.01$.

# %%
from scipy.linalg import expm

T_PATH = np.linspace(0.25, 12.0, 48)
K_PATH = np.array([1.0, 0.7, 2.0, 0.4, 1.5, 0.9])


def pathway(k: np.ndarray) -> np.ndarray:
    """All species of the linear pathway at T_PATH, shape (len(T_PATH), 6)."""
    a = np.diag(-k) + np.diag(k[:-1], -1)
    x_start = np.zeros(k.size)
    x_start[0] = 2.0
    return np.array([expm(a * t) @ x_start for t in T_PATH])


def pathway_fim(observed: list[int], h: float = 1e-6) -> np.ndarray:
    """Fisher information in log k from central differences."""
    columns = [
        (pathway(K_PATH * np.exp(h * e)) - pathway(K_PATH * np.exp(-h * e)))[
            :, observed
        ].ravel()
        / (2 * h)
        for e in np.eye(K_PATH.size)
    ]
    s_chi = np.column_stack(columns) / SIGMA
    return s_chi.T @ s_chi


# the chain with both species measured and x0 known, parameters log(k1, k2)
p_chain = np.array([0.5, 2.0, 2.0])
s_x = np.column_stack([-T * p_chain[0] * p_chain[2] * np.exp(-p_chain[0] * T), 0 * T])
s_both = np.vstack([s_x, chain_y_sens(p_chain)[:, :2]]) / SIGMA
spectra = {
    "chain, x and y": np.linalg.eigvalsh(s_both.T @ s_both),
    "chain, y, k2 = 2": np.linalg.eigvalsh(fims["comparable, k2 = 2"]),
    "chain, y, k2 = 20": np.linalg.eigvalsh(fims["fast, k2 = 20"]),
    "pathway, all": np.linalg.eigvalsh(pathway_fim(list(range(6)))),
    "pathway, x3 and x6": np.linalg.eigvalsh(pathway_fim([2, 5])),
    "pathway, x6": np.linalg.eigvalsh(pathway_fim([5])),
}

# %%
# | label: fig-sloppy-spectra
# | fig-cap: "Eigenvalues of the Fisher information in log parameters, relative to the largest, for the chain and the six-step pathway with different observables. Each tick is one eigenvalue. Measuring every species gives a compact spectrum. Measuring only the end of the pathway spreads it over about eight orders of magnitude, roughly evenly: the signature of a sloppy model."
fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
for i, ev in enumerate(spectra.values()):
    ev = np.clip(ev / ev.max(), 1e-12, None)
    ax.hlines(ev, i - 0.3, i + 0.3, color="C0", lw=1.5)
ax.set(yscale="log", ylabel="eigenvalue / largest", ylim=(1e-10, 3))
ax.set_xticks(range(len(spectra)), list(spectra), rotation=30, ha="right")
plt.show()

# %% [markdown]
# Measuring every species of the pathway determines all six rate
# constants: the spectrum spans about one decade. Measuring only $x_6$
# spreads it over eight. Part of this is structural. The transfer
# function from $x_1$ to $x_6$ is $x_0 \, k_1 \cdots k_5 / \prod_{i=1}^{6}
# (s + k_i)$ in the Laplace variable $s$, which is symmetric in $k_1,
# \dots, k_5$: any permutation of the first five rate constants gives the
# same output, so they are locally, but not globally, identifiable, like
# $k_1$ and $k_2$ of the chain. The rest is practical: the output is a
# sum of six exponentials, and decaying exponentials with similar rates
# are notoriously hard to separate.
#
# Sloppiness is not the same as non-identifiability. All eigenvalues of
# the last spectrum are positive, so every parameter is locally
# identifiable in principle; in practice, the sloppy combinations need
# data far more precise than is realistic. Three consequences matter for
# modelling.
#
# - **Individual parameters are poorly determined, predictions often
#   aren't.** A prediction that depends mostly on stiff combinations is
#   precise even if every single parameter has a wide interval
#   [@gutenkunst2007]. Uncertainty should therefore be propagated to the
#   predictions of interest, the subject of @sec-prediction-uncertainty, rather than
#   judged from parameter intervals alone.
# - **Measuring parameters one at a time is hard.** If the parameters are
#   measured separately, small errors in each push the model along stiff
#   directions, which then changes its behaviour; a collective fit avoids
#   this [@gutenkunst2007].
# - **Sloppiness depends on the experiment.** The spectrum belongs to a
#   model *and* a data set. Well-chosen complementary experiments can
#   constrain all parameters of a sloppy model [@apgar2010]; what one
#   chooses to measure is a design question.
#
# @transtrum2015 relate sloppiness to the way physics describes systems by
# a few effective parameters: the stiff combinations are the ones that
# matter at the scale of observation.
#
# ## What to do about non-identifiable parameters {#sec-ident-remedies}
#
# A non-identifiable parameter is a finding, not an error. What follows
# depends on the cause and on what the model is for.
#
# - **Measure something else.** Another observable, earlier time points,
#   a perturbation that excites the sloppy direction: in the chain, a
#   measurement of $x$ fixes $k_1$ and $x_0$ at once, and one early time
#   point inside the initial layer bounds $k_2$. Choosing such experiments
#   systematically is optimal experimental design
#   (@sec-experimental-design).
# - **Use prior knowledge.** A literature value for one parameter of a
#   non-identifiable combination fixes the others. Fixing it is the
#   blunt version; a prior (@sec-priors) is the honest one, which keeps
#   its uncertainty. Either way the result depends on that information,
#   and should be reported with it.
# - **Reparametrise.** If the data determine only $x_0 / k_2$, then fit
#   $x_0 / k_2$. Identifiable combinations from structural analysis or
#   from profile paths often have a meaning of their own, such as
#   $V_\mathrm{max} = k_\mathrm{cat} e_0$.
# - **Reduce the model.** Flat directions that come from timescale
#   separation disappear with the reduction of @sec-singular-perturbation:
#   in the quasi-steady-state model of the fast chain, $k_2$ and $x_0$ never
#   appear separately.
# - **Live with it.** If the purpose of the model is prediction, a
#   non-identifiable parameter does no harm as long as the predictions of
#   interest are determined. Whether they are is again a question for the
#   profile likelihood, now of a prediction instead of a parameter.
#
# ## Identifiability in MxlPy {#sec-ident-mxlpy}
#
# MxlPy covers each of the methods above:
#
# | Function | Method | Cost |
# |---|---|---|
# | `symbolic.check_identifiability` | rank of $\mathcal{O}$ (@sec-lie-derivatives), STRIKE-GOLDD algorithm | symbolic, no data |
# | `identify.fisher_information` | $\mathcal{I}$, Wald intervals, eigenvalues and null space (@sec-fim) | one sensitivity evaluation |
# | `identify.identifiability_test` | refits pulled away from the optimum | a handful of fits |
# | `identify.profile_likelihood` | profiles, intervals and classification (@sec-profile-ident) | dozens of fits per parameter |
# | `identify.related_parameters` | identifiable combinations from profile paths | none beyond the profiles |
#
# **Structural identifiability.** `symbolic.check_identifiability` takes
# a symbolic model (`symbolic.to_symbolic_model`) and the measured
# variables as SymPy symbols. It reimplements STRIKE-GOLDD: it builds
# $\mathcal{O}$ from Lie derivatives, computes its generic rank, and
# removes columns one at a time to classify each parameter and each
# unmeasured variable. As in @sec-lie-derivatives, all initial values
# count as unknown. We check the chain with $y$ measured, and a variant
# in which the first rate is $v_1 = k_1 e \, x$ with an enzyme amount $e$
# as a second parameter.

# %%
# | warning: false
import contextlib
import io

import sympy
from mxlpy import Model, fit, fns, identify, plot, symbolic


def chain_model(k2: float = 2.0, *, enzyme: bool = False) -> Model:
    """The chain x -> y -> 0; with enzyme, v1 = k1 * e * x."""
    model = (
        Model()
        .add_parameters({"k1": 0.5, "k2": k2})
        .add_variables({"x": 2.0, "y": 0.0})
    )
    if enzyme:
        model.add_parameters({"e": 1.0}).add_reaction(
            "v1",
            fns.mass_action_2s,
            args=["x", "e", "k1"],
            stoichiometry={"x": -1, "y": 1},
        )
    else:
        model.add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
    return model.add_reaction(
        "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
    )


for enzyme in (False, True):
    with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
        result = symbolic.check_identifiability(
            symbolic.to_symbolic_model(chain_model(enzyme=enzyme)),
            outputs=[sympy.Symbol("y")],
        )
    print(f"enzyme = {enzyme}")
    print("  identifiable:", result.par_ident, " non-identifiable:", result.par_unident)
    print("  unobservable variables:", result.state_unobs)

# %% [markdown]
# The plain chain is fully identifiable and observable, as derived above
# (`par_ident` and `par_unident` list the parameters, `state_unobs` the
# variables the output can't determine).
# With the enzyme, $k_1$ and $e$ enter only as the product $k_1 e$, and
# both are reported as structurally non-identifiable, while $k_2$ and the
# unmeasured $x$ remain identifiable. The analysis works on the symbolic
# right-hand side, so it needs no data and no parameter values, and it
# takes a fraction of a second here; for models with many variables, the
# growing Lie derivatives make it expensive, as discussed above.
#
# **Fisher information.** `identify.fisher_information` evaluates the
# residual Jacobian once at the given parameters (a fit result, or a
# mapping), with the same derivative machinery as the fits
# (@sec-fitting-mxlpy), and returns $\mathcal{I}$ (`matrix`),
# $\Sigma$ (`covariance`), `std_errors`, `correlation`, `wald_ci()` and
# `eigen()`. Rank decisions use the singular values of $S_\chi$ with a
# relative tolerance `rtol`: `non_identifiable()` returns the null space,
# and parameters involved in it get infinite standard errors. `noise`
# takes the noise model of @sec-likelihoods-mxlpy; without it, the noise
# variance is estimated from the residuals and Wald intervals use the $t$
# distribution. `transform="log"` expresses uncertainties in $\log_{10}$
# units. Fitted initial values are given like parameters, by the
# variable's name. We fit the fast chain to the same data as above,
# measured $y$ only, with $x_0$ fitted.

# %%
# | warning: false
data_fast = pd.DataFrame({"y": datasets["fast, k2 = 20"]}, index=T)
nll = fit.GaussianNll(SIGMA)
fast_fit = fit.time_course(
    chain_model(20.0),
    p0={"k1": 0.4, "k2": 15.0, "x": 1.5},
    data=data_fast,
    loss_fn=nll,
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
).unwrap_or_err()

fim = identify.fisher_information(
    chain_model(20.0), data_fast, fast_fit, noise=SIGMA, transform="log"
)
print("eigenvalues:", fim.eigen()[0].round(3).to_list())
fim.wald_ci()

# %% [markdown]
# The eigenvalues are those of the hand-built computation multiplied by
# $(\ln 10)^2$, since MxlPy measures log parameters in decades, and the
# Wald intervals agree. For the enzyme variant, the null space is exact,
# and `non_identifiable()` names the combination:

# %%
# | warning: false
truth_both = pd.DataFrame(
    {"x": 2.0 * np.exp(-0.5 * T), "y": chain_y(np.array([0.5, 2.0, 2.0]))}, index=T
)
data_both = truth_both + SIGMA * np.random.default_rng(3).standard_normal(
    truth_both.shape
)
enzyme_fit = fit.time_course(
    chain_model(enzyme=True),
    p0={"k1": 0.3, "e": 2.0, "k2": 1.0},
    data=data_both,
    loss_fn=nll,
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
).unwrap_or_err()
fim_enzyme = identify.fisher_information(
    chain_model(enzyme=True), data_both, enzyme_fit, noise=SIGMA, transform="log"
)
print("rank:", fim_enzyme.rank)
fim_enzyme.non_identifiable().round(3)

# %% [markdown]
# Even with both species measured, the null vector, proportional to
# $(1, -1, 0)$ in $(\log k_1, \log e, \log k_2)$, says that $k_1$ and $e$
# can change in opposite proportions. `prior=` adds the curvature of priors to
# $\mathcal{I}$, which then becomes the posterior precision of the Laplace
# approximation (@sec-posterior-profile); a log-normal prior on $e$ makes
# $k_1$ identifiable as well. `variance_term=True` adds the information
# carried by a relative noise model, whose $\sigma$ depends on the
# parameters, which @eq-fisher leaves out.
#
# **Profile likelihood.** `identify.profile_likelihood` profiles every
# fitted parameter, or those in `names`, in both directions and in
# parallel. It refits from the optimum first, so a nearby point is enough
# as a start. Steps adapt to the profile, small near the optimum and
# large where it is flat; a side stops at the threshold (located by a few
# extra fits), at the end of the profiled range (the `bounds`, or three
# orders of magnitude around the optimum), or after `max_steps` fits.
# With a likelihood loss the threshold is $\tfrac12 \chi^2_{1, \alpha}$;
# for other losses it has to be given. `ci` lists the intervals and the
# classification of @sec-profile-ident.

# %%
# | label: fig-mxlpy-profiles
# | fig-cap: "Profiles of `identify.profile_likelihood` for the fast chain, with the threshold (dashed), the optimum (dotted) and the confidence interval (shaded). $k_1$ is identifiable; $k_2$ and $x_0$ are bounded from below only, and their profiles run to the end of the profiled range."
# | warning: false
with contextlib.redirect_stderr(io.StringIO()):
    profiles = identify.profile_likelihood(
        chain_model(20.0), data_fast, fast_fit, loss_fn=nll, transform="log"
    )
plot.profile_likelihood(profiles)
plt.show()

# %%
profiles.ci.round(4)

# %% [markdown]
# The intervals of $k_2$ and $x_0$ are open to the right, and both are
# classified as practically non-identifiable, as in @fig-profiles-k2. The
# profile of $k_2$ stops at the threshold on the left, so it doesn't see
# the mirror solution behind the barrier. If a profile finds a point
# better than the optimum it started from, `better_optimum` holds it: the
# start was a local optimum, and the analysis should be repeated from
# there. Profiles of steady-state data, protocols and several conditions
# take the same arguments as the fit functions.
#
# **Related parameters.** `identify.related_parameters` regresses the
# profiled coordinate of each non-identifiable parameter on the paths of
# the others along its profile, adding parameters until they explain the
# profile, in the spirit of @hengl2007. The result is the combination that
# stays constant, which is the one the data determine.

# %%
# | warning: false
with contextlib.redirect_stderr(io.StringIO()):
    enzyme_profiles = identify.profile_likelihood(
        chain_model(enzyme=True),
        data_both,
        enzyme_fit,
        loss_fn=nll,
        transform="log",
    )
print(enzyme_profiles.ci[["identifiability"]])
for relation in identify.related_parameters(profiles).relations:
    print("fast chain:", relation)
for relation in identify.related_parameters(enzyme_profiles).relations:
    print("enzyme:", relation)

# %% [markdown]
# For the enzyme variant, the profiles of $k_1$ and $e$ are flat and
# classified as structurally non-identifiable, and the relation $\log_{10}
# k_1 + \log_{10} e \approx \text{const}$ recovers the product $k_1 e$.
# For the fast chain, the relation between $k_2$ and $x_0$ is the ratio
# $x_0 / k_2$ derived in @sec-fim.
#
# **A quick test.** `identify.identifiability_test` sits between the
# Fisher information and profiles. It refits the parameters from a few
# random starts on a sphere of `radius` around the optimum (in decades
# for log parameters), with a penalty that holds them at that distance.
# If such a pulled fit stays within the threshold, the objective is flat
# along its direction, and the parameters that moved are flagged. It
# costs a handful of fits whatever the number of parameters, which makes
# it a cheap routine check after a fit, to be followed by profiles of the
# flagged parameters. With `recursive=True`, it fixes the parameter that
# moved most and repeats, until no flat direction remains.

# %%
# | warning: false
data_comparable = pd.DataFrame({"y": datasets["comparable, k2 = 2"]}, index=T)
comparable_fit = fit.time_course(
    chain_model(2.0),
    p0={"k1": 0.4, "k2": 2.5, "x": 1.5},
    data=data_comparable,
    loss_fn=nll,
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
).unwrap_or_err()
rows = {}
for name, model, data, start in [
    ("fast, radius 0.5", chain_model(20.0), data_fast, fast_fit),
    ("comparable, radius 0.5", chain_model(2.0), data_comparable, comparable_fit),
    ("comparable, radius 1", chain_model(2.0), data_comparable, comparable_fit),
]:
    radius = float(name.rsplit(" ", 1)[1])
    with contextlib.redirect_stderr(io.StringIO()):
        test = identify.identifiability_test(
            model, data, start, loss_fn=nll, radius=radius
        )
    rows[name] = {
        "identifiable": test.is_identifiable,
        "flagged": ", ".join(test.non_identifiable),
    }
pd.DataFrame.from_dict(rows, orient="index")

# %% [markdown]
# For the fast chain, the test flags $k_2$ and $x_0$, as the profiles
# did, at a fraction of their cost. For comparable rates it passes at a
# radius of half a decade, but at a radius of one decade it flags all
# three parameters. The pulled fits there land on the mirror solution
# $(k_1, k_2, x_0) \approx (2, 0.5, 0.5)$, about one decade from the
# optimum in log space and just as good. The test can't tell a second
# optimum at that distance from a flat direction; a profile can
# (@fig-profiles-k2). Either way, the result is worth knowing: a second
# optimum is a global non-identifiability.
#
# ## Summary
#
# - A parameter is structurally identifiable if perfect data determine it,
#   and practically identifiable if the actual data bound its confidence
#   interval on both sides. Locally identifiable parameters may still have
#   several isolated values that fit equally well, as $k_1$ and $k_2$ of
#   the chain observed through $y$.
# - Structural identifiability is decided from the model equations. The
#   Taylor series and differential algebra decide global identifiability;
#   the rank of the observability–identifiability matrix built from Lie
#   derivatives decides local identifiability and observability, more
#   cheaply.
# - The Fisher information $S_\chi^\top S_\chi$ gives asymptotic
#   covariances, Wald intervals, correlations and, through its
#   eigenvectors, the stiff and sloppy parameter combinations, from one
#   sensitivity evaluation. It linearises, and it can badly misrepresent
#   one-sided or curved uncertainty.
# - The profile likelihood follows the valley of the objective without
#   linearising. Crossing the threshold on both sides means identifiable,
#   a profile open on one side practically non-identifiable, a flat one
#   structurally non-identifiable.
# - Sloppy models have Fisher eigenvalues spread over many decades. Their
#   individual parameters are poorly determined, but their predictions
#   can still be precise, and complementary experiments can determine
#   them.
# - Non-identifiability is resolved by new data, prior knowledge,
#   reparametrisation or model reduction, or accepted if the predictions
#   of interest are determined.
# - In MxlPy, `symbolic.check_identifiability` checks structural
#   identifiability, `identify.fisher_information`,
#   `identify.identifiability_test` and `identify.profile_likelihood`
#   check practical identifiability at increasing cost, and
#   `identify.related_parameters` finds the identifiable combinations.
#
# **In the MxlPy documentation:** *Parameter identifiability* (profile
# likelihoods, the Fisher information with and without priors, the fast
# identifiability test and related parameters) and *Symbolic* (structural
# identifiability with `check_identifiability`).
