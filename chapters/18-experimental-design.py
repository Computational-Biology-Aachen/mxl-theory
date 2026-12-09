# %% [markdown]
# # Optimal experimental design {#sec-experimental-design}
#
# The previous chapters took the data as given and asked what they say:
# which parameters they determine (@sec-identifiability), how precise
# the predictions are (@sec-prediction-uncertainty), which mechanism
# they support (@sec-model-selection). Again and again, the answer was
# that the data were not good enough, and that a different experiment
# would have helped: a higher substrate concentration, an earlier time
# point, another observable. *Optimal experimental design* (OED) turns
# that hindsight into foresight. Before the experiment is done, the model
# predicts what each possible experiment would measure, and how much the
# result would teach us about the question at hand.
#
# All of the questions above have design versions. Which experiment
# determines the parameters best? Which one makes a particular
# prediction precise? Which one tells two candidate mechanisms apart?
# The answers share a structure: a *design space* of experiments that
# can actually be done, a *criterion* that scores each design, and an
# optimiser over the design space. They also share a problem. The score
# of an experiment depends on the parameters, which are what the
# experiment is supposed to determine. Designs computed at one guess of
# the parameters are *local*; *robust* and *Bayesian* designs average
# over the uncertainty instead, and *sequential* designs update the
# guess after every experiment.
#
# The chapter builds these ideas on the enzyme assay of
# @sec-prediction-uncertainty, whose single experiment left $K_m$ almost
# undetermined: first the classical criteria of the Fisher information,
# then the parameter dependence and its remedies, the expected
# information gain, designs for predictions and for model
# discrimination, and finally the sequential loop. It ends with what
# MxlPy offers for each step. The standard references are the books of
# @fedorov1972, @pukelsheim2006 and @atkinson2007; @franceschini2008
# and @kreutz2009 review the field for dynamic and biological models,
# and @huan2024 the Bayesian side.
#
# ## Designs and the information they carry {#sec-oed-setting}
#
# A *design* $\mathcal{E}$ is a set of measurements to be made: which
# observable, at which time, in which condition (initial values,
# parameters set by the experimenter such as an inhibitor
# concentration, input protocols). What is not yet known are the values
# that will be measured, but their distribution is: by the observation
# model of @sec-observation-model, the measurement $i$ of a design is
# $y_i = \hat y_i(p) + \eta_i$ with noise of standard deviation
# $\sigma_i$. For Gaussian noise, the Fisher information of the design is
# @eq-fisher, the sum over its measurements, and it depends on the
# design and the parameters but not on the measured values. Previous
# data and prior knowledge add their own information $\mathcal{I}_0$, so
# that after the new experiment the information is
#
# $$
# \mathcal{I}(\mathcal{E}; p) = \mathcal{I}_0
# + \sum_{i \in \mathcal{E}} \mathcal{I}_i(p) ,
# \qquad
# \mathcal{I}_i(p) = \frac{1}{\sigma_i^2}
# \nabla \hat y_i \, \nabla \hat y_i^\top ,
# $$ {#eq-design-information}
#
# with the gradients $\nabla \hat y_i = \partial \hat y_i / \partial p$
# from the sensitivities of @sec-local-sensitivities. Each measurement
# adds a rank-one matrix along its gradient: it determines one direction
# of parameter space, the direction in which its prediction changes.
# $\mathcal{I}_0$ is the Fisher information of the data at hand, or the
# precision of a Gaussian prior (@sec-posterior-profile). By
# @eq-asymptotic-covariance, $\mathcal{I}(\mathcal{E}; p)^{-1}$ is the
# covariance of the estimate that the experiment can be expected to
# deliver. Designing for parameter precision means making this matrix
# small, and the question is in which sense.
#
# The running example is the Michaelis–Menten assay of
# @eq-mm-integrated, with $V_\mathrm{max} = 1$ and $K_m = 5$. As before,
# the first experiment starts from $s_0 = 0.5$ and measures the
# substrate 20 times up to $t = 10$, well below $K_m$. The noise now has
# the absolute and relative parts of @eq-two-component-noise,
# $\sigma_\mathrm{abs} = 0.01$ and $\sigma_\mathrm{rel} = 0.02$, so that
# high concentrations are not measured with an unrealistic relative
# precision. The sensitivities in $\theta = \log p$ follow from the
# derivative of the Lambert function, $\mathrm{d} W(e^z) / \mathrm{d} z
# = W / (1 + W)$.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares
from scipy.special import logsumexp, wrightomega

SIGMA_ABS, SIGMA_REL = 0.01, 0.02
P_TRUE = np.array([1.0, 5.0])  # (V_max, K_m)
LOG_BOUNDS = tuple(np.log([1e-3, 1e4]))
T_FIRST = np.linspace(0.5, 10.0, 20)


def substrate(p: np.ndarray, t: float | np.ndarray, s0: float) -> np.ndarray:
    """s(t) of @eq-mm-integrated for p = (V_max, K_m); p may hold arrays."""
    vmax, km = p
    with np.errstate(all="ignore"):
        z = np.log(s0 / km) + (s0 - vmax * np.asarray(t)) / km
        return km * wrightomega(z).real


def sigma(y: np.ndarray) -> np.ndarray:
    """Noise of @eq-two-component-noise."""
    return np.sqrt(SIGMA_ABS**2 + (SIGMA_REL * y) ** 2)


def log_sens(p: np.ndarray, t: np.ndarray, s0: float) -> np.ndarray:
    """Exact sensitivities d s / d log(V_max, K_m), shape (len(t), 2)."""
    vmax, km = p
    t = np.asarray(t, dtype=float)
    w = wrightomega(np.log(s0 / km) + (s0 - vmax * t) / km).real
    dw = w / (1 + w)
    d_vmax = -t * dw
    d_km = w - dw * (1 + (s0 - vmax * t) / km)
    return np.column_stack([vmax * d_vmax, km * d_km])


def fim(p: np.ndarray, t: np.ndarray, s0: float) -> np.ndarray:
    """Fisher information in log(V_max, K_m) of measuring s at times t."""
    s_chi = log_sens(p, t, s0) / sigma(substrate(p, t, s0))[:, None]
    return s_chi.T @ s_chi


def simulate(p: np.ndarray, t: np.ndarray, s0: float, rng) -> np.ndarray:
    y = substrate(p, t, s0)
    return y + sigma(y) * rng.standard_normal(np.size(t))


THETA_START = np.log([0.5, 2.0])


def fit_assay(experiments: list, theta0: np.ndarray = THETA_START) -> np.ndarray:
    """Fit log(V_max, K_m) to experiments, a list of (s0, times, data)."""

    def residuals(theta: np.ndarray) -> np.ndarray:
        p = np.exp(theta)
        return np.concatenate(
            [
                (substrate(p, t, s0) - y) / sigma(substrate(p, t, s0))
                for s0, t, y in experiments
            ]
        )

    return least_squares(residuals, theta0, bounds=LOG_BOUNDS).x


rng = np.random.default_rng(0)
first = [(0.5, T_FIRST, simulate(P_TRUE, T_FIRST, 0.5, rng))]
theta_hat = fit_assay(first)
p_hat = np.exp(theta_hat)
I0 = fim(p_hat, T_FIRST, 0.5)
print("V_max, K_m:", p_hat.round(3))
print("standard errors of log p:", np.sqrt(np.diag(np.linalg.inv(I0))).round(3))
print("eigenvalues of I0:", np.linalg.eigvalsh(I0).round(2))

# %% [markdown]
# The situation is that of @sec-delta-method: the fit puts $K_m$ at less
# than half its true value, both parameters have standard errors of
# about $0.7$ in $\log p$, a factor of two, and the eigenvalues of
# $\mathcal{I}_0$ differ by almost four orders of magnitude. The
# well-determined combination is the ratio $V_\mathrm{max} / K_m$.
#
# ## The classical criteria: D, A and E {#sec-oed-criteria}
#
# A matrix can't be minimised; a *design criterion* $\Psi$ turns it into
# a number. The three classical ones [@kiefer1959; @atkinson2007]
# measure different aspects of the confidence ellipsoid of
# @sec-fim, whose axes have half-lengths proportional to the inverse
# square roots of the eigenvalues $\varsigma_k^2$ of $\mathcal{I}$:
#
# $$
# \Psi_\mathrm{D} = \log \det \mathcal{I}
# = \sum_k \log \varsigma_k^2 ,
# \qquad
# \Psi_\mathrm{A} = \operatorname{tr} \mathcal{I}^{-1}
# = \sum_k \varsigma_k^{-2} ,
# \qquad
# \Psi_\mathrm{E} = \min_k \varsigma_k^2 .
# $$ {#eq-oed-criteria}
#
# *D-optimal* designs maximise $\Psi_\mathrm{D}$, which minimises the
# volume of the ellipsoid. *A-optimal* designs minimise
# $\Psi_\mathrm{A}$, the sum of the parameter variances. *E-optimal*
# designs maximise $\Psi_\mathrm{E}$, which shortens the longest axis,
# the worst-determined combination; the *modified E* criterion
# minimises the condition number $\varsigma_1^2 / \varsigma_m^2$
# instead. D-optimality is the most widely used, for a practical reason:
# rescaling the parameters, $p \to c \odot p$, multiplies $\det
# \mathcal{I}$ by a constant, so the D-optimal design doesn't depend on
# units, while the A- and E-optimal ones do. In log coordinates, as
# here, all three measure relative precision, and the issue mostly
# disappears. D-optimality also has an information-theoretic meaning,
# which @sec-oed-bayesian derives.
#
# The candidates of the next experiment are five initial substrate
# concentrations, each measured 10 times between $t = 1$ and $10$. We
# score each by the criteria of @eq-design-information with the
# information of the first experiment as $\mathcal{I}_0$, evaluated at
# the estimate $\hat p$. For D we report the gain $\tfrac12 \log \det
# \mathcal{I}(\mathcal{E}) - \tfrac12 \log \det \mathcal{I}_0$, the
# logarithm of the factor by which the volume of the ellipse shrinks.

# %%
T_NEW = np.linspace(1.0, 10.0, 10)
CANDIDATES = [0.2, 0.5, 2.0, 5.0, 20.0]


def log_det(matrix: np.ndarray) -> float:
    return float(np.linalg.slogdet(matrix)[1])


rows = {}
for s0 in CANDIDATES:
    info = I0 + fim(p_hat, T_NEW, s0)
    cov = np.linalg.inv(info)
    eigenvalues = np.linalg.eigvalsh(info)
    rows[f"s0 = {s0:g}"] = {
        "D gain": 0.5 * (log_det(info) - log_det(I0)),
        "A": np.trace(cov),
        "E": eigenvalues[0],
        "condition number": eigenvalues[-1] / eigenvalues[0],
        "se(log V_max)": np.sqrt(cov[0, 0]),
        "se(log K_m)": np.sqrt(cov[1, 1]),
    }
pd.DataFrame(rows).T.round(3)

# %% [markdown]
# All three criteria choose $s_0 = 5$, the concentration around the
# (true) $K_m$, where the rate is neither linear nor saturated. Repeating
# the original experiment, or going lower, adds little: these
# experiments measure the same well-determined ratio again, and the
# standard errors stay near a factor of two. At $s_0 = 20$ the enzyme is
# saturated, which determines $V_\mathrm{max}$ but says less about $K_m$
# within ten time units, and the relative noise of the high
# concentrations reduces the information further. @fig-oed-ellipses
# shows the corresponding confidence ellipses.

# %%
# | label: fig-oed-ellipses
# | fig-cap: "95 % confidence ellipses of $(\\log_{10} V_\\mathrm{max}, \\log_{10} K_m)$ expected after the first experiment alone (grey) and after adding each candidate experiment, all computed at the current estimate. The first experiment determines the ratio $V_\\mathrm{max} / K_m$, along the diagonal. A second experiment at $s_0 = 5$ shrinks the ellipse most; one at $s_0 = 0.5$ barely changes it."
angles = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(angles), np.sin(angles)])
radius = np.sqrt(stats.chi2.ppf(0.95, 2))
centre = theta_hat / np.log(10)


def ellipse(info: np.ndarray) -> np.ndarray:
    cov = np.linalg.inv(info) / np.log(10) ** 2
    return centre[:, None] + radius * np.linalg.cholesky(cov) @ circle


fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained")
for ax, zoom in zip(axs, (False, True), strict=True):
    if not zoom:
        ax.fill(*ellipse(I0), color="0.85", label="first experiment")
    for k, s0 in enumerate(CANDIDATES):
        if zoom and s0 in (0.2, 0.5):
            continue
        ax.plot(
            *ellipse(I0 + fim(p_hat, T_NEW, s0)),
            lw=1,
            color=f"C{k}",
            label=f"+ $s_0$ = {s0:g}",
        )
    ax.plot(*np.log10(P_TRUE), "k*", label="truth")
    ax.set(xlabel=r"$\log_{10} V_\mathrm{max}$", ylabel=r"$\log_{10} K_m$")
axs[0].set_title("all candidates")
axs[1].set_title("zoomed")
axs[0].legend(frameon=False, fontsize="small")
plt.show()

# %% [markdown]
# Every ellipse is centred on the current estimate, not on the truth:
# the design predicts how precise the next estimate will be, not where
# it will land. That the true values lie outside some of the ellipses is
# no contradiction, but a first sign of the parameter dependence that
# @sec-oed-robust takes up.
#
# ## Where to measure: approximate designs {#sec-oed-approximate}
#
# Choosing among five candidates is a discrete search. The full design
# problem also chooses the sampling times, the number of replicates and
# the conditions, a combinatorial problem over all subsets of the
# possible measurements. Classical design theory relaxes it
# [@kiefer1960; @fedorov1972]. Instead of a set of measurements, an
# *approximate design* $\xi$ assigns a weight $\xi_i \ge 0$, $\sum_i
# \xi_i = 1$, to each candidate measurement $i$, the fraction of the
# budget spent on it, and its information per measurement is $\sum_i
# \xi_i \mathcal{I}_i$. The criteria are concave in the weights, so the
# relaxed problem is convex, and the *equivalence theorem* of
# @kiefer1960 characterises its optimum. A design $\xi$ is D-optimal if
# and only if
#
# $$
# \max_i \frac{1}{\sigma_i^2} \nabla \hat y_i^\top
# \Bigl( \sum_k \xi_k \mathcal{I}_k \Bigr)^{-1} \nabla \hat y_i = m ,
# $$ {#eq-equivalence}
#
# with equality at every measurement that the design uses. The left side
# is the variance of the prediction $\hat y_i$ in units of its noise,
# the delta method of @eq-delta-method applied to a candidate
# measurement. The theorem says that a D-optimal design measures where
# the model's predictions are most uncertain, and that once it is found,
# no candidate measurement has a prediction variance above $m$ noise
# variances. That also gives a stopping test for algorithms. The
# simplest is the *multiplicative algorithm*, which multiplies each
# weight by the left side of @eq-equivalence divided by $m$ and
# converges to the optimum from any design with positive weights
# [@silvey1978].
#
# We let it choose among 320 single measurements: 16 initial
# concentrations between $0.1$ and $50$, times $0.5$ to $10$, for one
# experiment from scratch ($\mathcal{I}_0 = 0$) at the current estimate.

# %%
S0_GRID = np.geomspace(0.1, 50, 16)
T_GRID = np.linspace(0.5, 10.0, 20)
rows_g = np.concatenate(
    [
        log_sens(p_hat, T_GRID, s0) / sigma(substrate(p_hat, T_GRID, s0))[:, None]
        for s0 in S0_GRID
    ]
)  # one row sigma_i^-1 grad y_i per candidate measurement
xi = np.full(len(rows_g), 1 / len(rows_g))
for _ in range(2000):
    info_xi = rows_g.T @ (xi[:, None] * rows_g)
    variance = np.einsum("ij,jk,ik->i", rows_g, np.linalg.inv(info_xi), rows_g)
    xi *= variance / 2
support = xi > 1e-3
print("max standardised prediction variance:", variance.max().round(4))
pd.DataFrame(
    {
        "s0": np.repeat(S0_GRID, T_GRID.size)[support],
        "t": np.tile(T_GRID, S0_GRID.size)[support],
        "weight": xi[support],
    }
).round(3)

# %% [markdown]
# The optimal design has $m = 2$ support points, one per parameter, each
# with half of the measurements: both at the last time, from $s_0
# \approx 1.8$ and $s_0 \approx 6.3$. This is typical. A D-optimal
# design for $m$ parameters often needs no more than $m$ distinct
# measurements, replicated, and the bound of @eq-equivalence is met
# exactly. @fig-oed-equivalence shows the variance function over the
# whole design space.

# %%
# | label: fig-oed-equivalence
# | fig-cap: "Standardised prediction variance (left side of @eq-equivalence) of every candidate measurement under the D-optimal approximate design, which puts half of the measurements on each of the two marked points. Nowhere does it exceed $m = 2$, and it reaches 2 exactly at the support points, as the equivalence theorem requires."
fig, ax = plt.subplots(figsize=(5.5, 3.3), layout="constrained")
mesh = ax.pcolormesh(
    T_GRID,
    S0_GRID,
    variance.reshape(S0_GRID.size, T_GRID.size),
    shading="nearest",
    cmap="viridis",
)
fig.colorbar(mesh, ax=ax, label="prediction variance / noise variance")
ax.plot(
    np.tile(T_GRID, S0_GRID.size)[support],
    np.repeat(S0_GRID, T_GRID.size)[support],
    "wo",
    mec="k",
)
ax.set(yscale="log", xlabel="sampling time $t$", ylabel="$s_0$")
plt.show()

# %% [markdown]
# Late samples are informative because the substrate has been consumed
# by then at a rate that depends on both parameters; within a window of
# ten time units, the latest time point is best. Two features of the
# result deserve a warning. First, a design with as many distinct
# measurements as parameters leaves nothing to check the model with: if
# the model is wrong, the data can't show it. Practical designs add
# measurements elsewhere, at some cost in efficiency. Second, the
# support points depend on the parameter values; with the true $K_m$
# they lie elsewhere. Rounding an approximate design to an *exact*
# design, a whole number of measurements per point, is usually a small
# step; alternatively, exchange algorithms optimise exact designs
# directly, by swapping one measurement in for another as long as the
# criterion improves [@fedorov1972; @atkinson2007].
#
# ## Local designs and their parameter dependence {#sec-oed-robust}
#
# For a linear model, $\nabla \hat y_i$ doesn't depend on $p$, and
# neither does the optimal design. For a nonlinear model it does, and a
# design that is optimal at the current estimate is only *locally*
# optimal. In the assay, the informative concentrations lie around
# $K_m$, which is what the experiment is meant to find out. The
# parameters plausible after the first experiment lie along the valley
# of constant $V_\mathrm{max} / K_m$, from $K_m \approx 1$ to $100$
# (@sec-prediction-profile). How good is a design at each of them? The
# usual measure is the *D-efficiency*,
#
# $$
# \mathrm{eff}_\mathrm{D}(\mathcal{E}; p) = \left(
# \frac{\det \mathcal{I}(\mathcal{E}; p)}
# {\det \mathcal{I}(\mathcal{E}^*_p; p)} \right)^{1/m} ,
# $$ {#eq-d-efficiency}
#
# where $\mathcal{E}^*_p$ is the design that would be D-optimal if $p$
# were the truth. An efficiency of $0.5$ means that the design needs
# twice as many measurements as the best one for the same precision.
# Two strategies make a design *robust* to the parameter uncertainty
# [@pronzato1985; @chaloner1995]. The *expected* (or pseudo-Bayesian)
# criterion averages $\Psi_\mathrm{D}$ over a distribution of plausible
# parameters, a prior or a posterior; the *maximin* criterion maximises
# the worst efficiency over a set of them. Here the experimenter can do
# two experiments, each with the 10 samples above, from any of 25
# initial concentrations between $0.1$ and $100$, and the plausible
# parameters are 30 points along the valley, equally weighted in $\log
# K_m$.

# %%
S0_FINE = np.geomspace(0.1, 100, 25)
KM_VALLEY = np.geomspace(1.0, 100.0, 30)
valley = [np.array([km * p_hat[0] / p_hat[1], km]) for km in KM_VALLEY]
single = np.array([[fim(p, T_NEW, s0) for s0 in S0_FINE] for p in valley])
pairs = single[:, :, None] + single[:, None, :]  # (K_m, first s0, second s0)
pair_log_det = np.linalg.slogdet(pairs)[1]
efficiency = np.exp((pair_log_det - pair_log_det.max(axis=(1, 2), keepdims=True)) / 2)

n = S0_FINE.size
local_info = np.array(
    [[fim(p_hat, T_NEW, a) + fim(p_hat, T_NEW, b) for b in S0_FINE] for a in S0_FINE]
)  # the local design is chosen at the estimate itself
designs = {
    "local, at K_m estimate": np.unravel_index(
        np.linalg.slogdet(local_info)[1].argmax(), (n, n)
    ),
    "expected log det": np.unravel_index(pair_log_det.mean(0).argmax(), (n, n)),
    "maximin efficiency": np.unravel_index(efficiency.min(0).argmax(), (n, n)),
}
robust_table = pd.DataFrame(
    {
        name: {
            "s0 of the two experiments": ", ".join(f"{S0_FINE[i]:.3g}" for i in ij),
            "mean efficiency": efficiency[:, ij[0], ij[1]].mean(),
            "worst efficiency": efficiency[:, ij[0], ij[1]].min(),
        }
        for name, ij in designs.items()
    }
).T
robust_table.round(3)

# %%
# | label: fig-oed-robust
# | fig-cap: "Left: the initial concentration of the best single experiment (D-optimal among the 25 values) for parameters along the valley of the first experiment; it follows $K_m$. Right: D-efficiency of three two-experiment designs along the valley. The local design, optimal at the current estimate (dotted line), loses almost all efficiency for large $K_m$; the robust designs spread their two experiments and lose less."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2), layout="constrained")
best_single = S0_FINE[np.linalg.slogdet(single)[1].argmax(axis=1)]
ax1.plot(KM_VALLEY, best_single, "o-", ms=3)
ax1.plot(KM_VALLEY, KM_VALLEY, "k:", lw=1, label=r"$s_0 = K_m$")
ax1.set(xscale="log", yscale="log", xlabel=r"$K_m$", ylabel=r"best $s_0$")
ax1.legend(frameon=False)
for name, ij in designs.items():
    ax2.plot(
        KM_VALLEY, efficiency[:, ij[0], ij[1]], label=name.replace("K_m", r"$K_m$")
    )
ax2.axvline(p_hat[1], color="0.5", ls=":", lw=1)
ax2.set(xscale="log", xlabel=r"$K_m$", ylabel="D-efficiency", ylim=(0, 1.05))
ax2.legend(frameon=False, fontsize="small")
plt.show()

# %% [markdown]
# The best initial concentration tracks $K_m$, roughly in proportion,
# and the local design puts its two experiments at $s_0 \approx 1.3$
# and $5.6$, close to the support points of @sec-oed-approximate, which
# are best for $K_m \approx 2.3$. At the upper end of the valley its
# efficiency drops to $4\,\%$. The robust designs hedge: they put one
# experiment at a low and one at a high concentration, give up
# efficiency near the estimate, and are never useless. The expected
# criterion even has the higher mean efficiency, $0.58$ against $0.48$.
# The maximin design is the more cautious of the two, trading mean
# efficiency ($0.46$) for a better worst case ($0.22$ against $0.14$). Which one to choose depends
# on how much the worst case matters, and on how much the set of
# plausible parameters is trusted; both are only as good as that set.
# The general lesson is that a robust design spreads its measurements
# where a local one concentrates them, because different parameters
# call for different experiments.
#
# Averaging over parameter samples multiplies the cost by their number.
# Cheaper approximations evaluate the criterion at a few well-chosen
# points, such as the $2m + 1$ *sigma points* of the unscented transform
# [@schenkendorf2009], or bound the worst case with linearised
# sensitivities. The cleaner answer to the parameter dependence is not
# to design all experiments at once, but one at a time, updating the
# parameters in between (@sec-oed-sequential).
#
# ## Bayesian design: expected information gain {#sec-oed-bayesian}
#
# Bayesian experimental design asks how much an experiment is expected
# to change what we believe [@lindley1956; @chaloner1995]. The change
# from prior to posterior is measured by the Kullback–Leibler divergence
# of @sec-npe, and its expectation over the outcomes the experiment
# might produce is the *expected information gain*,
#
# $$
# \mathrm{EIG}(\mathcal{E})
# = \mathbb{E}_{y} \Bigl[ D_\mathrm{KL}\bigl(
# \operatorname{pr}(p \mid y) \Vert \operatorname{pr}(p) \bigr) \Bigr]
# = \mathbb{E}_{p, y} \Bigl[
# \log \operatorname{pr}(y \mid p) - \log \operatorname{pr}(y)
# \Bigr] ,
# $$ {#eq-eig}
#
# with $y$ the data of the design $\mathcal{E}$, drawn from the prior
# predictive distribution. It is the *mutual information* between
# parameters and data, measured in nats. For a linear model with
# Gaussian noise and a Gaussian prior with precision $\mathcal{I}_0$,
# both distributions are Gaussian, and @eq-eig evaluates to
#
# $$
# \mathrm{EIG}(\mathcal{E}) = \tfrac12 \log \det \mathcal{I}(\mathcal{E})
# - \tfrac12 \log \det \mathcal{I}_0 ,
# $$ {#eq-eig-linear}
#
# the D gain of the table in @sec-oed-criteria. D-optimality with prior
# information is Bayesian design in the Laplace approximation; without
# prior information, it is its limit for a vague prior. For a nonlinear
# model, the posterior isn't Gaussian and @eq-eig has no closed form.
# Its *nested Monte Carlo* estimate [@ryan2003] draws parameters
# $p^{[i]}$ from the prior and simulated data $y^{[i]}$ from each, and
# estimates the evidence $\operatorname{pr}(y^{[i]})$ in the second
# term by averaging the likelihood over the same samples:
#
# $$
# \widehat{\mathrm{EIG}} = \frac{1}{n_\mathrm{MC}} \sum_{i=1}^{n_\mathrm{MC}}
# \Bigl[ \log \operatorname{pr}(y^{[i]} \mid p^{[i]})
# - \log \frac{1}{n_\mathrm{MC}} \sum_{j=1}^{n_\mathrm{MC}}
# \operatorname{pr}(y^{[i]} \mid p^{[j]}) \Bigr] .
# $$ {#eq-nmc-eig}
#
# Its cost is one simulation per sample and candidate, and $n_\mathrm{MC}^2$
# likelihood evaluations, which are cheap. The inner average is a
# biased estimate of the logarithm of the evidence; the bias shrinks as
# $1 / n_\mathrm{MC}$, and the estimate can't exceed $\log
# n_\mathrm{MC}$, which matters for very informative experiments
# [@huan2024]. We use the Laplace approximation of the first experiment
# as the prior, a Gaussian in $\theta$ with precision $\mathcal{I}_0$,
# and compare the estimate with @eq-eig-linear at $\hat p$ and with its
# average over the prior samples, the expected D criterion of
# @sec-oed-robust.

# %%
n_mc = 2000
rng = np.random.default_rng(1)
theta_prior = (
    theta_hat + rng.standard_normal((n_mc, 2)) @ np.linalg.cholesky(np.linalg.inv(I0)).T
)
p_prior = np.exp(theta_prior)


def nmc_eig(s0: float, rng) -> tuple[float, float]:
    """Nested Monte Carlo EIG of @eq-nmc-eig and its standard error."""
    y_hat = substrate(p_prior.T, T_NEW[:, None], s0).T  # (sample, time)
    sd = sigma(y_hat)
    y = y_hat + sd * rng.standard_normal(y_hat.shape)
    z = (y[:, None, :] - y_hat[None, :, :]) / sd[None, :, :]
    log_lik = -0.5 * np.sum(z**2, axis=2) - np.sum(np.log(sd), axis=1)[None, :]
    terms = np.diag(log_lik) - (logsumexp(log_lik, axis=1) - np.log(n_mc))
    return terms.mean(), terms.std() / np.sqrt(n_mc)


rows = {}
for s0 in CANDIDATES:
    eig, se = nmc_eig(s0, rng)
    rows[f"s0 = {s0:g}"] = {
        "EIG, nested MC": eig,
        "MC standard error": se,
        "D gain at p_hat": 0.5 * (log_det(I0 + fim(p_hat, T_NEW, s0)) - log_det(I0)),
        "D gain, prior mean": np.mean(
            [
                0.5 * (log_det(I0 + fim(p, T_NEW, s0)) - log_det(I0))
                for p in p_prior[:500]
            ]
        ),
    }
pd.DataFrame(rows).T.round(3)

# %% [markdown]
# The Bayesian criterion ranks the candidates as the local one did, and
# for most of them the numbers agree closely. The exception is the
# repeated experiment at $s_0 = 0.5$, worth twice as much under the
# prior as at the estimate. Under the prior, $K_m$ may be as small as
# $0.5$, and for such values a measurement at $s_0 = 0.5$ is no longer
# deep in the linear range and does carry information about $K_m$. The
# local criterion can't see this; averaging the local criterion over the
# prior, the last column, recovers the nested Monte Carlo estimate
# almost exactly. Here, the information of each experiment is close to
# that of a linear model at each plausible parameter, and the
# difference between local and Bayesian design is mostly the averaging.
# Where the posterior of the next experiment is far from Gaussian, for
# instance when it would be bimodal, only the full EIG captures it.
#
# The nested estimator becomes expensive for larger models and
# informative experiments, since $n_\mathrm{MC}$ has to grow with the
# EIG. Variational bounds on the EIG replace the inner average by a
# learned approximation of the posterior or of the evidence, much like
# the neural posterior estimation of @sec-npe, and can be maximised by
# gradient ascent over continuous design variables [@foster2019].
#
# ## Designing for predictions {#sec-oed-prediction}
#
# Parameters are rarely the goal (@sec-prediction-uncertainty), and the
# experiment that determines all of them best is not necessarily the
# one that determines a particular prediction best. If the goal is a
# prediction $\hat y_\star$, the criterion is its variance by the delta
# method,
#
# $$
# \Psi_\mathrm{c} = \nabla \hat y_\star^\top \,
# \mathcal{I}(\mathcal{E})^{-1} \, \nabla \hat y_\star ,
# $$ {#eq-c-optimal}
#
# to be minimised. Designs minimising it are called *c-optimal*, after
# the vector $c = \nabla \hat y_\star$; averaging it over several
# predictions, such as a whole time course, gives *V-* or *I-optimal*
# designs [@atkinson2007]. By @eq-delta-eigen, $\Psi_\mathrm{c}$ only
# counts the sloppy directions along which the prediction changes; an
# experiment that determines a direction irrelevant for the target
# doesn't improve the criterion. Unlike D-optimal designs, c-optimal
# designs can be singular: one direction of information is enough if it
# is the target's.
#
# We compare where a single additional measurement from $s_0 = 5$
# should be taken, by D-optimality and for two predictions of
# @sec-pred-setting: the substrate left at $t = 10$ of an assay started
# from $s_0 = 0.2$ (low) and at $t = 30$ from $s_0 = 20$ (high).

# %%
T_SINGLE = np.linspace(0.5, 30.0, 60)
TARGETS = {"low: s0 = 0.2, t = 10": (0.2, 10.0), "high: s0 = 20, t = 30": (20.0, 30.0)}
single_d, single_c = [], {name: [] for name in TARGETS}
for t in T_SINGLE:
    info = I0 + fim(p_hat, np.array([t]), 5.0)
    cov = np.linalg.inv(info)
    single_d.append(0.5 * (log_det(info) - log_det(I0)))
    for name, (s0_target, t_target) in TARGETS.items():
        grad = log_sens(p_hat, np.array([t_target]), s0_target)[0]
        value = substrate(p_hat, t_target, s0_target)
        single_c[name].append(np.sqrt(grad @ cov @ grad) / value)  # relative se

# %%
# | label: fig-oed-prediction
# | fig-cap: "One additional measurement of $s$ from $s_0 = 5$, as a function of its time. Left: the D gain. Right: the relative standard error of two predictions after the measurement (delta method, @eq-c-optimal). The dots mark the optima. The D-optimal time is not the best for either prediction, and the best times for the two predictions differ."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
ax1.plot(T_SINGLE, single_d)
ax1.plot(T_SINGLE[np.argmax(single_d)], max(single_d), "ko")
ax1.set(xlabel="time of the measurement", ylabel="D gain (nats)")
for name, values in single_c.items():
    (line,) = ax2.plot(T_SINGLE, values, label=name)
    ax2.plot(T_SINGLE[np.argmin(values)], min(values), "o", color=line.get_color())
ax2.set(yscale="log", xlabel="time of the measurement", ylabel="relative se")
ax2.legend(frameon=False, fontsize="small")
plt.show()
print("D-optimal time:", T_SINGLE[np.argmax(single_d)])
for name, values in single_c.items():
    print(f"c-optimal time for {name}:", T_SINGLE[np.argmin(values)])

# %% [markdown]
# The D-optimal measurement is taken at $t = 18$, when the substrate is
# almost used up. The low-substrate prediction has a shallow optimum at
# $t = 10$, the time of the prediction itself, and hardly cares about
# the time between 5 and 20; the high one is best served by a
# measurement at $t = 16$, a little earlier than the D-optimal time,
# and is far more sensitive to it.
# Each criterion asks for the measurement whose gradient best matches
# what it needs: for D the sloppy direction, for the predictions the
# component of their own gradient along it. With more parameters the
# differences grow, because a prediction typically depends on a few
# parameter combinations, and a D-optimal design spends much of its
# effort on the others. If the prediction depends only on stiff
# combinations, no experiment improves it noticeably, and $\Psi_\mathrm{c}$
# says so before anything is measured.
#
# ## Designing for model discrimination {#sec-oed-discrimination}
#
# @sec-discrimination ended with two candidates that fit the same data
# equally well, the Michaelis–Menten model and first-order decay $s =
# s_0 e^{-k t}$, and the observation that only an experiment in which
# they disagree can decide. The simplest criterion is the expected
# misfit of one model if the other is true, the noise-scaled squared
# difference of their predictions [@hunter1965],
#
# $$
# \Psi_\mathrm{HR} = \sum_{i \in \mathcal{E}}
# \frac{\bigl(\hat y_{i,a}(\hat p_a) - \hat y_{i,b}(\hat p_b)\bigr)^2}
# {\sigma_i^2} = \Delta \hat y_{ab}^\top \Sigma_\eta^{-1} \Delta \hat y_{ab} ,
# $$ {#eq-hunter-reiner}
#
# with $\Delta \hat y_{ab}$ the vector of prediction differences and
# $\Sigma_\eta$ the diagonal noise covariance. It is the noncentrality of
# the $\chi^2$ test of model $b$ if model $a$ is true, and its
# generalisation to nonlinear models, *T-optimality*
# [@atkinson1975], is the minimal misfit that $b$ can reach after
# refitting to the predictions of $a$. Both treat the fitted parameters
# as exact. But a difference that a model can produce by moving its
# parameters within their uncertainty decides nothing. Box and Hill
# [@box1967] therefore compare the predictive distributions of the
# models, including parameter uncertainty, and @buzziferraris1983
# compare the prediction difference with its total variance,
#
# $$
# \Psi_\mathrm{BF} = \Delta \hat y_{ab}^\top
# \bigl( 2 \Sigma_\eta + \Sigma_{\hat y, a} + \Sigma_{\hat y, b} \bigr)^{-1}
# \Delta \hat y_{ab} ,
# \qquad
# \Sigma_{\hat y, a} = \nabla \hat y_a^\top \, \Sigma_a \, \nabla \hat y_a ,
# $$ {#eq-buzzi-ferraris}
#
# where $\Sigma_{\hat y, a}$ is the delta-method covariance of model
# $a$'s predictions of the new measurements, with $\nabla \hat y_a$ the
# matrix of their gradients and $\Sigma_a$ the parameter covariance
# from the data at hand. For more than two candidates, the pairwise
# criteria are summed, weighted for instance by Akaike weights
# (@sec-information-criteria). We fit first-order decay to the first
# experiment and score initial concentrations between $0.1$ and $100$
# with the same ten sampling times as before.

# %%
s0_first, t_first, y_first = first[0]


def decay(k: float, t: np.ndarray, s0: float) -> np.ndarray:
    return s0 * np.exp(-k * np.asarray(t))


def decay_residuals(u: np.ndarray) -> np.ndarray:
    y_hat = decay(np.exp(u[0]), t_first, s0_first)
    return (y_hat - y_first) / sigma(y_hat)


u_hat = least_squares(decay_residuals, [np.log(0.2)]).x
k_hat = float(np.exp(u_hat[0]))
mm_residuals = (substrate(p_hat, t_first, s0_first) - y_first) / sigma(
    substrate(p_hat, t_first, s0_first)
)
print(
    f"first-order decay: k = {k_hat:.3f}, chi2 = {np.sum(decay_residuals(u_hat) ** 2):.1f}"
)
print(f"Michaelis-Menten: chi2 = {np.sum(mm_residuals**2):.1f} (20 data points)")

# log-k sensitivity of the decay model on the first experiment
s_decay = (
    -k_hat
    * t_first
    * decay(k_hat, t_first, s0_first)
    / sigma(decay(k_hat, t_first, s0_first))
)
cov_decay = 1 / np.sum(s_decay**2)
cov_mm = np.linalg.inv(I0)

S0_DISC = np.geomspace(0.1, 100, 41)
hunter_reiner, buzzi_ferraris = [], []
for s0 in S0_DISC:
    y_mm, y_decay = substrate(p_hat, T_NEW, s0), decay(k_hat, T_NEW, s0)
    diff = y_mm - y_decay
    noise_var = 0.5 * (sigma(y_mm) ** 2 + sigma(y_decay) ** 2)
    grad_mm = log_sens(p_hat, T_NEW, s0)
    grad_decay = (-k_hat * T_NEW * y_decay)[:, None]
    total = (
        np.diag(2 * noise_var)
        + grad_mm @ cov_mm @ grad_mm.T
        + cov_decay * grad_decay @ grad_decay.T
    )
    hunter_reiner.append(np.sum(diff**2 / noise_var))
    buzzi_ferraris.append(diff @ np.linalg.solve(total, diff))

# %%
# | label: fig-oed-discrimination
# | fig-cap: "Discrimination criteria between Michaelis–Menten kinetics and first-order decay, both fitted to the first experiment, for a second experiment started from $s_0$ (10 samples up to $t = 10$). Hunter–Reiner (@eq-hunter-reiner) takes the fitted parameters as exact; Buzzi-Ferraris (@eq-buzzi-ferraris) discounts the differences that parameter uncertainty can explain, and is smaller by a factor of 2.5 to 100. Both are negligible at the concentration of the first experiment (dotted line)."
fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
ax.plot(S0_DISC, hunter_reiner, label="Hunter–Reiner")
ax.plot(S0_DISC, buzzi_ferraris, label="Buzzi-Ferraris")
ax.axvline(0.5, color="0.5", ls=":", lw=1)
ax.set(xscale="log", yscale="log", xlabel="$s_0$", ylabel="criterion")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# Both models fit the first experiment within the noise, and both
# criteria are of order one near $s_0 = 0.5$: repeating the experiment
# would not decide. Both increase with the initial concentration,
# because the saturated enzyme consumes substrate at a constant rate,
# which no first-order rate reproduces. But the Hunter–Reiner criterion
# is up to a hundred times larger. It assumes that the Michaelis–Menten
# parameters are known, while @sec-prediction-uncertainty showed that
# its high-substrate predictions vary by a factor of six over the
# plausible parameters. Some of the predicted difference could be
# absorbed by refitting, and only Buzzi-Ferraris accounts for it. A
# discrimination design based on @eq-hunter-reiner overstates what the
# experiment will deliver, and when uncertainty and difference depend
# differently on the design, it chooses the wrong experiment.
#
# The same issue has more careful answers. Robust designs maximise the
# worst-case separation over the confidence regions of both models
# [@stegmaier2013], at the cost of a min–max optimisation. Bayesian designs
# treat the model index as one more unknown and maximise the mutual
# information between it and the data, @eq-eig with the model in place
# of the parameters, estimated from posterior samples of each candidate
# [@vanlier2014]. And when no candidate may be right, the question
# becomes which experiment would reveal the missing structure, a design
# version of the adequacy checks of @sec-adequacy.
#
# ## Sequential design {#sec-oed-sequential}
#
# Every design so far depends on what is known before the experiment,
# and every experiment changes what is known. *Sequential* design
# embraces this: design one experiment, perform it, update the estimate
# or posterior, and design the next with the new information as
# $\mathcal{I}_0$. The parameter dependence of local designs becomes
# much less harmful, since every round corrects the guess, and the
# loop ends when the question is answered or the budget is spent. In
# the Bayesian version, the posterior of one round is the prior of the
# next; sequential Monte Carlo (@sec-smc) adds the new data by tempering
# only its likelihood.
#
# We run four rounds of the loop on the assay. Each round chooses the
# D-optimal experiment among the five candidates at the current
# estimate, simulates its data from the truth, and refits all data. As a
# comparison, the same budget is spent on repeating the original
# experiment.


# %%
def sequential(strategy: str, n_rounds: int = 4, seed: int = 3) -> pd.DataFrame:
    """Run the design-measure-refit loop; strategy 'D-optimal' or 'repeat'."""
    rng = np.random.default_rng(seed)
    experiments, theta, rows = list(first), theta_hat, []
    for rnd in range(n_rounds + 1):
        p = np.exp(theta)
        info = sum(fim(p, t, s0) for s0, t, _ in experiments)
        se = np.sqrt(np.diag(np.linalg.inv(info)))
        s0_next = None
        if rnd < n_rounds:
            s0_next = 0.5
            if strategy == "D-optimal":
                s0_next = max(
                    CANDIDATES, key=lambda s0: log_det(info + fim(p, T_NEW, s0))
                )
        rows.append(
            {"round": rnd, "next s0": s0_next, "V_max": p[0], "K_m": p[1]}
            | {"se(log V_max)": se[0], "se(log K_m)": se[1]}
        )
        if s0_next is not None:
            experiments.append((s0_next, T_NEW, simulate(P_TRUE, T_NEW, s0_next, rng)))
            theta = fit_assay(experiments, theta)
    return pd.DataFrame(rows).set_index("round")


loops = {name: sequential(name) for name in ("D-optimal", "repeat")}
pd.concat(loops, names=["strategy"]).round(3)

# %%
# | label: fig-oed-sequential
# | fig-cap: "Estimates of $K_m$ with their 95 % Wald intervals after each round of the sequential loop, for D-optimal experiments (left) and repetitions of the original experiment (right). The dotted line is the true value. The first designed experiment moves the estimate to the truth and shrinks the interval by more than an order of magnitude; repetitions of the uninformative experiment leave both erratic."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained", sharey=True)
for ax, (name, table) in zip(axs, loops.items(), strict=True):
    half = 1.96 * table["se(log K_m)"]
    lower = table["K_m"] * np.exp(-half)
    upper = table["K_m"] * np.exp(half)
    ax.errorbar(
        table.index,
        table["K_m"],
        yerr=[table["K_m"] - lower, upper - table["K_m"]],
        fmt="o",
        capsize=3,
    )
    ax.axhline(P_TRUE[1], color="k", ls=":", lw=1)
    ax.set(yscale="log", xlabel="round", title=name)
axs[0].set_ylabel("$K_m$")
plt.show()

# %% [markdown]
# The first designed experiment, at $s_0 = 5$, does most of the work:
# the estimate of $K_m$ moves from $2.3$ to close to its true value, and
# its standard error shrinks from a factor of two to about $5\,\%$.
# Then the design changes. With the corrected estimate, the loop asks
# for $s_0 = 2$ and $20$, around the new $K_m$, and spreads its
# experiments as the robust designs of @sec-oed-robust did. Repeating
# the original experiment four times, by contrast, leaves the standard
# errors at a factor of two or worse (they are evaluated at the current
# estimate, which wanders along the valley).
# More data of the wrong kind don't help.
#
# Greedy one-step-ahead design is *myopic*: it doesn't plan for the
# experiments that come after. For a fixed linear-Gaussian model, the
# information gain is a monotone submodular function of the set of
# measurements, and greedy selection is then guaranteed to reach at
# least a fraction $1 - 1/e$ of the best possible gain [@krause2008].
# For nonlinear models no such guarantee holds, but greedy design is
# rarely far off in practice. When experiments run in parallel, a whole
# batch is chosen at once: greedily, then improved by exchange, with
# experiments already committed to counted as fixed. Non-myopic
# alternatives plan several steps ahead, by dynamic programming over
# the possible outcomes or with a learned *policy* that maps the data
# so far to the next design, trained once on simulations and then
# applied without further optimisation [@foster2021].
#
# ## Experimental design in MxlPy {#sec-oed-mxlpy}
#
# The building block of every criterion of this chapter is the Fisher
# information of a design that hasn't been measured, and MxlPy 0.77, the
# version this book is built with, computes it with
# `identify.fisher_information` (@sec-ident-mxlpy). With a noise model,
# the information depends only on the model's predictions and their
# sensitivities (@eq-design-information), so the data of a planned
# experiment can be any placeholder with its times and observables. The
# data argument takes a mapping of `fit.Condition`s: the measured
# experiment, and the planned one with its own initial values and
# noise. The result's `matrix` is then $\mathcal{I}(\mathcal{E})$ with
# the measured data as $\mathcal{I}_0$, and its `covariance` and
# `std_errors` are what the planned experiment would deliver. We fit the
# first experiment with MxlPy, using the same noise model
# (`fit.Noise`, whose default form is @eq-two-component-noise).

# %%
# | warning: false
from mxlpy import Model, fit, fns, identify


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


noise = fit.Noise(absolute=SIGMA_ABS, relative=SIGMA_REL)
first_df = pd.DataFrame({"s": y_first}, index=T_FIRST)
assay_fit = fit.time_course(
    assay(),
    p0={"vmax": 0.5, "km": 2.0},
    data=first_df,
    loss_fn=fit.GaussianNll(noise),
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
    bounds={"vmax": (1e-3, 1e4), "km": (1e-3, 1e4)},
).unwrap_or_err()
print({k: round(float(v), 3) for k, v in assay_fit.best_pars.items()})

measured = fit.Condition(first_df, y0={"s": 0.5}, noise=noise)
placeholder = pd.DataFrame({"s": np.zeros(T_NEW.size)}, index=T_NEW)
rows = {}
for s0 in CANDIDATES:
    planned = fit.Condition(placeholder, y0={"s": s0}, noise=noise)
    info = identify.fisher_information(
        assay(),
        {"first": measured, "planned": planned},
        assay_fit,
        transform="log",
    )
    rows[f"s0 = {s0:g}"] = {
        "log det": log_det(info.matrix.to_numpy()),
        **{f"se(log10 {k})": v for k, v in info.std_errors.items()},
    }
pd.DataFrame(rows).T.round(4)

# %% [markdown]
# The standard errors are those of the table in @sec-oed-criteria,
# divided by $\ln 10$, since MxlPy measures log parameters in decades,
# up to a small difference in the estimate: with relative noise, MxlPy's
# Gaussian likelihood includes the $\log \sigma_i$ terms, which the
# hand-built least-squares fit leaves out. The ranking is the same. `prior=` adds the curvature of priors to the
# matrix, which gives the Laplace EIG of @eq-eig-linear, and the
# delta-method variance of any prediction (@eq-c-optimal) follows from
# `covariance` and the prediction's sensitivities. Averages over
# parameter samples, from `fit.mcmc` or an ensemble of fits, are loops
# over the same call. For model discrimination, `select.compare`
# (@sec-select-mxlpy) supplies the fitted rivals and their Akaike
# weights, and its fits provide the predictions and covariances of
# @eq-buzzi-ferraris.
#
# **Coming in a later release.** The current development version of
# MxlPy adds a `design` module for the whole loop of this chapter; it
# will be available in a release after 0.77. A `design.Candidate`
# describes a possible experiment like a `fit.Condition` without data:
# its settings (initial values, parameters, protocol), what can be
# measured and when, its noise, and its cost, a setup cost per
# experiment and a cost per sample. `design.information` computes the
# Fisher information of candidates without data, and
# `design.next_experiment` scores them with a criterion, given the
# information already available (`prior_information`), and also selects
# the samples within each candidate, by gain per cost under a minimal
# spacing. `design.batch` chooses several experiments under a budget,
# greedily and then by Fedorov exchange, with experiments already
# committed to as `scheduled`.
#
# The criteria cover the chapter. `DOptimal`, `AOptimal`, `EOptimal` and
# `ModifiedE` implement @eq-oed-criteria, and each takes a `target`
# prediction, which turns it into the goal-oriented criterion of
# @sec-oed-prediction. `design.Expected` averages any criterion over
# parameter samples (the expected criterion of @sec-oed-robust, or a
# quantile for a worst case), with samples from MCMC, SMC or
# `design.SigmaPoints`, the sigma points of the Fisher information.
# `PredictionWidth` and `ExpectedShrinkage` replace the Fisher
# information by profile likelihoods, for parameters as poorly
# determined as $K_m$ here. `design.Eig` estimates @eq-nmc-eig from the
# particles of a `fit.smc` posterior, whose `update` method performs the
# Bayesian step of the sequential loop. For discrimination,
# `design.discriminate` scores candidates with `BuzziFerraris`
# (the default), `HunterReiner`, `BoxHill`, `KullbackLeibler`, the
# robust `RobustMaxMin` of @stegmaier2013, or the Bayesian `ModelEig` and
# `PredictiveDivergence`; `CorrectionDetection` designs experiments that
# would reveal a learned correction of the kind of @sec-adequacy.
# Finally, `design.Free` turns a setting of a candidate (sampling
# times, an initial value, a parameter or a protocol entry) into a
# continuous design variable, which `design.optimise` optimises by
# multistart local optimisation with gradients of the criterion; for
# Bayesian design, the variational bound `design.Pce` and the
# experimental `design.train_policy`, a learned policy of the kind
# described in @sec-oed-sequential, extend this to adaptive designs.
#
# ## Summary
#
# - An experimental design is chosen before any data exist, from the
#   model's predictions and their sensitivities. For Gaussian noise,
#   every measurement adds a rank-one term to the Fisher information,
#   and $\mathcal{I}(\mathcal{E})^{-1}$ is the covariance the design is
#   expected to deliver.
# - D-optimal designs maximise $\log \det \mathcal{I}$, the volume of
#   the confidence ellipsoid, and don't depend on parameter units;
#   A-optimal designs minimise the summed variances, E-optimal designs
#   the worst-determined direction.
# - Approximate designs relax the choice of measurements to weights. By
#   the equivalence theorem, a D-optimal design measures where the
#   predictions are most uncertain, often at only as many distinct
#   points as there are parameters, which leaves nothing to check the
#   model with.
# - For nonlinear models, optimal designs depend on the unknown
#   parameters. Robust designs average the criterion over plausible
#   parameters or maximise the worst efficiency, and they spread
#   measurements where local designs concentrate them.
# - The expected information gain is the Bayesian criterion. For
#   linear-Gaussian models it equals the D gain with prior information;
#   in general it is estimated by nested Monte Carlo over prior samples.
# - Goal-oriented (c-optimal) designs minimise the variance of the
#   predictions of interest and can choose quite different
#   measurements from D-optimal ones.
# - Discrimination designs look for experiments in which the candidates
#   disagree. Criteria that ignore parameter uncertainty, such as
#   Hunter–Reiner, overstate the separation; Buzzi-Ferraris, Box–Hill,
#   robust and Bayesian criteria account for it.
# - Sequential design alternates designing, measuring and updating, and
#   corrects the parameter guess of local designs after every round.
#   Greedy choices are myopic but usually effective.
# - In MxlPy 0.77, `identify.fisher_information` evaluates the
#   information of planned experiments for every criterion of the
#   chapter; the development version's `design` module adds candidates
#   with costs, all criteria of the chapter, batch and continuous
#   designs.
#
# **In the MxlPy documentation:** *Parameter identifiability* (the
# Fisher information with and without priors) and, in the development
# version, *Optimal experimental design* (candidates, FIM, robust,
# profile-likelihood and Bayesian criteria, discrimination, adequacy and
# continuous designs).
