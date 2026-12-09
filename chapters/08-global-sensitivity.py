# %% [markdown]
# # Global sensitivity analysis {#sec-global-sensitivity}
#
# The derivatives of @sec-local-sensitivities answer a precise question:
# how does the output change if the parameters move a little away from one
# particular point $p_0$? In practice, that point is rarely known. Rate
# constants measured in vitro, taken from a database or estimated from a
# few experiments are often uncertain by a factor of two or ten. A local
# derivative evaluated at the "wrong" $p_0$ can rank the parameters
# differently from one evaluated a factor of three away, and it says nothing
# about what happens when two parameters change together.
#
# *Global* sensitivity analysis takes the whole region of plausible
# parameters into account. It treats the parameters as random variables
# spread over that region and asks how much of the resulting spread of the
# output each parameter is responsible for [@saltelli2008]. The answer
# comes from sampling: the model is evaluated at hundreds or thousands of
# parameter sets, and the indices are statistics of the results. This
# chapter covers the two methods MxlPy offers, Morris screening and Sobol
# indices, the sampling designs underneath them, and how to tell whether a
# local analysis would have been enough.
#
# ## Why local derivatives are not enough {#sec-gsa-why}
#
# We use a small pathway with a closed-form steady state throughout: a
# constant inflow produces $S$, a Michaelis–Menten enzyme converts it into
# $P$, and $P$ is degraded,
#
# $$
# \varnothing \xrightarrow{k_\mathrm{in}} S
# \xrightarrow{v_\mathrm{max} S / (K_m + S)} P
# \xrightarrow{k_\mathrm{out} P} \varnothing .
# $$
#
# At steady state all three rates equal $k_\mathrm{in}$, so
#
# $$
# S^* = \frac{K_m k_\mathrm{in}}{v_\mathrm{max} - k_\mathrm{in}}, \qquad
# P^* = \frac{k_\mathrm{in}}{k_\mathrm{out}},
# $$ {#eq-gsa-steady-state}
#
# which exists only if the enzyme can keep up, $v_\mathrm{max} >
# k_\mathrm{in}$. Our output is $Y = S^*$. It doesn't depend on
# $k_\mathrm{out}$ at all, which makes $k_\mathrm{out}$ a useful *dummy*
# parameter: every method should report it as irrelevant. At the reference
# point $k_\mathrm{in} = 1$, $v_\mathrm{max} = 4$, $K_m = k_\mathrm{out} =
# 1$, the scaled sensitivities (the response coefficients of @sec-mca) are
#
# $$
# \frac{\partial \ln S^*}{\partial \ln K_m} = 1, \qquad
# \frac{\partial \ln S^*}{\partial \ln k_\mathrm{in}}
# = \frac{v_\mathrm{max}}{v_\mathrm{max} - k_\mathrm{in}} = \frac{4}{3}, \qquad
# \frac{\partial \ln S^*}{\partial \ln v_\mathrm{max}}
# = -\frac{v_\mathrm{max}}{v_\mathrm{max} - k_\mathrm{in}} = -\frac{4}{3}.
# $$ {#eq-gsa-local}
#
# A local analysis would rank $k_\mathrm{in}$ and $v_\mathrm{max}$ equally,
# slightly ahead of $K_m$. But both nonzero coefficients involving
# $v_\mathrm{max} - k_\mathrm{in}$ change with the point at which they are
# evaluated. @fig-gsa-why shows $S^*$ against $v_\mathrm{max}$: as
# $v_\mathrm{max}$ approaches $k_\mathrm{in}$, the slope diverges, and how
# close that is depends on $k_\mathrm{in}$. The effect of one parameter
# depends on the value of another. Such an *interaction* is invisible to
# derivatives taken one parameter at a time at a single point.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = ["k_in", "vmax", "km", "k_out"]
P0 = np.array([1.0, 4.0, 1.0, 1.0])


def s_star(p: np.ndarray) -> np.ndarray:
    """Steady-state S of the pathway, vectorised over the rows of p."""
    k_in, vmax, km, _k_out = np.asarray(p).T
    return km * k_in / (vmax - k_in)


# %%
# | label: fig-gsa-why
# | fig-cap: "Steady-state $S^*$ of the pathway against $v_\\mathrm{max}$, for three inflows $k_\\mathrm{in}$ (log–log axes, $K_m = 1$). Dashed: the tangent at the reference point, whose slope is the response coefficient $-4/3$ of @eq-gsa-local. The slope varies along each curve and between curves: the effect of $v_\\mathrm{max}$ depends on where it is evaluated and on the value of $k_\\mathrm{in}$."
vmax = np.geomspace(1.6, 10, 200)
fig, ax = plt.subplots(figsize=(6, 3.5))
for k_in, colour in zip((0.5, 1.0, 1.5), ("C0", "C1", "C2"), strict=True):
    p = np.column_stack([np.full_like(vmax, k_in), vmax, np.ones_like(vmax), vmax])
    ax.plot(vmax, s_star(p), color=colour, label=f"$k_\\mathrm{{in}} = {k_in}$")
y_ref = s_star(P0[None, :])[0]
ax.plot(vmax, y_ref * (vmax / P0[1]) ** (-4 / 3), color="C1", ls="--", lw=1)
ax.plot(P0[1], y_ref, "o", color="C1")
ax.set(
    xscale="log",
    yscale="log",
    ylim=(0.05, 20),
    xlabel=r"$v_\mathrm{max}$",
    ylabel=r"$S^*$",
)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The obvious repair, scanning each parameter over its range while holding
# the others at their reference values (@sec-scans), shows the
# nonlinearity but still misses the interactions. It also explores a
# vanishing part of parameter space: all its points lie on $m$ lines
# through $p_0$, and in a box of $m$ dimensions even the ball inscribed in
# the box, which contains every one-at-a-time scan, fills only about
# $0.25\,\%$ of it for $m = 10$ [@saltelli2010perfunctory]. A global
# method must move all parameters at once.
#
# ## The setting {#sec-gsa-setting}
#
# Global sensitivity analysis needs three choices before any computation.
#
# - **A scalar output** $Y = g(p)$. For steady states this is a
#   concentration or flux; for time courses it is a summary such as the
#   value at a fixed time, the peak, or the area under the curve. A
#   time-resolved analysis repeats everything for each time point.
# - **A range for every parameter**, usually a box $p_i \in [a_i, b_i]$.
#   The results are statements about this box, not about the model in
#   general: widen the range of one parameter and its share of the
#   variance grows. Choosing the box is the modelling decision that matters
#   most, and it should reflect what is actually uncertain.
# - **A distribution on the box.** The standard choice treats the
#   parameters as independent and uniformly distributed. For rate constants
#   known up to a factor, uniform in $\ln p_i$ (*log-uniform*) is usually
#   more natural, since a factor of two up and down then have equal weight.
#
# All methods below work on the unit cube $z \in [0, 1]^m$ and map each
# sample to parameter space, $p_i = a_i + z_i (b_i - a_i)$ for uniform and
# $p_i = a_i (b_i / a_i)^{z_i}$ for log-uniform parameters. Here we use the
# log-uniform box $p_i \in [p_{0,i} / f, \, f p_{0,i}]$ around the
# reference point, with a factor $f = 1.8$ unless stated otherwise. It
# keeps $v_\mathrm{max} > k_\mathrm{in}$ everywhere.


# %%
def log_box(z: np.ndarray, factor: float = 1.8) -> np.ndarray:
    """Map the unit cube to the log-uniform box [P0 / factor, P0 * factor]."""
    return P0 * factor ** (2 * np.asarray(z) - 1)


def linear_box(z: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Map the unit cube to the uniform box [lower, upper]."""
    return lower + np.asarray(z) * (upper - lower)


def g_log(z: np.ndarray, factor: float = 1.8) -> np.ndarray:
    """The output S* as a function on the unit cube."""
    return s_star(log_box(z, factor))


# %% [markdown]
# ## Sampling designs {#sec-sampling}
#
# Every global method estimates integrals over the box, such as means and
# variances of $Y$, by averages over $N$ samples. How the samples are placed
# decides how quickly these averages converge.
#
# - **Random (Monte Carlo) sampling** draws each $z$ independently and
#   uniformly. Its error decreases as $N^{-1/2}$, independent of the
#   dimension, but random points form clusters and leave gaps.
# - **Latin hypercube sampling** [@mckay1979] splits each axis into $N$
#   equal strata and places exactly one point in each stratum of each
#   axis. Every one-dimensional projection is then evenly covered, which
#   removes most of the error for outputs that are close to additive.
# - **Quasi-random (low-discrepancy) sequences**, such as the Sobol
#   sequence [@sobol1967], are deterministic sequences built to fill the
#   cube evenly in all dimensions at once. For smooth integrands their
#   error decreases almost as $N^{-1}$. They work best when $N$ is a power
#   of two, and *scrambling* randomises them so that the error can be
#   estimated from repetitions.
#
# `scipy.stats.qmc` provides the latter two (@fig-designs).

# %%
# | label: fig-designs
# | fig-cap: "128 points in the unit square from three designs. Random sampling leaves visible gaps and clusters. A Latin hypercube covers every row and column of the $128 \\times 128$ grid exactly once, but can still cluster in two dimensions. The scrambled Sobol sequence is evenly spread in both."
from scipy.stats import qmc

rng = np.random.default_rng(1)
designs = {
    "random": rng.random((128, 2)),
    "Latin hypercube": qmc.LatinHypercube(d=2, seed=1).random(128),
    "Sobol sequence": qmc.Sobol(d=2, seed=1).random(128),
}
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)
for ax, (name, points) in zip(axs, designs.items(), strict=True):
    ax.scatter(*points.T, s=6, color="C0")
    ax.set(title=name, xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="$z_1$")
axs[0].set_ylabel("$z_2$")
plt.show()

# %% [markdown]
# To see the effect on an estimate, we compute the mean of $S^*$ over the
# four-dimensional box with each design and compare with a reference value
# from $2^{20}$ Sobol points (@fig-design-error). The output is cheap here,
# so we can afford 30 repetitions per sample size.

# %%
# | label: fig-design-error
# | fig-cap: "Root-mean-square error of the estimated mean of $S^*$ over the log-uniform box, against the number of samples $N$ (30 repetitions each). Random sampling converges as $N^{-1/2}$ (dotted). The Latin hypercube has the same rate with a smaller constant. The scrambled Sobol sequence converges faster, close to $N^{-1}$."
reference_mean = g_log(qmc.Sobol(d=4, seed=0).random_base2(20)).mean()
samplers = {
    "random": lambda n, seed: np.random.default_rng(seed).random((n, 4)),
    "Latin hypercube": lambda n, seed: qmc.LatinHypercube(d=4, seed=seed).random(n),
    "Sobol sequence": lambda n, seed: qmc.Sobol(d=4, seed=seed).random(n),
}
sizes = 2 ** np.arange(4, 15)
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, sample in samplers.items():
    rmse = [
        np.sqrt(
            np.mean(
                [
                    (g_log(sample(n, seed)).mean() - reference_mean) ** 2
                    for seed in range(30)
                ]
            )
        )
        for n in sizes
    ]
    ax.loglog(sizes, rmse, marker="o", ms=3, label=name)
ax.loglog(sizes, 0.5 * sizes**-0.5, color="0.5", ls=":", lw=1)
ax.set(xlabel="samples $N$", ylabel="RMS error of the mean")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The gain from quasi-random sequences shrinks as the dimension grows and
# as the output becomes less smooth (a model that sometimes fails or jumps
# between steady states is not smooth), but it is rarely a loss. Both
# methods in MxlPy use them.
#
# ## Morris screening {#sec-morris}
#
# The cheapest global method generalises the finite differences of
# @sec-fd. Instead of a tiny step at one point, the *elementary effect*
# of parameter $i$ is a large step $\Delta$ at a random point $z$ of the
# unit cube [@morris1991]:
#
# $$
# \mathrm{EE}_i(z) = \frac{g(z + \Delta e_i) - g(z)}{\Delta}.
# $$ {#eq-elementary-effect}
#
# The points lie on a grid of $\ell$ levels per axis, $z_i \in \{0,
# 1/(\ell - 1), \dots, 1\}$, with $\Delta = \ell / (2(\ell - 1))$; for the
# default $\ell = 4$ that is $\Delta = 2/3$, two thirds of each range. To
# save evaluations, the steps are chained into *trajectories*: start at a
# random grid point and move one parameter at a time, in random order, so
# that $m + 1$ evaluations give one elementary effect per parameter. With
# $r$ trajectories, the method costs $r(m + 1)$ evaluations and yields $r$
# effects per parameter, from which it reports three statistics:
#
# - $\mu_i$, the mean effect. Effects of opposite sign can cancel in it,
#   so it is mainly useful for its sign.
# - $\mu^*_i$, the mean *absolute* effect [@campolongo2007], which measures
#   the overall importance of parameter $i$.
# - $\sigma_i$, the standard deviation of the effects. If $g$ is linear in
#   $p_i$ and $p_i$ doesn't interact with other parameters, every effect is
#   the same and $\sigma_i = 0$. A large $\sigma_i$ flags a nonlinear
#   response or interactions, without saying which.
#
# A direct implementation is short. For $\ell = 4$, a coordinate in the
# lower half of the grid steps up by $\Delta$ and one in the upper half
# steps down, so every step stays in the cube.


# %%
def morris_effects(
    g, m: int, n_trajectories: int, levels: int = 4, seed: int = 0
) -> np.ndarray:
    """Elementary effects, shape (n_trajectories, m), from random trajectories."""
    rng = np.random.default_rng(seed)
    delta = levels / (2 * (levels - 1))
    effects = np.empty((n_trajectories, m))
    for r in range(n_trajectories):
        z = rng.integers(0, levels, m) / (levels - 1)
        points = [z.copy()]
        steps = []
        for i in rng.permutation(m):
            step = delta if z[i] + delta <= 1 else -delta
            z[i] += step
            points.append(z.copy())
            steps.append((i, step))
        y = g(np.array(points))  # one call per trajectory: m + 1 evaluations
        for k, (i, step) in enumerate(steps):
            effects[r, i] = (y[k + 1] - y[k]) / step
    return effects


effects = morris_effects(g_log, m=4, n_trajectories=50)
morris_table = pd.DataFrame(
    {
        "mu": effects.mean(axis=0),
        "mu_star": np.abs(effects).mean(axis=0),
        "sigma": effects.std(axis=0, ddof=1),
    },
    index=NAMES,
)
morris_table.round(3)

# %% [markdown]
# The dummy $k_\mathrm{out}$ has effects of exactly zero. The other three
# all matter, and for all three $\sigma$ exceeds $\mu^*$. $K_m$ enters
# @eq-gsa-steady-state as a factor, so the size of its effect depends on
# the values of $k_\mathrm{in}$ and $v_\mathrm{max}$ (and, on the
# log-uniform box, on $K_m$ itself). $k_\mathrm{in}$ and $v_\mathrm{max}$
# have larger effects of opposite sign and the largest spread, because both
# act through the difference $v_\mathrm{max} - k_\mathrm{in}$, which makes
# $S^*$ steep in one corner of the box (@fig-morris).

# %%
# | label: fig-morris
# | fig-cap: "Morris screening of $S^*$ on the log-uniform box. Left: the 50 elementary effects of each parameter; each dot is one step of one trajectory. Right: $\\mu^*$ against $\\sigma$. Parameters near the origin are unimportant, parameters far to the right are important, and parameters high above the diagonal act nonlinearly or through interactions."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.3), width_ratios=[1.2, 1])
for i in range(len(NAMES)):
    jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(effects))
    ax1.scatter(effects[:, i], i + jitter, s=8, color=f"C{i}")
ax1.axvline(0, color="0.6", lw=0.8)
ax1.set(yticks=range(4), yticklabels=NAMES, xlabel="elementary effect")
ax1.invert_yaxis()
for i, name in enumerate(NAMES):
    ax2.scatter(
        morris_table.loc[name, "mu_star"],
        morris_table.loc[name, "sigma"],
        color=f"C{i}",
    )
    ax2.annotate(
        name,
        (morris_table.loc[name, "mu_star"], morris_table.loc[name, "sigma"]),
        textcoords="offset points",
        xytext=(5, 3),
    )
lim = 1.15 * morris_table[["mu_star", "sigma"]].to_numpy().max()
ax2.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls=":")
ax2.set(xlim=(0, lim), ylim=(0, lim), xlabel=r"$\mu^*$", ylabel=r"$\sigma$")
plt.show()

# %% [markdown]
# Morris is a *screening* method. With a few tens of trajectories it
# separates the parameters that can safely be fixed from those that cannot,
# and that is what it is for. Its statistics have the units of the output
# per unit of the (scaled) range, and they don't say how much of the
# output's variability a parameter explains. For that we need a
# decomposition of the variance.
#
# ## Variance-based sensitivity: Sobol indices {#sec-sobol}
#
# Let the parameters $Z_1, \dots, Z_m$ be independent and uniform on the
# unit cube, and $Y = g(Z)$ with variance $V = \operatorname{Var}(Y)$.
# Every square-integrable $g$ can be split uniquely into a constant, $m$
# functions of one variable, $\binom{m}{2}$ functions of two variables, and
# so on,
#
# $$
# g(z) = g_0 + \sum_i g_i(z_i) + \sum_{i < j} g_{ij}(z_i, z_j) + \dots
# + g_{12 \dots m}(z_1, \dots, z_m),
# $$ {#eq-anova}
#
# such that every term has mean zero in each of its own variables. These
# terms are then mutually orthogonal, and the variance splits in the same
# way [@sobol1993; @sobol2001]:
#
# $$
# V = \sum_i V_i + \sum_{i < j} V_{ij} + \dots + V_{12 \dots m}, \qquad
# V_{i \dots} = \operatorname{Var}\bigl(g_{i \dots}(Z_{i \dots})\bigr).
# $$
#
# The *first-order Sobol index* is the share of the variance that
# parameter $i$ explains on its own, and the *total-order index*
# [@homma1996] the share of every term that contains $i$:
#
# $$
# S_i = \frac{V_i}{V} = \frac{\operatorname{Var}\bigl(\mathbb{E}[Y \mid Z_i]\bigr)}{V},
# \qquad
# S_{T,i} = \frac{\mathbb{E}\bigl[\operatorname{Var}(Y \mid Z_{\sim i})\bigr]}{V}
# = 1 - \frac{\operatorname{Var}\bigl(\mathbb{E}[Y \mid Z_{\sim i}]\bigr)}{V},
# $$ {#eq-sobol-indices}
#
# where $Z_{\sim i}$ denotes all parameters except $Z_i$. The two
# conditional forms explain the names. $S_i$ is the expected reduction of
# the variance if $Z_i$ were known exactly. $S_{T,i}$ is the variance that
# remains, on average, if *everything except* $Z_i$ were known, so
# $S_{T,i} = 0$ means that $Z_i$ can be fixed anywhere in its range
# without changing $Y$. Some consequences:
#
# - $0 \le S_i \le S_{T,i} \le 1$, and the gap $S_{T,i} - S_i$ is the
#   share of the variance due to interactions involving $i$.
# - $\sum_i S_i \le 1$, with equality exactly when $g$ is additive. The
#   difference $1 - \sum_i S_i$ is the total share of interactions.
# - $\sum_i S_{T,i} \ge 1$, because an interaction between $i$ and $j$ is
#   counted in both total indices.
#
# The *Ishigami function* [@ishigami1990] is the standard test case,
# because its indices are known in closed form:
#
# $$
# g(x) = \sin x_1 + a \sin^2 x_2 + b \, x_3^4 \sin x_1, \qquad
# x_i \sim \mathcal{U}(-\pi, \pi).
# $$ {#eq-ishigami}
#
# It has a first-order term in $x_1$, a first-order term in $x_2$, and an
# interaction between $x_1$ and $x_3$, but no first-order term in $x_3$.
# Integrating the squares gives $V_1 = \tfrac12 (1 + b\pi^4/5)^2$,
# $V_2 = a^2/8$, $V_3 = 0$ and $V_{13} = 8 b^2 \pi^8 / 225$: a parameter
# that is useless on its own ($S_3 = 0$) but not negligible ($S_{T,3} > 0$).
# This is exactly the case that the "first-order" view of a one-at-a-time
# scan misses.

# %%
A_ISH, B_ISH = 7.0, 0.1


def ishigami(z: np.ndarray) -> np.ndarray:
    x = np.pi * (2 * np.asarray(z) - 1)
    return (
        np.sin(x[:, 0])
        + A_ISH * np.sin(x[:, 1]) ** 2
        + B_ISH * x[:, 2] ** 4 * np.sin(x[:, 0])
    )


v1 = 0.5 * (1 + B_ISH * np.pi**4 / 5) ** 2
v2 = A_ISH**2 / 8
v13 = 8 * B_ISH**2 * np.pi**8 / 225
v_total = v1 + v2 + v13
ishigami_exact = pd.DataFrame(
    {
        "S1": [v1 / v_total, v2 / v_total, 0.0],
        "ST": [(v1 + v13) / v_total, v2 / v_total, v13 / v_total],
    },
    index=["x1", "x2", "x3"],
)
ishigami_exact.round(3)

# %% [markdown]
# ## Estimating Sobol indices {#sec-saltelli}
#
# The conditional variances in @eq-sobol-indices are nested integrals: an
# outer one over $Z_i$ and an inner one over everything else. Evaluated
# naively, that costs $N^2$ model runs per index. The standard design
# [@saltelli2010] needs only $N(m + 2)$ runs for all first- and
# total-order indices together. It draws two independent $N \times m$
# sample matrices $A$ and $B$, and builds $m$ more by mixing them:
# $A_B^{(i)}$ is $A$ with column $i$ taken from $B$. Then $A$ and
# $A_B^{(i)}$ share every parameter except $Z_i$, while $B$ and $A_B^{(i)}$
# share *only* $Z_i$. Products and differences of the corresponding outputs
# estimate the two conditional variances:
#
# $$
# V_i \approx \frac{1}{N} \sum_{k=1}^N g(B)_k
# \Bigl(g\bigl(A_B^{(i)}\bigr)_k - g(A)_k\Bigr),
# \qquad
# V S_{T,i} \approx \frac{1}{2N} \sum_{k=1}^N
# \Bigl(g(A)_k - g\bigl(A_B^{(i)}\bigr)_k\Bigr)^2 .
# $$ {#eq-saltelli}
#
# The total-order estimator is due to @jansen1999. It is a mean of squares
# and therefore never negative. The first-order estimator is a difference
# and can come out slightly negative for unimportant parameters, which is
# just sampling noise around zero. Taking $A$ and $B$ as the two halves of
# one $2m$-dimensional Sobol sequence gives the quasi-random version.


# %%
def sobol_indices(g, m: int, log2_n: int, seed: int = 0) -> pd.DataFrame:
    """First- and total-order Sobol indices with N (m + 2) evaluations of g."""
    ab = qmc.Sobol(d=2 * m, seed=seed).random_base2(log2_n)
    a, b = ab[:, :m], ab[:, m:]
    y_a, y_b = g(a), g(b)
    variance = np.var(np.concatenate([y_a, y_b]))
    s1, st = np.empty(m), np.empty(m)
    for i in range(m):
        a_b = a.copy()
        a_b[:, i] = b[:, i]
        y_ab = g(a_b)
        s1[i] = np.mean(y_b * (y_ab - y_a)) / variance
        st[i] = 0.5 * np.mean((y_a - y_ab) ** 2) / variance
    return pd.DataFrame({"S1": s1, "ST": st})


est = sobol_indices(ishigami, m=3, log2_n=12).set_axis(ishigami_exact.index)
assert np.abs(est - ishigami_exact).to_numpy().max() < 0.02
est.round(3)

# %% [markdown]
# With $N = 4096$, that is $5 \cdot 4096 = 20\,480$ evaluations, the
# estimates agree with the exact indices to about two decimal places. Since
# the estimators are averages, they converge like the mean in
# @fig-design-error. @fig-sobol-convergence shows that this is slow for
# practical purposes: below a few hundred base samples, the indices
# can be off by $0.1$ or more, and for an expensive model, a reliable
# variance decomposition is far more costly than a Morris screen. Software
# reports confidence intervals, obtained by resampling the $N$ rows
# (bootstrap); they should be checked before reading anything into the
# second decimal.

# %%
# | label: fig-sobol-convergence
# | fig-cap: "Estimated first-order (left) and total-order (right) Sobol indices of the Ishigami function against the base sample size $N$, for 10 scrambled Sobol sequences each (thin lines). Dashed: the exact values. The total cost is $N(m + 2) = 5N$ evaluations."
log2_sizes = np.arange(4, 14)
runs = np.array(
    [
        [sobol_indices(ishigami, 3, n, seed=s).to_numpy() for n in log2_sizes]
        for s in range(10)
    ]
)  # (seed, size, parameter, S1/ST)
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
for col, (ax, index) in enumerate(zip(axs, ("S1", "ST"), strict=True)):
    for i, name in enumerate(ishigami_exact.index):
        ax.plot(2**log2_sizes, runs[:, :, i, col].T, color=f"C{i}", lw=0.6, alpha=0.6)
        ax.axhline(ishigami_exact.loc[name, index], color=f"C{i}", ls="--", lw=1)
        ax.plot([], [], color=f"C{i}", label=name)
    ax.set(xscale="log", xlabel="base samples $N$", title=index)
axs[0].set_ylabel("Sobol index")
axs[0].legend(frameon=False)
plt.show()

# %% [markdown]
# For the pathway, the indices summarise what @fig-gsa-why and the Morris
# screen suggested:

# %%
pathway_sobol = sobol_indices(g_log, m=4, log2_n=14).set_axis(NAMES)
print(f"sum of S1: {pathway_sobol['S1'].sum():.3f}")
pathway_sobol.round(3)

# %% [markdown]
# $k_\mathrm{in}$ and $v_\mathrm{max}$ each explain about $30\,\%$ of the
# variance on their own, $K_m$ about $11\,\%$, and $k_\mathrm{out}$
# nothing. The first-order indices add up to less than three quarters, so
# more than a quarter of the variance comes from interactions. Most of it
# comes from the interaction between $k_\mathrm{in}$ and $v_\mathrm{max}$, whose
# total indices exceed their first-order ones by about $0.24$. The ranking
# agrees with the local coefficients of @eq-gsa-local, but the shares do
# not, which raises the question of when local analysis gives the right
# answer.
#
# ## When local analysis is enough {#sec-local-enough}
#
# If $g$ is linear in the parameters, $g(p) = g(p_0) + \sum_i
# (\partial g / \partial p_i)(p_i - p_{0,i})$, all interaction terms vanish,
# and with independent parameters the variance is a sum of one-parameter
# contributions:
#
# $$
# S_i = S_{T,i} = \frac{(\partial g / \partial p_i)^2
# \operatorname{Var}(p_i)}{\sum_j (\partial g / \partial p_j)^2
# \operatorname{Var}(p_j)} .
# $$ {#eq-linear-sobol}
#
# This is the *delta method* applied to the variance, and it is what a
# local analysis implicitly predicts. For log-uniform parameters,
# linearising in $\ln p_i$ instead gives the same formula with the scaled
# coefficients and $\operatorname{Var}(\ln p_i)$, so with equal factors
# $f$ for all parameters, the local prediction for the pathway is $S_i
# \propto (\partial \ln S^* / \partial \ln p_i)^2$: $16/41 \approx 0.39$
# for $k_\mathrm{in}$ and $v_\mathrm{max}$ and $9/41 \approx 0.22$ for
# $K_m$.
#
# Any smooth $g$ is approximately linear on a small enough box. The
# question is how small. @fig-local-enough repeats the variance
# decomposition for boxes of increasing width. Up to a factor of about
# $1.2$ ($\pm 20\,\%$), the Sobol indices match the local prediction to
# within $0.02$, and first- and total-order indices nearly coincide. At
# $f = 1.8$, the case above, interactions take more than a quarter of the
# variance. Close to $f = 2$, where the box almost reaches the boundary
# $v_\mathrm{max} = k_\mathrm{in}$ of @eq-gsa-steady-state, $S^*$ is
# dominated by a few extreme samples in one corner, interactions approach
# half of the variance, and the local shares no longer describe it. Here
# the ranking survives; with parameters that act in different regions of
# the box, it need not.

# %%
# | label: fig-local-enough
# | fig-cap: "First-order (solid) and total-order (dashed) Sobol indices of $S^*$ on log-uniform boxes $[p_0 / f, f p_0]$, against the factor $f$. Dotted: the local prediction of @eq-linear-sobol from the response coefficients at $p_0$. For narrow boxes, the global indices converge to the local ones. Grey: the interaction share $1 - \\sum_i S_i$."
factors = np.array([1.02, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.85, 1.9, 1.95])
by_factor = [
    sobol_indices(lambda z, f=f: g_log(z, f), m=4, log2_n=14).set_axis(NAMES)
    for f in factors
]
local = np.array([16, 16, 9, 0]) / 41
fig, ax = plt.subplots(figsize=(6, 3.5))
for i, name in enumerate(NAMES[:3]):
    ax.plot(factors, [s.loc[name, "S1"] for s in by_factor], color=f"C{i}", label=name)
    ax.plot(factors, [s.loc[name, "ST"] for s in by_factor], color=f"C{i}", ls="--")
    ax.axhline(local[i], color=f"C{i}", ls=":", lw=1)
ax.plot(
    factors,
    [1 - s["S1"].sum() for s in by_factor],
    color="0.5",
    label="interactions",
)
ax.set(xlabel="range factor $f$", ylabel="Sobol index", ylim=(0, 0.75))
ax.legend(frameon=False, ncols=2)
plt.show()

# %% [markdown]
# Some rules of thumb follow:
#
# - **Narrow ranges.** If the parameters are known to within a few tens of
#   percent, the local sensitivities of @sec-local-sensitivities are cheap,
#   exact derivatives, and @eq-linear-sobol turns them into variance shares.
#   A global analysis adds little.
# - **Wide ranges, or ranges near a qualitative change.** If the ranges
#   span factors of several, or if the box comes close to a boundary where
#   the behaviour changes (a steady state ceasing to exist, a bifurcation
#   as in @sec-saddle-node), the local picture can be wrong in ranking as
#   well as magnitude. Only sampling sees this.
# - **A cheap check.** Morris effects whose $\sigma$ is small compared
#   with $\mu^*$ indicate that the output is close to linear over the box,
#   and that the local ranking can be trusted. Local derivatives averaged
#   over the box, *derivative-based global sensitivity measures*, also
#   bound the total Sobol indices from above [@sobol2009], which turns a
#   handful of gradient evaluations into a safe screen.
#
# ## Global sensitivity analysis in MxlPy {#sec-gsa-mxlpy}
#
# `mxlpy.sensitivity` provides `morris` and `sobol`. Both delegate
# sampling and analysis to SALib [@herman2017], with the Morris trajectory
# design and the Saltelli design with Jansen's total-order estimator from
# the previous sections. Neither knows which output we care about.
# Instead, they take an *output function* that receives the model and a
# `DataFrame` of parameter samples (one column per parameter, one row per
# sample) and returns one number per row. The natural way to write it is
# a scan (@sec-scans-mxlpy), which runs the samples in parallel and turns
# failed simulations into NaN.

# %%
# | warning: false
from mxlpy import Model, fns, scan, sensitivity


def pathway() -> Model:
    return (
        Model()
        .add_parameters({"k_in": 1.0, "vmax": 4.0, "km": 1.0, "k_out": 1.0})
        .add_variables({"S": 0.0, "P": 0.0})
        .add_reaction("v_in", fns.constant, args=["k_in"], stoichiometry={"S": 1})
        .add_reaction(
            "v1",
            fns.michaelis_menten_1s,
            args=["S", "vmax", "km"],
            stoichiometry={"S": -1, "P": 1},
        )
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["P", "k_out"], stoichiometry={"P": -1}
        )
    )


def steady_state_s(model: Model, samples: pd.DataFrame) -> np.ndarray:
    return scan.steady_state(model, to_scan=samples).variables["S"].to_numpy()


BOUNDS = {"k_in": (0.5, 1.5), "vmax": (2.0, 6.0), "km": (0.5, 2.0), "k_out": (0.5, 2.0)}
morris_mxlpy = sensitivity.morris(
    pathway(), output=steady_state_s, param_bounds=BOUNDS, n_trajectories=20, seed=0
)
morris_mxlpy.round(3)

# %% [markdown]
# Here MxlPy simulated each of the $20 \cdot 5 = 100$ samples to steady
# state. The ranking is the one we found by hand, but the numbers differ
# from the table in @sec-morris for a reason worth noting: `param_bounds`
# are sampled *uniformly*, and the box here is a linear one, $k_\mathrm{in}
# \in [0.5, 1.5]$ and so on. The indices are statements about this box. To
# sample a parameter log-uniformly, introduce its logarithm as the
# parameter that is varied and compute the rate constant from it as a
# derived quantity.
#
# `sobol` uses the same output function. Its `n_samples` is the base sample
# size $N$, which must be a power of two, and the cost is $N(m + 2)$
# evaluations, here $1024 \cdot 6 = 6144$ steady states. We compare with
# our estimator from @eq-saltelli on the same linear box, using the closed
# form and $2^{16}$ base samples as the reference:

# %%
# | warning: false
sobol_mxlpy = sensitivity.sobol(
    pathway(), output=steady_state_s, param_bounds=BOUNDS, n_samples=1024, seed=0
)
lower, upper = np.array(list(BOUNDS.values())).T
reference = sobol_indices(
    lambda z: s_star(linear_box(z, lower, upper)), m=4, log2_n=16
).set_axis(NAMES)
comparison = sobol_mxlpy[["S1", "ST", "S1_conf", "ST_conf"]].join(
    reference.add_suffix(" (closed form)")
)
assert (np.abs(sobol_mxlpy["S1"] - reference["S1"]) < 0.1).all()
assert (np.abs(sobol_mxlpy["ST"] - reference["ST"]) < 0.1).all()
comparison.round(3)

# %% [markdown]
# The estimates agree with the reference within their bootstrap confidence
# intervals (`S1_conf`, `ST_conf`), which are still $\pm 0.04$ to
# $\pm 0.1$ after more than six thousand simulations. A few details of the implementation
# matter in practice:
#
# - **Outputs.** Any scalar a scan can produce works: a steady-state
#   concentration or flux, or a summary of a time course from
#   `scan.time_course(...).get_agg_per_run(...)` (a maximum, a final value,
#   or an area under the curve with `np.trapezoid`).
# - **Failures.** A sample whose simulation fails returns NaN. For Morris,
#   only the effects computed from that sample are affected. For Sobol,
#   every estimator in @eq-saltelli uses all rows, so one failure turns
#   every index into NaN, and MxlPy reports it that way rather than
#   silently returning zeros. Boxes that contain regions without a steady
#   state, such as $v_\mathrm{max} < k_\mathrm{in}$ here, therefore need to
#   be avoided or handled in the output function.
# - **Second-order indices.** The Saltelli design can also estimate the
#   pairwise $S_{ij}$ at $N(2m + 2)$ evaluations; MxlPy computes only first-
#   and total-order indices, whose gap already measures the interactions.
# - **Workflow.** Morris first, with a few tens of trajectories, to find
#   the parameters that can be fixed. Sobol afterwards, only for the
#   survivors, because its cost grows with every parameter kept.
#
# ## Summary
#
# - Local sensitivities describe a neighbourhood of one point. When
#   parameters are uncertain over wide ranges, the response can be
#   nonlinear and parameters can interact, and a local ranking can be wrong.
# - Global methods sample the whole box. The box and its distribution
#   (uniform or log-uniform) are part of the question; the answer changes
#   with them.
# - Quasi-random Sobol sequences estimate the required integrals faster
#   than random sampling or Latin hypercubes.
# - Morris screening averages large finite-difference steps over
#   $r(m + 1)$ evaluations. $\mu^*$ ranks importance, $\sigma$ flags
#   nonlinearity and interactions.
# - Sobol indices decompose the output variance. $S_i$ is the share of a
#   parameter on its own, $S_{T,i}$ the share including all interactions;
#   $S_{T,i} \approx 0$ means the parameter can be fixed. The Saltelli
#   design estimates both for all parameters with $N(m + 2)$ evaluations.
# - On narrow ranges, the Sobol indices reduce to the delta-method shares
#   of @eq-linear-sobol, computed from local sensitivities.
#
# **In the MxlPy documentation:** *Global sensitivity analysis* (Morris
# screening, Sobol indices, writing output functions with scans).
