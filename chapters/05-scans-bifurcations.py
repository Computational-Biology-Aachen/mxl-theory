# %% [markdown]
# # Parameter scans and bifurcations {#sec-scans}
#
# @sec-steady-states asked where a model settles for *one* set of
# parameters. This chapter asks how that answer changes when a parameter
# moves. Most of the time it changes smoothly: double an enzyme
# concentration and the steady state shifts a little. But at isolated
# parameter values the change is qualitative. Two steady states merge and
# vanish, and the system jumps to a distant one. Or a stable steady state
# turns unstable and the system starts to oscillate. These points are
# *bifurcations*, and they are where a model is most interesting and where
# numerical methods are most fragile.
#
# The chapter starts with the steady state as a function of the parameters
# and what a scan does with it. It then shows how to follow a branch of
# steady states past the points where a plain scan fails, using a small
# hand-written continuation method. The two generic bifurcations of a single
# parameter, the saddle-node and the Hopf bifurcation, are covered
# conceptually: what they look like, how to recognise them in the
# eigenvalues, and what they do to simulations near them. MxlPy has scans
# but no continuation code, so the last section shows what its scans can and
# cannot reveal about bifurcations, and how to fill the gap.
#
# ## Steady states as functions of parameters {#sec-ss-branch}
#
# For each parameter vector $p$, a steady state solves $f(x^*, p) = 0$
# (@eq-ss). Differentiating this identity gives the implicit function
# theorem of @eq-ift:
#
# $$
# J \, \frac{\partial x^*}{\partial p} = -\frac{\partial f}{\partial p} .
# $$
#
# Its message here is geometric. As long as the Jacobian $J$ is
# non-singular, the equation has a unique solution, so $x^*(p)$ is a smooth
# function of $p$ near any steady state: steady states come in smooth
# *branches*. A branch can only end, split or turn where $J$ becomes
# singular, that is, where an eigenvalue passes through zero. (Conservation
# laws give $J$ zero eigenvalues everywhere. As in @sec-lyapunov, they are
# removed first by working with the reduced system, and the statements
# below apply to that.)
#
# Stability can change along a branch in two ways, because the spectral
# abscissa $\alpha(J)$ (@eq-spectral-abscissa) changes sign either when a
# real eigenvalue crosses zero or when a complex pair crosses the imaginary
# axis. These are the two generic one-parameter bifurcations:
#
# | eigenvalue crossing | $J$ singular? | name | what happens |
# |:--|:--|:--|:--|
# | real, through $0$ | yes | saddle-node (fold) | two steady states merge and vanish |
# | complex pair, through $\pm i\omega$ | no | Hopf | a limit cycle is born |
#
# "Generic" means that these are the only ways it happens for a typical
# model when one parameter varies. Other bifurcations, such as the
# transcritical and the pitchfork, need extra structure (a steady state that
# exists for all parameters, or a symmetry) and are destroyed by small
# perturbations of the model [@kuznetsov2004; @strogatz2018].
#
# ### What a scan computes
#
# A *steady-state scan* evaluates $x^*(p)$ on a grid of parameter values.
# Each point is an independent steady-state problem, so a scan is trivially
# parallel, and each point can use any method from @sec-finding. Two
# design choices matter:
#
# - **Spacing.** Rate constants and concentrations usually matter on a
#   relative scale, so logarithmic grids are the natural default. Near a
#   bifurcation, $x^*(p)$ can change steeply (by @eq-ift, $\partial x^* /
#   \partial p$ grows without bound as $J$ becomes singular), and a uniform
#   grid undersamples exactly the interesting region.
# - **Dimension.** A Cartesian grid with $G$ values per parameter costs
#   $G^m$ steady-state computations for $m$ parameters. Two parameters are
#   affordable; for more, a scan is the wrong tool, and the local
#   sensitivities of @sec-local-sensitivities or the sampling-based global
#   methods of @sec-global-sensitivity take over.
#
# Independence is a strength (parallelism, reproducibility) and a weakness.
# If the model has several steady states, every point answers the question
# of @sec-multistability anew: which steady state does the solver reach from
# *its* starting point? A scan that always starts from the same initial
# conditions reports one stable branch where that branch is reachable from
# there, and silently switches branches elsewhere. It never reports an
# unstable branch.
#
# ## Following a branch: continuation {#sec-continuation}
#
# *Continuation* exploits the smoothness of branches instead. It walks along
# the branch in small steps and uses each solution as the starting point for
# the next. The simplest version, *natural-parameter continuation*,
# increments $p$ and solves $f(x, p + \Delta p) = 0$ with Newton's method
# (@eq-newton), starting from the previous $x^*$, or better from the
# tangent prediction $x^* + (\partial x^* / \partial p) \, \Delta p$ of
# @eq-ift. Because the starting point is close, Newton converges in a few
# iterations, and it follows the branch whether it is stable or not.
#
# The self-activating gene of @eq-autoactivation shows where this breaks
# down. Take the degradation rate $d$ as the parameter. Since $d$ appears
# linearly, the steady states can be written down backwards: for every
# $x^* > 0$,
#
# $$
# d(x^*) = \frac{k_0 + x^{*2} / (1 + x^{*2})}{x^*} ,
# $$ {#eq-autoactivation-branch}
#
# and plotting $x^*$ against $d(x^*)$ draws the complete set of steady
# states, a curve that folds back on itself (@fig-s-curve). Such a closed
# form is a lucky exception, but it gives a ground truth to compare the
# numerical methods against.

# %%
#| label: fig-s-curve
#| fig-cap: "Steady states of the self-activating gene (@eq-autoactivation) with $k_0 = 0.02$ as a function of the degradation rate $d$, drawn from @eq-autoactivation-branch. Solid: stable ($f'(x^*) < 0$); dashed: unstable. The branch turns at two folds (open circles), between which three steady states coexist. Right: the eigenvalue $J = f'(x^*)$ along the branch changes sign exactly at the folds."
import matplotlib.pyplot as plt
import numpy as np

K0 = 0.02


def autoactivation(x: np.ndarray, d: float | np.ndarray) -> np.ndarray:
    return K0 + x**2 / (1 + x**2) - d * x


def autoactivation_dx(x: np.ndarray, d: float | np.ndarray) -> np.ndarray:
    return 2 * x / (1 + x**2) ** 2 - d


def branch_d(x: np.ndarray) -> np.ndarray:
    return (K0 + x**2 / (1 + x**2)) / x


x_branch = np.geomspace(0.03, 6, 2000)
d_branch = branch_d(x_branch)
eig_branch = autoactivation_dx(x_branch, d_branch)
fold_idx = np.flatnonzero(np.diff(np.sign(eig_branch)))
print("folds at d =", d_branch[fold_idx].round(4), "x* =", x_branch[fold_idx].round(4))


def plot_branch(ax: plt.Axes, x: np.ndarray, d: np.ndarray, eig: np.ndarray) -> None:
    for stable, ls in ((True, "-"), (False, "--")):
        mask = (eig < 0) == stable
        ax.plot(np.where(mask, d, np.nan), x, ls=ls, color="C0")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
plot_branch(ax1, x_branch, d_branch, eig_branch)
ax1.plot(d_branch[fold_idx], x_branch[fold_idx], "o", color="C0", mfc="white")
ax1.set(xlabel="degradation rate $d$", ylabel="steady state $x^*$", xlim=(0.15, 0.8))
ax2.plot(d_branch, eig_branch, color="C0")
ax2.axhline(0, color="black", lw=0.8)
ax2.plot(d_branch[fold_idx], [0, 0], "o", color="C0", mfc="white")
ax2.set(xlabel="degradation rate $d$", ylabel=r"eigenvalue $f'(x^*)$", xlim=(0.15, 0.8))
plt.show()

# %% [markdown]
# Natural-parameter continuation that starts on the lower branch at large
# $d$ and decreases $d$ arrives at the left fold. There the branch turns
# back: for $d$ just below the fold, there is no steady state nearby.
# Newton's method either fails or converges to the distant upper branch. In
# both cases the middle, unstable branch is never seen. The same happens in
# a simulated sweep, which is what an experiment does: the system jumps to
# the other stable branch. Sweeping $d$ up and down then traces different
# paths, a *hysteresis* loop, which we construct with MxlPy in
# @sec-scans-mxlpy.
#
# ### Pseudo-arclength continuation {#sec-arclength}
#
# The fix is to stop treating $p$ as special. Collect state and parameter
# in one vector $y = (x, p) \in \mathbb{R}^{n+1}$. Then $f(y) = 0$ is $n$
# equations in $n + 1$ unknowns, and its solution set is a curve in
# $y$-space that has no trouble turning around. At a fold, the curve is
# perfectly regular; only its projection onto the $p$-axis is not.
#
# *Pseudo-arclength continuation* [@keller1977; @allgower2003] parametrises
# the curve by (approximate) arclength. At a point $y_k$ on the curve, the
# unit tangent $t_k$ spans the null space of the $n \times (n + 1)$ matrix
# $[f_x \; f_p]$. One step of length $\Delta s$ then has two parts:
#
# 1. **Predictor:** $\tilde y = y_k + \Delta s \, t_k$.
# 2. **Corrector:** Newton's method on the square system
#
#    $$
#    \begin{pmatrix} f(y) \\ t_k^\top (y - \tilde y) \end{pmatrix} = 0,
#    \qquad \text{Jacobian} \quad
#    \begin{pmatrix} f_x \;\; f_p \\ t_k^\top \end{pmatrix} ,
#    $$ {#eq-arclength}
#
#    which searches for the curve on the hyperplane through $\tilde y$
#    perpendicular to the tangent.
#
# The bordered Jacobian in @eq-arclength stays non-singular at a fold,
# because there $f_x$ loses rank but $f_p$ and the tangent make up for it.
# A fold shows up as a sign change of the $p$-component of the tangent;
# a stability change along the branch shows up in the eigenvalues of $f_x$,
# computed at every point. The tangent itself is found by solving the
# bordered system with the right-hand side $(0, \dots, 0, 1)$, using the
# previous tangent in the last row. That keeps the orientation consistent,
# so the walk never reverses. The whole method fits in a few lines:

# %%
from collections.abc import Callable

type Vector = np.ndarray


def tangent(dfdy: np.ndarray, previous: Vector) -> Vector:
    bordered = np.vstack([dfdy, previous])
    rhs = np.zeros(len(previous))
    rhs[-1] = 1.0
    t = np.linalg.solve(bordered, rhs)
    return t / np.linalg.norm(t)


def pseudo_arclength(
    f: Callable[[Vector], Vector],
    dfdy: Callable[[Vector], np.ndarray],
    y0: Vector,
    direction: Vector,
    step: float,
    n_steps: int,
) -> np.ndarray:
    """Follow the solution curve of f(y) = 0, y = (x, p), from y0."""
    ys, t = [y0], direction / np.linalg.norm(direction)
    for _ in range(n_steps):
        t = tangent(dfdy(ys[-1]), t)
        y_pred = ys[-1] + step * t
        y = y_pred.copy()
        for _ in range(20):  # Newton corrector, @eq-arclength
            residual = np.append(f(y), t @ (y - y_pred))
            if np.linalg.norm(residual) < 1e-12:
                break
            y -= np.linalg.solve(np.vstack([dfdy(y), t]), residual)
        ys.append(y)
    return np.array(ys)


# %% [markdown]
# Nothing in this code knows the dimension of $x$; it works for any model
# whose $f$ and Jacobian are available. Applied to the gene model, with
# $y = (x, d)$, it starts on the lower branch at $d = 0.75$, walks towards
# smaller $d$, and follows the curve around both folds:

# %%
#| label: fig-arclength
#| fig-cap: "Pseudo-arclength continuation of the gene model (dots, every sixth step shown) against the exact branch of @eq-autoactivation-branch (grey). The continuation follows the curve through both folds and along the unstable middle branch. Folds (open circles) are detected as sign changes of the $d$-component of the tangent."
from scipy.optimize import brentq


def gene_f(y: Vector) -> Vector:
    return np.atleast_1d(autoactivation(y[0], y[1]))


def gene_dfdy(y: Vector) -> np.ndarray:
    return np.array([[autoactivation_dx(y[0], y[1]), -y[0]]])


d_start = 0.75
x_start = brentq(autoactivation, 0.0, 1.0, args=(d_start,))
curve = pseudo_arclength(
    gene_f,
    gene_dfdy,
    np.array([x_start, d_start]),
    direction=np.array([0.0, -1.0]),
    step=0.01,
    n_steps=700,
)
curve = curve[curve[:, 1] > 0.15]
d_tangent = np.diff(curve[:, 1])
folds = curve[1:][np.flatnonzero(np.diff(np.sign(d_tangent))) + 1]
print("folds found at d =", folds[:, 1].round(4))

fig, ax = plt.subplots(figsize=(4.5, 3), layout="constrained")
ax.plot(d_branch, x_branch, color="0.7", lw=3)
ax.plot(curve[::6, 1], curve[::6, 0], ".", color="C0", ms=4)
ax.plot(folds[:, 1], folds[:, 0], "o", color="C1", mfc="white", ms=8)
ax.set(xlabel="degradation rate $d$", ylabel="steady state $x^*$", xlim=(0.15, 0.8))
plt.show()

# %% [markdown]
# Production continuation software adds what this sketch lacks: adaptive
# step length, locating folds and Hopf points precisely (by adding the
# bifurcation condition as an extra equation and solving for it),
# switching onto branches that emanate from bifurcation points, continuing
# limit cycles as well as steady states, and following bifurcation points in
# two parameters. AUTO [@doedel1981] and MATCONT [@dhooge2003] are the
# classic packages.
#
# ## The saddle-node bifurcation {#sec-saddle-node}
#
# At each fold of @fig-s-curve, a stable and an unstable steady state
# approach each other, merge, and disappear. Near such a point, every model
# looks like the *normal form*
#
# $$
# \dot u = \mu - u^2 ,
# $$ {#eq-saddle-node}
#
# where $u$ measures the distance from the fold along the critical
# eigenvector and $\mu$ the distance of the parameter from its critical
# value [@strogatz2018]. For $\mu > 0$ there are two steady states
# $u^* = \pm \sqrt{\mu}$, with eigenvalues $\mp 2\sqrt{\mu}$: the upper one
# stable, the lower one unstable. At $\mu = 0$ they merge into a
# non-hyperbolic state with eigenvalue zero. For $\mu < 0$ there is none,
# and $u$ runs off to wherever the full nonlinear model sends it. The
# conditions for this to happen (beyond the zero eigenvalue) are that $f$
# depends on the parameter in the critical direction and is curved there,
# which is what "generic" demands; the quadratic term determines on which
# side of the fold the steady states live.
#
# Two consequences matter in practice.
#
# **Bistability and hysteresis.** A branch that folds twice, as in
# @fig-s-curve, has a range of parameters with two stable states separated
# by an unstable one, the threshold of @fig-bistable. Which state the system
# is in depends on its history. Such switches are how cells make
# irreversible decisions; for $d$ decreasing past the left fold the gene
# turns on, and it stays on until $d$ exceeds the right fold.
#
# **Critical slowing down.** The stable eigenvalue $-2\sqrt{\mu}$ goes to
# zero at the fold, so the time to return after a perturbation diverges
# like $1/\sqrt{\mu}$. By @eq-time-to-ss, simulating to steady state becomes
# arbitrarily slow, and a convergence criterion based on the change over a
# fixed time window (@sec-ss-mxlpy) can stop while the state is still far
# from $x^*$. The same slowing is measurable in experiments and has been
# proposed as an early-warning signal for approaching tipping points
# [@scheffer2009]. @fig-slowing shows the relaxation time along both stable
# branches of the gene model.

# %%
#| label: fig-slowing
#| fig-cap: "Critical slowing down. The relaxation time $1 / |f'(x^*)|$ of both stable branches of the gene model diverges at the folds (dotted lines), where the respective branch ends."
fig, ax = plt.subplots(figsize=(4.5, 3), layout="constrained")
low = (eig_branch < 0) & (x_branch < x_branch[fold_idx[0]])
high = (eig_branch < 0) & (x_branch > x_branch[fold_idx[1]])
ax.semilogy(d_branch[low], -1 / eig_branch[low], label="lower branch")
ax.semilogy(d_branch[high], -1 / eig_branch[high], label="upper branch")
for d_fold in d_branch[fold_idx]:
    ax.axvline(d_fold, color="black", ls=":", lw=1)
ax.set(xlabel="degradation rate $d$", ylabel="relaxation time", xlim=(0.15, 0.8))
ax.legend()
plt.show()

# %% [markdown]
# ## The Hopf bifurcation {#sec-hopf}
#
# In Sel'kov's glycolysis model (@eq-selkov), the steady state never folds:
# it exists and is unique for every $b$. Yet its stability changes, because
# the trace $\tau$ of @eq-selkov-trace-det changes sign while the
# determinant stays positive. A complex pair $\sigma(b) \pm i \omega(b)$
# crosses the imaginary axis with non-zero speed, which is a *Hopf
# bifurcation*. Setting $\tau = 0$ gives the critical values
#
# $$
# b_\mathrm{H}^2 = \frac{1 - 2a \pm \sqrt{1 - 8a}}{2} ,
# $$ {#eq-selkov-hopf}
#
# so for $a < 1/8$ there are two Hopf points, and the steady state is
# unstable between them. Since $J$ stays non-singular at a Hopf point, the
# steady-state branch itself passes through smoothly. Nothing in $x^*(b)$
# betrays the bifurcation, only its eigenvalues do.

# %%
#| label: fig-hopf-eigs
#| fig-cap: "Eigenvalues of Sel'kov's model with $a = 0.08$ along its steady-state branch. Left: the real part of the complex pair crosses zero at the two Hopf points of @eq-selkov-hopf (dotted). Right: the same eigenvalues in the complex plane, coloured by $b$; they cross the imaginary axis at $\\pm i \\omega_\\mathrm{H}$."
A_SELKOV = 0.08


def selkov_jacobian(a: float, b: float) -> np.ndarray:
    x, y = b, b / (a + b**2)
    return np.array([[-1 + 2 * x * y, a + x**2], [-2 * x * y, -(a + x**2)]])


def selkov_hopf_points(a: float) -> np.ndarray:
    root = np.sqrt(1 - 8 * a)
    return np.sqrt(np.array([1 - 2 * a - root, 1 - 2 * a + root]) / 2)


b_hopf = selkov_hopf_points(A_SELKOV)
b_values = np.linspace(0.1, 1.4, 400)
eigs = np.array([np.linalg.eigvals(selkov_jacobian(A_SELKOV, b)) for b in b_values])
omega_hopf = [
    np.abs(np.linalg.eigvals(selkov_jacobian(A_SELKOV, b)).imag).max() for b in b_hopf
]
print("Hopf points b_H =", b_hopf.round(4), "omega_H =", np.round(omega_hopf, 4))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
ax1.plot(b_values, eigs.real.max(axis=1))
ax1.axhline(0, color="black", lw=0.8)
for b in b_hopf:
    ax1.axvline(b, color="black", ls=":", lw=1)
ax1.set(xlabel="$b$", ylabel=r"spectral abscissa $\alpha(J)$")
for k in range(2):
    points = ax2.scatter(eigs[:, k].real, eigs[:, k].imag, c=b_values, s=3)
fig.colorbar(points, ax=ax2, label="$b$")
ax2.axvline(0, color="black", lw=0.8)
ax2.set(xlabel=r"Re $\lambda$", ylabel=r"Im $\lambda$", xlim=(-1, 0.4))
plt.show()

# %% [markdown]
# What happens to the dynamics depends on the nonlinear terms, which the
# eigenvalues do not see. The normal form, in polar coordinates around the
# steady state, is
#
# $$
# \dot r = \mu r + \ell_1 r^3 , \qquad \dot \theta = \omega ,
# $$ {#eq-hopf}
#
# with the bifurcation parameter $\mu$ (the real part of the eigenvalues)
# and the *first Lyapunov coefficient* $\ell_1$ [@kuznetsov2004].
#
# - **Supercritical** ($\ell_1 < 0$): for $\mu > 0$, a stable limit cycle of
#   radius $r = \sqrt{-\mu / \ell_1}$ surrounds the unstable steady state.
#   Oscillations start with zero amplitude, which grows like the square root
#   of the distance from the bifurcation, at a period close to
#   $2\pi / \omega_\mathrm{H}$. The transition is gradual and reversible.
# - **Subcritical** ($\ell_1 > 0$): an *unstable* cycle exists on the side
#   where the steady state is still stable, and shrinks onto it at the
#   bifurcation. Beyond it, trajectories leave for something far away,
#   often a large-amplitude cycle, and coming back shows hysteresis, as at
#   a fold.
#
# Computing $\ell_1$ requires third derivatives of $f$ at the bifurcation
# point. Continuation packages do it; here we tell the two cases apart from
# simulations in @sec-scans-mxlpy. Critical slowing down appears at a Hopf
# point too, since $|\sigma| \to 0$: on the stable side, damped
# oscillations decay ever more slowly as the bifurcation approaches.
#
# ### Two parameters {#sec-two-parameters}
#
# A bifurcation of one parameter becomes a curve when a second parameter
# varies. For Sel'kov's model, solving $\tau = 0$ for $a$ instead of $b$
# gives the Hopf curve in the $(a, b)$ plane explicitly,
#
# $$
# a_\mathrm{H}(b) = \frac{\sqrt{1 + 8 b^2} - (1 + 2 b^2)}{2} ,
# $$ {#eq-selkov-hopf-curve}
#
# which bounds the region of oscillations. Such two-parameter diagrams are
# the natural summary of a model's qualitative behaviour. Bifurcation curves
# also meet at points of higher codimension, such as the *cusp*, where two
# fold curves meet and the bistable region closes, or the *Bogdanov–Takens*
# point, where a fold and a Hopf curve meet [@kuznetsov2004]. A
# two-parameter steady-state scan samples the same plane, and in
# @sec-scans-mxlpy we check it against @eq-selkov-hopf-curve.
#
# ## Scans and bifurcations in MxlPy {#sec-scans-mxlpy}
#
# **Steady-state scans.** `scan.steady_state` takes a model and a
# `pandas.DataFrame` whose columns are parameter (or initial-value) names
# and whose rows are the points to evaluate; `mxlpy.cartesian_product`
# builds the grid of @sec-ss-branch. For every row, MxlPy copies the model,
# sets the values, and hands it to a *runner* (`mxlpy.runners`), which
# decides how the steady state is computed. For kinetic models the default
# `KineticRunner` calls `simulate_to_steady_state` (@sec-ss-mxlpy), with
# the runner's `integrator`, `tolerance` and `oscillation_detector`. Rows
# run in parallel processes by default, and a failing row (no steady state
# within the time limit, a detected oscillation, an integrator error)
# becomes a row of NaNs instead of an exception. For a
# `SteadyStateModelBuilder` the runner evaluates the closed form instead.
#
# Every row starts from the same initial conditions, which can be set with
# `y0`. For the gene model this makes the result depend on that choice, as
# @sec-ss-branch predicted:

# %%
#| warning: false
import pandas as pd
from mxlpy import Model, Simulator, fns, mca, scan


def hill_activation(x: float) -> float:
    return x**2 / (1 + x**2)


def gene() -> Model:
    return (
        Model()
        .add_parameters({"k0": K0, "d": 0.4})
        .add_variables({"x": 0.0})
        .add_reaction("v_basal", fns.constant, args=["k0"], stoichiometry={"x": 1})
        .add_reaction("v_auto", hill_activation, args=["x"], stoichiometry={"x": 1})
        .add_reaction(
            "v_deg", fns.mass_action_1s, args=["x", "d"], stoichiometry={"x": -1}
        )
    )


to_scan = pd.DataFrame({"d": np.linspace(0.2, 0.7, 26)})
scans = {
    x0: scan.steady_state(gene(), to_scan=to_scan, y0={"x": x0}).variables["x"]
    for x0 in (0.0, 0.6)
}

# %% [markdown]
# **Hysteresis by hand.** Natural-parameter continuation needs each point to
# start from the previous result, which the independent rows of a scan
# cannot do. A sequential loop over `Simulator` can, by passing the
# steady state of one step as the initial value of the next. This is the
# one case where a loop is right and a scan is wrong: the loop *is* the
# experiment of slowly changing a parameter. Simulating to steady state
# keeps it on a stable branch, so at a fold it jumps, just like the real
# system would. For each steady state we also ask `mca.steady_state_stability`
# for its eigenvalues.


# %%
def sweep(d_values: np.ndarray, x0: float) -> pd.DataFrame:
    model, y0, rows = gene(), {"x": x0}, []
    for d in d_values:
        model.update_parameter("d", d)
        y0 = (
            Simulator(model, y0=y0)
            .simulate_to_steady_state(tolerance=1e-8)
            .get_result()
            .unwrap_or_err()
            .get_new_y0()
        )
        stability = mca.steady_state_stability(model, y0)
        rows.append({"d": d, "x": y0["x"], "alpha": stability.spectral_abscissa})
    return pd.DataFrame(rows).set_index("d")


sweep_up = sweep(to_scan["d"].to_numpy(), x0=3.0)
sweep_down = sweep(to_scan["d"].to_numpy()[::-1], x0=0.0)
alpha_max = max(sweep_up["alpha"].max(), sweep_down["alpha"].max())
print(f"largest spectral abscissa on both sweeps: {alpha_max:.4f}")

# %%
#| label: fig-hysteresis
#| fig-cap: "Left: `scan.steady_state` of the gene model from two initial values $x_0$. Each scan shows a single stable steady state per $d$. The scan from $x_0 = 0$ switches branches at the left fold, the one from $x_0 = 0.6$ at $d \\approx 0.47$, where the unstable branch passes through $x = 0.6$ and the starting point changes basin. Right: sequential sweeps up (from the high state) and down (from the low state) follow their branch to its fold and then jump, tracing a hysteresis loop. Grey: all steady states from @eq-autoactivation-branch."
fig, axs = plt.subplots(1, 2, figsize=(7, 3), layout="constrained", sharey=True)
for (x0, res), marker in zip(scans.items(), ("o", "s"), strict=True):
    res.plot(ax=axs[0], ls="", marker=marker, ms=4, label=f"scan, $x_0 = {x0}$")
sweep_up["x"].plot(ax=axs[1], marker=">", ms=4, label="$d$ increasing")
sweep_down["x"].plot(ax=axs[1], marker="<", ms=4, label="$d$ decreasing")
for ax in axs:
    ax.plot(d_branch, x_branch, color="0.8", lw=3, zorder=0)
    ax.set(xlabel="degradation rate $d$", xlim=(0.15, 0.75), ylim=(0, 5))
    ax.legend(fontsize=8)
axs[0].set(ylabel="steady state $x^*$")
plt.show()

# %% [markdown]
# Neither approach finds the unstable middle branch; that needs a root
# finder or the continuation of @sec-arclength. Each scan on its own looks
# like a single curve with a jump, and nothing in its output warns that a
# second stable state coexists over a large range of $d$. Worse, the jump of
# the scan from $x_0 = 0.6$ sits at no bifurcation at all; it only reflects
# the choice of $x_0$. Scanning from several initial conditions, as here, is the
# cheap check for multistability.
#
# **Oscillations in scans.** In the window between the Hopf points of
# Sel'kov's model there is no stable steady state, and the default runner
# would integrate until its time limit ($10^5$ time units) before giving
# up, which takes seconds per row. With an oscillation detector in the
# runner (@sec-ss-mxlpy), the scan stops after the first segment that looks
# oscillatory and returns NaNs for these rows. A two-parameter scan then
# maps the oscillatory region of @sec-two-parameters. We run it twice: with
# `detect_oscillations`, whose autocorrelation threshold is 0.3, and with a
# stricter threshold of 0.8:

# %%
#| warning: false
from mxlpy import cartesian_product
from mxlpy.integrators import detect_oscillations
from mxlpy.integrators.utils import DetectOscillations
from mxlpy.runners import KineticRunner


def pfk(x: float, y: float, a: float) -> float:
    return a * y + x**2 * y


def selkov() -> Model:
    return (
        Model()
        .add_parameters({"a": A_SELKOV, "b": 0.6, "k_out": 1.0})
        .add_variables({"x": 0.5, "y": 0.5})
        .add_reaction("v_in", fns.constant, args=["b"], stoichiometry={"y": 1})
        .add_reaction(
            "v_pfk", pfk, args=["x", "y", "a"], stoichiometry={"y": -1, "x": 1}
        )
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["x", "k_out"], stoichiometry={"x": -1}
        )
    )


grid = cartesian_product(
    {"a": np.linspace(0.005, 0.135, 14), "b": np.linspace(0.1, 1.2, 23)}
)
detectors = {
    "threshold 0.3 (default)": detect_oscillations,
    "threshold 0.8": DetectOscillations(autocorr_threshold=0.8),
}
ss_scans = {
    name: scan.steady_state(
        selkov(), to_scan=grid, runner=KineticRunner(oscillation_detector=detector)
    ).variables["x"]
    for name, detector in detectors.items()
}
unstable = grid.apply(
    lambda row: np.linalg.eigvals(selkov_jacobian(row["a"], row["b"])).real.max() > 0,
    axis=1,
).to_numpy()
for name, x_ss in ss_scans.items():
    failed = x_ss.isna().to_numpy()
    print(
        f"{name}: {failed.sum()} of {len(grid)} without steady state, "
        f"{(failed & ~unstable).sum()} of them stable by their eigenvalues"
    )

# %%
#| label: fig-selkov-2d
#| fig-cap: "Two-parameter steady-state scans of Sel'kov's model with two oscillation detectors. Coloured cells: the steady-state value of $x$; white cells: no steady state returned (oscillation detected). Black: the Hopf curve of @eq-selkov-hopf-curve; oscillations exist only below it. With the default threshold, the white region extends far into the stable region, where weakly damped oscillations are mistaken for sustained ones."
fig, axs = plt.subplots(1, 2, figsize=(7, 3), layout="constrained", sharey=True)
b_fine = np.linspace(0.1, 1.2, 400)
a_hopf = (np.sqrt(1 + 8 * b_fine**2) - (1 + 2 * b_fine**2)) / 2
for ax, (name, x_ss) in zip(axs, ss_scans.items(), strict=True):
    x_grid = x_ss.unstack("b")
    mesh = ax.pcolormesh(
        x_grid.columns, x_grid.index, x_grid.to_numpy(), shading="nearest", vmax=1.2
    )
    ax.plot(b_fine, np.where(a_hopf > 0, a_hopf, np.nan), color="black")
    ax.set(xlabel="$b$", title=name)
    ax.title.set_fontsize(9)
axs[0].set(ylabel="$a$")
fig.colorbar(mesh, ax=axs, label="steady state $x^*$")
plt.show()

# %% [markdown]
# The default detector reports oscillations at many parameter values where
# the steady state is stable. It inspects one segment of 100 time units,
# and near the Hopf curve the damping rate $|\sigma|$ is small (critical
# slowing down again), so a damped oscillation still looks periodic within
# that window. A stricter threshold moves the boundary close to the Hopf
# curve, but any finite threshold misclassifies a band along it, and a
# threshold that is too strict lets real oscillations run until the time
# limit. So the boundary of the NaN region is a property of the detector,
# not of the model. The NaNs also do not say why a row failed: a detected
# oscillation, a steady state too slow to converge and an integrator error
# all look the same. The eigenvalues, which we used above to count the
# false positives, are the reliable criterion wherever a steady state is
# known.
#
# **Time-course scans.** To characterise the oscillations themselves,
# `scan.time_course` simulates every row over the same time points and
# returns results with an `(n, time)` index. The amplitude of the limit
# cycle is the range of $x$ after the transient has died out. Plotting it
# against $b$ answers the question left open in @sec-hopf, whether the
# bifurcations are super- or subcritical:

# %%
#| warning: false
#| label: fig-selkov-amplitude
#| fig-cap: "Amplitude of $x$ (range over $t \\in [300, 400]$) from a time-course scan of Sel'kov's model with $a = 0.08$. Oscillations exist between the Hopf points (dotted) and their amplitude rises continuously from zero at both, the signature of supercritical Hopf bifurcations. Grey: $\\sqrt{\\cdot}$ fit to the points near the lower bifurcation. Just beyond the upper Hopf point, the damped oscillations have not yet died out by $t = 300$ (critical slowing down)."
to_scan = pd.DataFrame({"b": np.linspace(0.2, 1.0, 33)})
tc_scan = scan.time_course(
    selkov(), to_scan=to_scan, time_points=np.linspace(0, 400, 2001)
)
x_tc = tc_scan.variables["x"]
late = x_tc[x_tc.index.get_level_values("time") >= 300]
amplitude = late.groupby(level=0).agg(np.ptp).set_axis(to_scan["b"])

near = (amplitude.index > b_hopf[0]) & (amplitude.index < b_hopf[0] + 0.1)
scale = np.mean(amplitude[near] / np.sqrt(amplitude.index[near] - b_hopf[0]))
b_sqrt = np.linspace(b_hopf[0], b_hopf[0] + 0.15, 100)

fig, ax = plt.subplots(figsize=(4.5, 3), layout="constrained")
ax.plot(b_sqrt, scale * np.sqrt(b_sqrt - b_hopf[0]), color="0.7", lw=3)
amplitude.plot(ax=ax, marker="o", ms=4)
for b in b_hopf:
    ax.axvline(b, color="black", ls=":", lw=1)
ax.set(xlabel="$b$", ylabel="amplitude of $x$")
plt.show()

# %% [markdown]
# A time-course scan is also how to show that a mean or a peak value is
# misleading inside the oscillatory window; `TimeCourseScan.get_agg_per_run`
# aggregates each run, and `mxlplot.lines_mean_std_from_2d_idx` plots the
# spread of time courses across a scan.
#
# **What is missing.** MxlPy has no continuation: no pseudo-arclength
# solver, no detection or location of folds and Hopf points, no
# continuation of limit cycles. Within MxlPy, the closest approximations
# are the ones used in this chapter:
#
# - scans from several initial conditions to detect multistability;
# - sequential sweeps with `Simulator` to map hysteresis loops;
# - `mca.steady_state_stability` along a branch, whose eigenvalues locate
#   folds (a real eigenvalue reaching zero) and Hopf points (a complex pair
#   reaching the imaginary axis) between grid points;
# - an oscillation detector and time-course scans to map and measure
#   oscillatory regions;
# - a hand-written continuation like @sec-arclength, with the model's
#   right-hand side (`Model.get_right_hand_side`) and its symbolic Jacobian
#   (`mxlpy.symbolic.jacobian_fn`). For $f_p$, finite differences of the
#   right-hand side are usually good enough.
#
# For a full bifurcation analysis, export the model (`mxlpy.sbml`) and use
# dedicated software such as AUTO or MATCONT.
#
# ## Summary
#
# - Away from singular Jacobians, steady states form smooth branches
#   $x^*(p)$ (@eq-ift). A scan samples them on a grid, each point
#   independently, which is parallel but blind to the history of the system
#   and to unstable branches.
# - Continuation follows a branch from point to point. Pseudo-arclength
#   continuation (@eq-arclength) treats the parameter as an unknown and
#   passes folds without trouble.
# - At a saddle-node (fold), a real eigenvalue crosses zero and two steady
#   states merge. Two folds make a bistable switch with hysteresis.
# - At a Hopf bifurcation, a complex pair crosses the imaginary axis and a
#   limit cycle appears, with amplitude growing like $\sqrt{\mu}$ if
#   supercritical, or abruptly if subcritical.
# - Near both, relaxation slows down, which makes simulating to steady
#   state slow and its stopping criterion unreliable.
# - MxlPy provides `scan.steady_state`, `scan.time_course` and
#   `scan.protocol`, configured through runners, and stability
#   classification with `mca.steady_state_stability`, but no continuation.
#
# **In the MxlPy documentation:** *Parameter scans* covers steady-state,
# time-course and protocol scans, caching and parallel execution, and
# *Stability analysis* covers phase planes and eigenvalues.
