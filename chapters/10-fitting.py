# %% [markdown]
# # Optimisation for fitting {#sec-fitting}
#
# @sec-likelihoods turned "the model agrees with the data" into a number,
# the negative log-likelihood $\mathcal{L}(p)$, and defined the estimate
# $\hat p$ as its minimiser. This chapter is about actually finding that
# minimiser. For a model of a few ODEs that is rarely a question of raw
# compute; it is a question of using the structure of the problem. The
# objective is a sum of squares, so a good approximation of its curvature
# comes almost for free. Its derivatives come from the sensitivities of
# @sec-local-sensitivities, at a cost that depends on how they are
# computed. Rate constants are positive and span orders of magnitude, which
# argues for a logarithmic parametrisation. And the objective usually has
# more than one local minimum, so a single run of any local method proves
# little.
#
# The chapter first builds the standard methods by hand on the linear
# chain of the previous chapters: gradient-free search, gradient descent,
# quasi-Newton methods, Gauss–Newton and Levenberg–Marquardt. It then
# covers parameter transforms, local minima and multistart, inputs that
# vary in time, and data from several experimental conditions, and closes
# with how MxlPy puts these pieces together.
#
# ## The least-squares objective and its derivatives {#sec-fit-objective}
#
# For Gaussian noise of known size, @eq-gaussian-nll reduces the negative
# log-likelihood to half the sum of squared standardised residuals. Collect
# the residuals $\chi_i(p) = (\hat y_i(p) - y_i) / \sigma_i$ into a vector
# $\chi(p) \in \mathbb{R}^{n_y}$, and call its Jacobian
# $S_\chi = \partial \chi / \partial p \in \mathbb{R}^{n_y \times m}$, the
# *residual Jacobian*. Its rows are the sensitivities of the predictions
# (@eq-sens), each divided by its $\sigma_i$. Up to a constant,
#
# $$
# \mathcal{L}(p) = \frac{1}{2} \chi(p)^\top \chi(p), \qquad
# \nabla \mathcal{L} = S_\chi^\top \chi, \qquad
# \nabla^2 \mathcal{L} = S_\chi^\top S_\chi
# + \sum_{i=1}^{n_y} \chi_i \, \nabla^2 \chi_i .
# $$ {#eq-ls-derivatives}
#
# The gradient is @eq-loss-gradient with the standardised residuals as
# cotangents. The Hessian has two parts. The first, $S_\chi^\top S_\chi$,
# needs only first derivatives, and it is positive semi-definite. The
# second needs the second derivatives of every prediction, but it is
# weighted by the residuals. Near a good fit the $\chi_i$ are noise,
# scattered around zero with either sign, so their contributions largely
# cancel; for a model that is close to linear in $p$ the $\nabla^2 \chi_i$
# are small as well. Dropping the second part is the *Gauss–Newton
# approximation* of the Hessian, and most of what makes least-squares
# fitting efficient rests on it [@seber2003; @nocedal2006].
#
# We fit the chain $x \to y \to \varnothing$ to the data of
# @fig-chain-fit: both species at 24 time points, with $\sigma_x = 0.1$ and
# $\sigma_y = 0.01$. The closed-form solution (@eq-chain-solution) gives
# exact sensitivities as well, so every method below sees exact
# derivatives. All methods work on the logarithms of the rate constants,
# $\theta = \log p$, for reasons given in @sec-fit-transform; by the chain
# rule, $\partial \chi / \partial \theta = S_\chi \operatorname{diag}(p)$.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

T = np.linspace(0.25, 6.0, 24)
P_TRUE = np.array([0.5, 2.0])  # k1, k2
X0 = 2.0
SIGMA = np.array([0.1, 0.01])  # noise of x and y


def chain(p: np.ndarray, t: np.ndarray = T) -> np.ndarray:
    """Closed-form x(t) and y(t) of the chain x -> y -> 0, shape (len(t), 2)."""
    k1, k2 = p
    x = X0 * np.exp(-k1 * t)
    y = X0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    return np.column_stack([x, y])


def chain_sens(p: np.ndarray, t: np.ndarray = T) -> np.ndarray:
    """Exact sensitivities d(x, y)/d(k1, k2), shape (len(t), 2, 2)."""
    k1, k2 = p
    e1, e2, d = np.exp(-k1 * t), np.exp(-k2 * t), k2 - k1
    dx = np.stack([-t * X0 * e1, np.zeros_like(t)], axis=-1)
    dy = np.stack(
        [
            X0 * (k2 / d**2 * (e1 - e2) - k1 / d * t * e1),
            X0 * (-k1 / d**2 * (e1 - e2) + k1 / d * t * e2),
        ],
        axis=-1,
    )
    return np.stack([dx, dy], axis=1)


data = chain(P_TRUE) + SIGMA * np.random.default_rng(3).standard_normal((T.size, 2))


def chi(theta: np.ndarray) -> np.ndarray:
    """Standardised residuals for log rate constants theta."""
    return ((chain(np.exp(theta)) - data) / SIGMA).ravel()


def chi_jac(theta: np.ndarray) -> np.ndarray:
    """Residual Jacobian with respect to theta = log p, shape (n_y, m)."""
    p = np.exp(theta)
    return (chain_sens(p) / SIGMA[None, :, None]).reshape(-1, 2) * p


def loss(theta: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        value = 0.5 * np.sum(chi(theta) ** 2)
    return float(value) if np.isfinite(value) else np.inf


def gradient(theta: np.ndarray) -> np.ndarray:
    return chi_jac(theta).T @ chi(theta)


theta_start = np.log([0.1, 10.0])
h = 1e-6
fd = np.column_stack(
    [(chi(theta_start + h * e) - chi(theta_start - h * e)) / (2 * h) for e in np.eye(2)]
)
print(
    "max |exact - finite-difference Jacobian|:", np.abs(fd - chi_jac(theta_start)).max()
)

# %% [markdown]
# ## Gradient-free methods {#sec-gradient-free}
#
# The simplest methods use only values of $\mathcal{L}$. The *Nelder–Mead
# simplex method* [@nelder1965] keeps $m + 1$ points, a simplex, and
# replaces the worst one by reflecting it through the centroid of the
# others, stretching the step if that helps and shrinking the simplex if it
# doesn't. Powell's method searches along a set of directions in turn.
# Population methods such as *differential evolution* [@storn1997] move a
# whole cloud of points and are meant for global search
# (@sec-multistart).
#
# Gradient-free methods are robust in a narrow sense: they never need a
# derivative, they tolerate an objective that is noisy because the
# integrator's error is not smooth in $p$ (@sec-tolerances), and they don't
# mind kinks. The price is efficiency. Without derivatives, every piece of
# information about the shape of $\mathcal{L}$ has to be gathered by
# evaluating it, and the number of evaluations grows quickly with $m$.
# Nelder–Mead also has no general convergence guarantee; it can stall at a
# point that is not a minimum even for smooth convex functions of two
# variables [@mckinnon1998]. For a handful of parameters it works well,
# and it is a sensible choice for a single parameter, where a simplex is
# just an interval.
#
# ## Gradient-based methods {#sec-gradient-based}
#
# All gradient-based methods iterate $p^{(k+1)} = p^{(k)} + s_k \Delta
# p^{(k)}$, with a search direction $\Delta p^{(k)}$ and a step length
# $s_k$ chosen by a line search that demands sufficient decrease. They
# differ in the direction [@nocedal2006].
#
# - **Gradient descent** takes $\Delta p = -\nabla \mathcal{L}$. It is
#   cheap per step and converges from almost anywhere, but slowly: in a
#   long, narrow valley the gradient points across the valley rather than
#   along it, and the iterates zig-zag. The number of iterations grows with
#   the condition number of the Hessian.
# - **Newton's method** solves $\nabla^2 \mathcal{L} \, \Delta p =
#   -\nabla \mathcal{L}$, which is exact for a quadratic and converges
#   quadratically near a minimum. It needs second derivatives, and away
#   from the minimum the Hessian can be indefinite, so the step need not
#   even go downhill.
# - **Quasi-Newton methods** replace $\nabla^2 \mathcal{L}$ by an
#   approximation $H^{(k)}$ built from the changes of the gradient between
#   iterations. BFGS is the standard update; L-BFGS-B keeps only the last
#   few updates and handles bounds on the parameters [@byrd1995]. They need
#   only gradients, and they converge superlinearly. The first step, before
#   any curvature is known, is a gradient step.
#
# Least squares has a fourth option that uses @eq-ls-derivatives
# directly. Replacing the Hessian in Newton's step by its Gauss–Newton
# approximation gives
#
# $$
# S_\chi^\top S_\chi \, \Delta p^{(k)} = -S_\chi^\top \chi .
# $$ {#eq-gauss-newton}
#
# This is the normal equation of the linear least-squares problem
# $\min \lVert \chi + S_\chi \Delta p \rVert^2$: each *Gauss–Newton* step
# linearises the residuals and solves the linearised fit exactly. It needs
# only the residual Jacobian, no second derivatives, and close to a fit
# with small residuals it converges almost as fast as Newton's method.
# Far from the fit the linearisation can be poor, and the full step can
# overshoot wildly.
#
# The *Levenberg–Marquardt* method [@levenberg1944; @marquardt1963] damps
# the step:
#
# $$
# \left( S_\chi^\top S_\chi + \lambda_\mathrm{LM}
# \operatorname{diag}(S_\chi^\top S_\chi) \right) \Delta p^{(k)}
# = -S_\chi^\top \chi .
# $$ {#eq-levenberg-marquardt}
#
# For $\lambda_\mathrm{LM} \to 0$ this is Gauss–Newton. For large
# $\lambda_\mathrm{LM}$ it is a short step along the negative gradient,
# each component scaled by the curvature in that direction. The damping is
# adapted as the fit proceeds: lowered after a step that reduces
# $\mathcal{L}$, raised (and the step retried) after one that doesn't.
# Marquardt's diagonal scaling makes the method invariant to rescaling
# individual parameters. The damping is equivalent to restricting the step
# to a region in which the linearisation is trusted, which is how robust
# implementations such as MINPACK's actually control it [@more1978].
# SciPy's default for least squares, the trust-region reflective method
# (`trf`), uses the same model and keeps the iterates inside bounds
# [@branch1999].
#
# We start all methods from $k_1 = 0.1$, $k_2 = 10$, far from the optimum
# near $(0.5, 2)$. Gradient descent, Gauss–Newton and Levenberg–Marquardt
# are a few lines each.


# %%
def gradient_descent(theta: np.ndarray, max_iter: int = 2000):
    """Steepest descent with backtracking; steps limited to length 1 in theta."""
    path, n_loss = [theta], 0
    for _ in range(max_iter):
        g = gradient(theta)
        if np.linalg.norm(g) < 1e-6:
            break
        s, current = min(1.0, 1 / np.linalg.norm(g)), loss(theta)
        while loss(theta - s * g) > current - 1e-4 * s * g @ g:
            s /= 2
            n_loss += 1
        theta = theta - s * g
        path.append(theta)
    n = len(path) - 1
    return np.array(path), {"loss": n_loss + n, "derivatives": n}


def gauss_newton(theta: np.ndarray, max_iter: int = 20):
    path = [theta]
    for _ in range(max_iter):
        with np.errstate(all="ignore"):
            step = np.linalg.lstsq(chi_jac(theta), -chi(theta), rcond=None)[0]
        theta = theta + step
        path.append(theta)
        if not np.isfinite(step).all() or np.linalg.norm(step) < 1e-10:
            break
    n = len(path) - 1
    return np.array(path), {"loss": n, "derivatives": n}


def levenberg_marquardt(theta: np.ndarray, lam: float = 1e-2, max_iter: int = 100):
    path, n_loss, n_jac, current = [theta], 1, 0, loss(theta)
    for _ in range(max_iter):
        jac, r = chi_jac(theta), chi(theta)
        jtj, n_jac = jac.T @ jac, n_jac + 1
        while lam < 1e12:  # raise the damping until the step reduces the loss
            step = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj)), -jac.T @ r)
            n_loss += 1
            if (new := loss(theta + step)) < current:
                theta, current, lam = theta + step, new, lam / 3
                break
            lam *= 2
        else:  # no step reduces the loss any more: at the optimum
            break
        path.append(theta)
        if np.linalg.norm(step) < 1e-10:
            break
    return np.array(path), {"loss": n_loss, "derivatives": n_jac}


def scipy_path(method: str, **kwargs):
    path = [theta_start]
    res = minimize(
        loss, theta_start, callback=lambda x: path.append(x), method=method, **kwargs
    )
    return np.array(path), {"loss": res.nfev, "derivatives": res.get("njev", 0)}


paths = {
    "Nelder–Mead": scipy_path("Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10}),
    "gradient descent": gradient_descent(theta_start),
    "L-BFGS-B": scipy_path("L-BFGS-B", jac=gradient, bounds=[(-7, 7)] * 2),
    "Gauss–Newton": gauss_newton(theta_start),
    "Levenberg–Marquardt": levenberg_marquardt(theta_start),
}
pd.DataFrame(
    {
        name: {
            "iterations": len(path) - 1,
            "loss evaluations": counts["loss"],
            "derivative evaluations": counts["derivatives"],
            "final loss": loss(path[-1]),
            "k1": np.exp(path[-1][0]),
            "k2": np.exp(path[-1][1]),
        }
        for name, (path, counts) in paths.items()
    }
).T.round(3)

# %%
# | label: fig-optimiser-paths
# | fig-cap: "Paths of five optimisers on the loss landscape of the chain (contours of $\\log_{10} \\mathcal{L}$), from the start (square) to the optimum (cross). Nelder–Mead walks downhill with its simplex. Gradient descent gets close quickly, then creeps along the narrow valley floor, which takes the remaining two thousand iterations (too small to see here). L-BFGS-B and Levenberg–Marquardt reach the optimum in a few steps. Undamped Gauss–Newton overshoots, leaves the plot and ends on the plateau $k_2 \\to \\infty$, where $y$ vanishes and the loss no longer changes."
k_grid = np.geomspace(0.05, 20, 241)
k1_g, k2_g = np.meshgrid(k_grid, k_grid * 1.0001)  # avoid k1 == k2 exactly
with np.errstate(all="ignore"):
    e1, e2 = np.exp(-k1_g[..., None] * T), np.exp(-k2_g[..., None] * T)
    x_g = X0 * e1
    y_g = X0 * (k1_g / (k2_g - k1_g))[..., None] * (e1 - e2)
    loss_g = 0.5 * (
        np.sum(((x_g - data[:, 0]) / SIGMA[0]) ** 2, axis=-1)
        + np.sum(((y_g - data[:, 1]) / SIGMA[1]) ** 2, axis=-1)
    )

fig, ax = plt.subplots(figsize=(6, 4.6))
cs = ax.contourf(k1_g, k2_g, np.log10(loss_g), levels=25, cmap="Greys_r")
fig.colorbar(cs, ax=ax, label=r"$\log_{10} \mathcal{L}$")
for i, (name, (path, _)) in enumerate(paths.items()):
    k = np.exp(path)
    ax.plot(*k.T, "-", lw=1.2, color=f"C{i}", label=name)
    ax.plot(*k.T, ".", ms=3, color=f"C{i}")
ax.plot(*np.exp(theta_start), "ks", ms=7)
ax.plot(*np.exp(paths["Levenberg–Marquardt"][0][-1]), "wx", ms=10, mew=2)
ax.set(
    xscale="log",
    yscale="log",
    xlim=(k_grid[0], k_grid[-1]),
    ylim=(k_grid[0], k_grid[-1]),
    xlabel="$k_1$",
    ylabel="$k_2$",
)
ax.legend(frameon=True, fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# The table counts evaluations of $\mathcal{L}$ (or of the residual
# vector, which costs the same: one simulation) and of derivatives
# (gradient or residual Jacobian). Two observations carry over to real
# models.
#
# First, curvature information is what makes a method fast. Gradient
# descent reaches the valley quickly but has still not converged after
# 2000 iterations along it, because its direction ignores the curvature.
# L-BFGS-B learns the curvature from successive gradients and needs only
# fifteen evaluations. Levenberg–Marquardt gets it from the residual
# Jacobian at every step, through $S_\chi^\top S_\chi$, and converges in
# nine iterations; its extra loss evaluations are trial steps rejected
# while the damping adapts. Nelder–Mead needs no derivatives, but over a
# hundred evaluations for two parameters.
#
# Second, Gauss–Newton without damping is fragile. From the start, the
# linearised residuals predict a tiny $k_2$, the next linearisation an
# enormous one, and the full steps follow these predictions until the
# iterate lands on a plateau where $y$
# has vanished and the loss no longer depends on $k_2$. The damping of
# Levenberg–Marquardt, which only accepts steps that reduce the loss,
# avoids exactly this. That is why the plain Gauss–Newton iteration is
# rarely used on its own, while Levenberg–Marquardt and trust-region
# variants are the workhorses of ODE fitting.
#
# ## Where the derivatives come from {#sec-fit-derivatives}
#
# For an ODE model, the derivatives in the table are not free.
# @sec-local-sensitivities computed them in three ways, and each fits a
# different optimiser.
#
# - **Finite differences** cost $m$ to $2m$ extra simulations per gradient
#   or Jacobian, and they inherit an error floor from the integrator's
#   tolerances (@sec-fd). An optimiser that sees inaccurate gradients near
#   the optimum stalls or reports failure. They are the fallback for
#   models that can't be differentiated otherwise.
# - **Forward sensitivities** integrate $\dot S = J S + \partial f /
#   \partial p$ alongside the model and give every column of the residual
#   Jacobian at once. That is what Gauss–Newton and Levenberg–Marquardt
#   need: many outputs (all data points), few parameters (@sec-cost).
# - **Adjoints** give the gradient of the scalar loss in one backward
#   solve, independent of $m$. They suit quasi-Newton methods, which only
#   need $\nabla \mathcal{L}$, and pay off once the model has many
#   parameters, such as the neural-network terms of @sec-node-ude.
#
# For steady-state data, the implicit function theorem gives the
# sensitivities from one linear solve per steady state (@sec-ss-sens), so
# derivatives are cheap whichever method is used.
#
# ## Parameter transforms {#sec-fit-transform}
#
# Rate constants are positive, and their plausible values often span
# several orders of magnitude. Both facts argue for fitting the logarithms
# $\theta = \log p$ instead of $p$ [@raue2013]:
#
# - **Positivity for free.** Every real $\theta$ is a valid parameter, so
#   the optimiser cannot step into negative rate constants, where the
#   model may blow up, and methods that ignore bounds (such as MINPACK's
#   Levenberg–Marquardt) become safe.
# - **Relative steps.** A step of $0.1$ in $\theta$ changes the parameter
#   by about $10\,\%$, whatever its magnitude. Tolerances, finite-difference
#   steps and trust regions then mean the same thing for every parameter.
# - **Better-shaped landscapes.** Rates of mass-action and saturating rate
#   laws depend on parameters through products and ratios, which become
#   sums and differences in $\theta$. The loss is often closer to a
#   quadratic in $\theta$, so local models of it hold over larger
#   regions.
#
# By the chain rule, the residual Jacobian in the new coordinates is
#
# $$
# \frac{\partial \chi}{\partial \theta} = S_\chi \operatorname{diag}(p) ,
# $$ {#eq-log-jacobian}
#
# each column multiplied by its parameter value. The transform therefore
# costs nothing extra: the sensitivities are the same, and only their
# scaling changes.
#
# A Michaelis–Menten fit shows the effect. Initial rates are measured at
# twelve substrate concentrations between $0.002$ and $0.5$, with
# $V_\mathrm{max} = 50$ and $K_m = 0.02$ and noise of standard deviation
# 1. We compare the condition number of $S_\chi^\top S_\chi$ at the
# optimum in both coordinates, and fit from 50 starts drawn log-uniformly
# over three decades around the truth, with SciPy's Levenberg–Marquardt
# (`lm`) and trust-region reflective (`trf`) methods.

# %%
S_MM = np.geomspace(0.002, 0.5, 12)
rng = np.random.default_rng(1)
v_obs = 50.0 * S_MM / (0.02 + S_MM) + rng.standard_normal(S_MM.size)


def mm_res(p: np.ndarray) -> np.ndarray:
    return p[0] * S_MM / (p[1] + S_MM) - v_obs  # sigma = 1


def mm_jac(p: np.ndarray) -> np.ndarray:
    return np.column_stack([S_MM / (p[1] + S_MM), -p[0] * S_MM / (p[1] + S_MM) ** 2])


p_mm = least_squares(mm_res, [50.0, 0.02], jac=mm_jac).x
best_cost = 0.5 * np.sum(mm_res(p_mm) ** 2)
coordinates = {
    "linear p": (mm_res, mm_jac, lambda p: p),
    "log p": (
        lambda q: mm_res(np.exp(q)),
        lambda q: mm_jac(np.exp(q)) * np.exp(q),
        np.log,
    ),
}
starts = np.exp(rng.uniform(np.log([1.0, 1e-3]), np.log([1000.0, 1.0]), (50, 2)))
rows = {}
for name, (res_fn, jac_fn, to_coord) in coordinates.items():
    s_opt = jac_fn(to_coord(p_mm))
    rows[name] = {"cond(S^T S)": np.linalg.cond(s_opt.T @ s_opt)}
    for method in ("lm", "trf"):
        fits = []
        for p0 in starts:
            with np.errstate(all="ignore"):
                fits.append(
                    least_squares(res_fn, to_coord(p0), jac=jac_fn, method=method)
                )
        rows[name][f"{method}: optimum found"] = sum(
            abs(f.cost - best_cost) < 1e-6 * best_cost for f in fits
        )
        rows[name][f"{method}: median nfev"] = np.median([f.nfev for f in fits])
pd.DataFrame(rows).T.round(1)

# %% [markdown]
# In linear coordinates, $S_\chi^\top S_\chi$ has a condition number in
# the hundreds of thousands, mostly because $V_\mathrm{max}$ and $K_m$
# differ by three orders of magnitude; in log coordinates it is a few
# tens. MINPACK's `lm` compensates for the scaling with Marquardt's
# diagonal and loses only two starts in linear coordinates. The
# trust-region method,
# which by default measures steps in the raw coordinates, loses several
# starts in linear coordinates (to negative $K_m$, where the rate law has
# a pole) and none in log coordinates.
#
# The transform has a cost as well. A parameter whose true value is zero,
# or whose data only bound it from above, drifts towards $\theta \to
# -\infty$ without ever converging, and a quasi-Newton method can overshoot
# badly on its first step, which is a gradient step scaled in $\theta$.
# Bounds in log space, which are needed anyway to sample start points
# (@sec-multistart), handle both.
#
# ## Local minima and multistart {#sec-multistart}
#
# Every method above is local: it finds *a* minimum, the one whose basin
# of attraction contains the start. Losses of ODE models are rarely
# convex, and they have several typical kinds of spurious minima:
#
# - **Oscillations and phases.** If the model oscillates, a frequency that
#   is off by one period over the measured window fits better than its
#   neighbours, so the loss has a local minimum near every such frequency.
# - **Plateaus.** A parameter that moves the dynamics out of the measured
#   window (a rate so fast that a species has decayed before the first
#   measurement, or so slow that it hasn't moved yet) leaves the loss flat.
#   Optimisers that end up there stop, since the gradient vanishes.
# - **Symmetries and non-identifiability.** Different parameter sets can
#   give identical predictions, which produces several equivalent minima or
#   whole valleys of them. These are a property of model and data, not of
#   the optimiser, and they are the subject of @sec-identifiability.
#
# The damped oscillator $\dot x = -a x - \omega y$, $\dot y = \omega x - a
# y$ with $x(0) = 1$, $y(0) = 0$ shows the first two. Its solution is
# $x(t) = e^{-a t} \cos \omega t$. We measure $x$ at 40 random times in
# $[0, 20]$ with noise $\sigma = 0.05$, for $a = 0.1$ and $\omega = 1.5$.

# %%
T_OSC = np.sort(np.random.default_rng(5).uniform(0, 20, 40))
SIGMA_OSC = 0.05


def oscillator(p: np.ndarray, t: np.ndarray = T_OSC) -> np.ndarray:
    a, omega = p
    return np.exp(-a * t) * np.cos(omega * t)


rng = np.random.default_rng(0)
x_osc = oscillator([0.1, 1.5]) + SIGMA_OSC * rng.standard_normal(T_OSC.size)


def osc_res(theta: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return (oscillator(np.exp(theta)) - x_osc) / SIGMA_OSC


n_starts = 40
osc_starts = rng.uniform(np.log([0.01, 0.1]), np.log([1.0, 10.0]), (n_starts, 2))
osc_fits = sorted(
    (least_squares(osc_res, s, method="lm") for s in osc_starts), key=lambda f: f.cost
)
best = osc_fits[0]
reached = sum(f.cost < best.cost + 0.1 for f in osc_fits)
print(f"best: a = {np.exp(best.x[0]):.3f}, omega = {np.exp(best.x[1]):.3f}")
print(f"{reached} of {n_starts} starts reach the best loss")

# %%
# | label: fig-multistart
# | fig-cap: "Left: loss of the oscillator along $\\omega$ with $a$ at its best value. Besides the global minimum at $\\omega \\approx 1.5$ there are many local minima, one near each frequency that matches some of the oscillations; for large $\\omega$ the loss approaches the plateau of a model that averages out to zero. Right: the *waterfall plot* of 40 Levenberg–Marquardt runs from random starts, final losses sorted. The lowest step, reached by most starts, is the global optimum; the others are local minima and plateaus with large decay rates $a$."
omega_grid = np.linspace(0.05, 6, 1200)
slice_loss = [
    0.5 * np.sum(osc_res(np.log([np.exp(best.x[0]), w])) ** 2) for w in omega_grid
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2), layout="constrained")
ax1.plot(omega_grid, slice_loss, color="C0")
ax1.axvline(np.exp(best.x[1]), color="0.5", ls="--", lw=0.8)
ax1.set(xlabel=r"$\omega$", ylabel=r"$\mathcal{L}$", yscale="log")
ax2.plot(np.arange(1, n_starts + 1), [f.cost for f in osc_fits], "o", ms=4)
ax2.set(
    xlabel="start, sorted by final loss", ylabel=r"final $\mathcal{L}$", yscale="log"
)
plt.show()

# %% [markdown]
# **Multistart** is the standard remedy, and a hard one to beat: run a
# local method from $n_s$ start points spread over the plausible parameter
# region, and keep the best result. Starts are best drawn log-uniformly
# within bounds, with a space-filling design such as Latin hypercube
# sampling (@sec-sampling). The *waterfall plot* of sorted final losses
# [@raue2013] is the diagnostic. A wide lowest step, reached by many
# starts, makes it plausible that the global optimum has been found. If
# only one start reaches the best value, it is likely that some optimum
# has been missed.
#
# The waterfall plot also says how many starts are needed. If a fraction
# $f_\mathrm{hit}$ of the starts lands in the basin of the global optimum,
# the chance that all $n_s$ starts miss it is $(1 - f_\mathrm{hit})^{n_s}$.
# With $f_\mathrm{hit}$ around $0.7$ as here, ten starts are plenty; with
# $f_\mathrm{hit} = 0.05$, sixty starts still miss it with probability
# $5\,\%$.
#
# Global methods such as differential evolution, simulated annealing or
# basin hopping explore the space more systematically, but they need many
# more evaluations and converge slowly once near an optimum.
# Benchmarks on kinetic models of up to several hundred parameters found
# multistart of a gradient-based local method (with exact sensitivities,
# in log space) competitive with or better than purely global methods,
# with hybrids that combine a global search with local refinement doing
# best [@raue2013; @villaverde2019].
#
# ## Time-dependent inputs {#sec-fit-inputs}
#
# Many experiments drive the system with an external signal $u(t)$: a
# ligand added to the medium, a light regime, a drug dose. If the input is
# known and piecewise constant, it is a *protocol*, and the integrator
# simply restarts at every switch (@sec-events). Fitting gets harder when
# the input itself is unknown, or has unknown features such as the time
# or size of a pulse. Then $u$ is described by a parameterised shape (a
# step, a smooth switch, a pulse, a spline through values at fixed
# times), and its parameters are estimated along with the kinetic ones.
#
# One trap concerns the switch times. Take $\dot x = u(t) - k x$ with
# $x(0) = 0$ and a step $u(t) = 1$ for $t \ge t_\mathrm{on}$, else $0$.
# After the switch,
#
# $$
# x(t) = \frac{1 - e^{-k (t - t_\mathrm{on})}}{k}, \qquad
# \frac{\partial x}{\partial t_\mathrm{on}} = -e^{-k (t - t_\mathrm{on})}
# \ne 0 .
# $$ {#eq-switch-time}
#
# But $\partial f / \partial t_\mathrm{on} = \partial u / \partial
# t_\mathrm{on}$ is zero at every $t$ except at the switch itself, where it
# is a delta function. The forward sensitivity equations of
# @sec-forward, integrated without special treatment of the switch, see
# only the zeros and return $\partial x / \partial t_\mathrm{on} = 0$: the
# optimiser is told that the switch time doesn't matter. Finite
# differences fare little better, since moving the switch between solver
# steps changes the solution in an erratic way. The fix is to make the
# input smooth, for instance a logistic switch of finite steepness, whose
# parameter derivative is an ordinary function that the sensitivity
# equations integrate correctly. Splines with fitted values at fixed knots
# avoid the problem altogether, because the knot values enter $u$
# smoothly.
#
# A flexible input also raises a question of identifiability. For any
# $k$, the input $u = \dot x + k x$ reproduces the same $x(t)$ exactly, so
# $k$ and a fully flexible $u$ cannot be estimated together from $x$
# alone. An unknown input needs independent information about the rest of
# the model, and its flexibility (the number of knots) is a model-selection
# question.
#
# ## Several conditions: shared and condition-specific parameters {#sec-fit-conditions}
#
# Data rarely come from a single experiment. A wild type and a mutant, a
# treated and an untreated sample, three cell lines: the same mechanism
# measured in $n_c$ conditions. With independent noise, the likelihoods
# multiply and the losses add,
#
# $$
# \mathcal{L}(p) = \sum_{c=1}^{n_c} \mathcal{L}_c(p_c),
# $$ {#eq-joint-loss}
#
# where $p_c$ are the parameters in condition $c$. A *joint fit* decides
# which parameters are shared ($p_c$ equal for all $c$) and which are
# condition-specific. Sharing is what makes a joint fit informative:
# parameters determined poorly by one condition borrow strength from the
# others. Making too many parameters condition-specific throws that away;
# making too few forces the model to explain a real difference by
# distorting shared parameters.
#
# Which parameters differ is often not known in advance, and trying every
# combination of shared and specific parameters means $2^{m (n_c - 1)}$
# fits. @steiert2016 proposed a single regularised fit instead. Each
# candidate parameter gets a log fold-change $\varphi_c$ per non-reference
# condition, $p_c = p \, e^{\varphi_c}$, and the loss gets an L1 penalty
# $\lambda_\mathrm{reg} \sum |\varphi_c|$. Like the lasso
# [@tibshirani1996], this penalty sets most fold-changes to exactly zero.
# Lowering $\lambda_\mathrm{reg}$ step by step releases them one at a
# time, in the order of how much the data want them, the *regularisation
# path*. Each distinct structure on the path is then refitted without the
# penalty, and a likelihood-ratio test or an information criterion picks
# the most parsimonious one that still fits. In the language of
# @sec-likelihoods, the L1 penalty is the negative log density of a
# Laplace prior on the fold-changes, so the penalised fit is a
# maximum-a-posteriori estimate.
#
# With many conditions, such as patients, single cells or tens of cell
# lines, a different view becomes natural. Instead of a separate value per
# condition, the condition-specific parameters are random draws from a
# population, for example $p_c = \bar p \, e^{\beta_c}$ with random effects
# $\beta_c \sim \mathcal{N}(0, \Omega)$. The quantities of interest are the
# population mean $\bar p$ and the covariance $\Omega$, which describes the
# variability between conditions. This is a *nonlinear mixed-effects*
# model [@lindstrom1990; @pinheiro2000]. Its likelihood integrates over
# the unobserved random effects,
#
# $$
# \operatorname{pr}(y \mid \bar p, \Omega) = \prod_{c=1}^{n_c} \int
# \operatorname{pr}(y_c \mid \bar p \, e^{\beta_c}) \,
# \mathcal{N}(\beta_c; 0, \Omega) \, \mathrm{d}\beta_c ,
# $$ {#eq-mixed-effects}
#
# which has no closed form for ODE models. It is approximated by
# linearising around the conditional modes of the $\beta_c$ (the
# first-order conditional estimation and Laplace methods of
# pharmacometrics) or estimated with stochastic approximation EM
# [@kuhn2005]. Mixed-effects models pay off when the number of conditions
# is large and the variability itself is of interest; for a handful of
# conditions, the fixed-effects treatment above is usual and simpler. A
# Gaussian penalty $\tfrac12 \sum_c \beta_c^\top \Omega^{-1} \beta_c$ with
# fixed $\Omega$, minimised jointly with the loss, is the crudest
# approximation of @eq-mixed-effects: it replaces the integral by the
# integrand's maximum.
#
# ## Fitting in MxlPy {#sec-fitting-mxlpy}
#
# MxlPy's fit functions are built from four exchangeable parts: a
# *minimizer* proposes parameters, a *residual function* simulates the
# model through a *runner* (which holds the integrator and decides how
# derivatives are computed) and compares the result with the data through
# a *loss function* (@sec-likelihoods-mxlpy). The minimizers are:
#
# | Minimizer | Methods | Derivatives used |
# |---|---|---|
# | `LocalScipyMinimizer` | every method of `scipy.optimize.minimize`; Nelder–Mead for one parameter, L-BFGS-B otherwise by default | gradient for gradient methods; the Gauss–Newton Hessian $S_\chi^\top S_\chi$ for methods using a Hessian (`trust-constr`, `trust-exact`, ...) with least-squares losses |
# | `LeastSquaresMinimizer` | `scipy.optimize.least_squares`: `trf` (default), `dogbox`, `lm` | residual vector and residual Jacobian |
# | `LeastSquaresMinimizer(method="lm", backend="native")` | MINPACK's Levenberg–Marquardt, model and sensitivities in compiled code | residual Jacobian from compiled forward sensitivities |
# | `GlobalScipyMinimizer` | basin hopping, differential evolution, SHGO, dual annealing, DIRECT | none |
# | `FixedNMinimizer` | a fixed number of iterations of a gradient method | gradient |
#
# The runner's `derivatives` setting decides where gradients and
# Jacobians come from. With the default `"auto"`, residual Jacobians come
# from forward sensitivities, and loss gradients from adjoints when
# @sec-cost says they are cheaper (always with the `Native` integrator,
# whose discrete adjoint runs in compiled code). Steady-state fits use the
# implicit function theorem. Models that can't be differentiated
# symbolically and fits with a `postprocess_fn` use finite differences of
# whole simulations instead, as do residual Jacobians of protocol fits.
# Non-finite residuals, from
# simulations that fail at extreme parameters, are replaced by a penalty
# larger than any loss seen so far, so line searches backtrack instead of
# aborting.
#
# `transform="log"` (or a mapping per parameter) fits $\log_{10} p$,
# which differs from the $\theta$ above only by a constant factor;
# log-transformed parameters without bounds get the bounds $(10^{-6},
# 10^6)$. We fit the chain to the data from above with several minimizers
# and count the evaluations through a `callback`.

# %%
# | warning: false
import time

from mxlpy import Model, Simulator, fit, fns


def chain_model(k2: str = "k2") -> Model:
    """The chain; renaming k2 lets a condition estimate its own value."""
    return (
        Model()
        .add_parameters({"k1": 0.5, k2: 2.0})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction("v2", fns.mass_action_1s, args=["y", k2], stoichiometry={"y": -1})
    )


data_df = pd.DataFrame(data, index=T, columns=["x", "y"])
noise = pd.Series(SIGMA, index=["x", "y"])


class CountEvaluations:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, event: fit.FitEvent) -> None:
        self.n = max(self.n, event.n_evaluations)


minimizers = {
    "Nelder–Mead": fit.LocalScipyMinimizer(method="Nelder-Mead"),
    "L-BFGS-B": fit.LocalScipyMinimizer(method="L-BFGS-B"),
    "least squares, trf": fit.LeastSquaresMinimizer(),
    "least squares, lm": fit.LeastSquaresMinimizer(method="lm"),
    "least squares, lm, native": fit.LeastSquaresMinimizer(
        method="lm", backend="native"
    ),
}
rows = {}
for name, minimizer in minimizers.items():
    counter, start = CountEvaluations(), time.perf_counter()
    result = fit.time_course(
        chain_model(),
        p0={"k1": 0.1, "k2": 10.0},
        data=data_df,
        loss_fn=fit.GaussianNll(noise),
        minimizer=minimizer,
        transform="log",
        callback=counter,
    ).unwrap_or_err()
    rows[name] = {
        **{k: float(v) for k, v in result.best_pars.items()},
        "loss": result.loss,
        "evaluations": counter.n,
        "time / s": time.perf_counter() - start,
    }
pd.DataFrame(rows).T.round(4)

# %% [markdown]
# All minimizers reach the same optimum, the one found by hand above
# (`GaussianNll` drops the constant of @eq-gaussian-nll, so the loss is
# exactly $\tfrac12 \chi^\top \chi$). The evaluation counts follow the
# pattern of @sec-gradient-based. The native backend runs the whole
# Levenberg–Marquardt loop in compiled code, so Python sees it as a single
# evaluation; its wall time is the honest comparison.
#
# **Multistart.** `fit.group_time_course` (and its steady-state and
# protocol variants) takes a `DataFrame` of start values, one row per
# start, and runs the starts in parallel. `mxlpy.distributions.sample`
# draws them, for example log-uniformly. `get_losses()` gives the
# waterfall, `get_best_fit()` the winner, and failed starts are kept with
# their reasons in `failures`.

# %%
# | warning: false
import contextlib
import io

from mxlpy.distributions import LogUniform, sample

with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
    group = fit.group_time_course(
        chain_model(),
        p0=sample(
            {"k1": LogUniform(0.01, 10.0), "k2": LogUniform(0.01, 10.0)},
            n=8,
            rng=np.random.default_rng(0),
        ),
        data=data_df,
        loss_fn=fit.GaussianNll(noise),
        minimizer=fit.LeastSquaresMinimizer(),
        transform="log",
    )
print("final losses:", group.get_losses().round(3).to_list())
print({k: round(float(v), 4) for k, v in group.get_best_fit().best_pars.items()})

# %% [markdown]
# Every start reaches the same loss: unlike the oscillator, the chain with
# both species measured has a single basin in log space. Larger analyses
# build on the same multistart machinery: `select.run` and
# `select.compare` fit every candidate model from `n_starts` random starts,
# and the fitting lab (`mxlpy.lab`) reports the fraction of starts that
# reach the best objective as a convergence check.
#
# **Time-dependent inputs.** `mxlpy.fns_input` provides smooth input
# shapes (`smooth_step`, `periodic_step`, `bolus`, `multi_step`) and
# splines (`cubic_spline`), used as derived values of `time`, whose
# parameters are ordinary model parameters. `Model.add_spline_input` adds
# a spline with one parameter per knot; with `positive=True` it
# interpolates the logarithms of the knot values, so the input stays
# positive. We estimate an unknown stimulus $u(t)$ of $\dot x = u - k x$
# from measurements of $x$ alone, with $k$ known, as the MxlPy
# documentation does.

# %%
# | warning: false
from mxlpy import fns_input as inp


def true_stimulus(t: float, baseline: float, area: float) -> float:
    return baseline + inp.bolus(t, area, 10.0, 3.0)


def driven_model(stimulus: str = "spline") -> Model:
    model = Model().add_parameters({"k": 0.3}).add_variables({"x": 0.5})
    if stimulus == "spline":
        model.add_spline_input(
            "u", knots=np.linspace(0, 40, 9), initial=0.5, positive=True
        )
    else:
        model.add_parameters({"baseline": 0.2, "area": 5.0})
        model.add_derived("u", true_stimulus, args=["time", "baseline", "area"])
    return model.add_reaction(
        "production", fns.constant, args=["u"], stoichiometry={"x": 1}
    ).add_reaction(
        "degradation", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
    )


t_in = np.linspace(0, 40, 41)
x_in = (
    Simulator(driven_model("true"))
    .simulate_time_course(t_in)
    .get_result()
    .unwrap_or_err()
).variables.loc[t_in, ["x"]]
x_in += np.random.default_rng(0).normal(0, 0.02, x_in.shape)

input_fit = fit.time_course(
    driven_model(),
    p0={f"u_{i}": 0.5 for i in range(9)},
    data=x_in,
    loss_fn=fit.GaussianNll(0.02),
    minimizer=fit.LeastSquaresMinimizer(),
    transform="log",
).unwrap_or_err()
print(f"negative log-likelihood: {input_fit.loss:.1f} for {x_in.size} data points")

# %%
# | label: fig-input-estimation
# | fig-cap: "Estimating an unknown input. Left: the true stimulus (dashed), a pulse on a baseline, and the spline with nine fitted knot values (dots at the knots). Right: data of $x$ and the fitted model. The spline recovers the timing and size of the pulse from $x$ alone, because the degradation constant $k$ is known."
t_fine = np.linspace(0, 40, 401)
fitted_in = (
    Simulator(input_fit.model).simulate_time_course(t_fine).get_result().unwrap_or_err()
).get_combined()
knots = np.linspace(0, 40, 9)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
ax1.plot(
    t_fine, [true_stimulus(t, 0.2, 5.0) for t in t_fine], "k--", lw=1, label="true"
)
fitted_in["u"].plot(ax=ax1, color="C0", label="spline")
ax1.plot(knots, [input_fit.best_pars[f"u_{i}"] for i in range(9)], "o", color="C0")
ax1.set(xlabel="time", ylabel="stimulus $u$")
ax1.legend(frameon=False)
ax2.plot(x_in.index, x_in["x"], "o", ms=3, color="0.3", label="data")
fitted_in["x"].plot(ax=ax2, color="C0", label="fit")
ax2.set(xlabel="time", ylabel="$x$")
ax2.legend(frameon=False)
plt.show()

# %% [markdown]
# The input functions are written to be smooth in their parameters, so
# fits get exact sensitivities through them (@sec-fit-inputs);
# `fns_input.step` exists for known, hard switches, and protocols remain
# the way to impose known piecewise-constant inputs.
#
# **Several conditions.** `fit.joint_time_course` (and `joint_steady_state`,
# `joint_protocol_time_course`) fits one `fit.FitSettings` per condition,
# each with its own model, data and optionally its own loss or runner,
# with shared values for all names in `p0`. A parameter becomes
# condition-specific by giving it a different name in that condition's
# model (here through the `k2` argument of `chain_model`). We simulate a mutant in which $k_2$ is doubled and fit $k_1$
# jointly, $k_2$ separately:

# %%
# | warning: false
SIGMA_COND = 0.02
rng = np.random.default_rng(1)


def measure(**parameters: float) -> pd.DataFrame:
    model = chain_model().update_parameters(parameters)
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    clean = res.variables.loc[T, ["x", "y"]]
    return clean + SIGMA_COND * rng.standard_normal(clean.shape)


conditions = {"wt": measure(), "mutant": measure(k2=4.0)}
joint = fit.joint_time_course(
    [
        fit.FitSettings(model=chain_model(), data=conditions["wt"]),
        fit.FitSettings(model=chain_model(k2="k2_mutant"), data=conditions["mutant"]),
    ],
    p0={"k1": 1.0, "k2": 1.0, "k2_mutant": 1.0},
    loss_fn=fit.GaussianNll(SIGMA_COND),
    minimizer=fit.LeastSquaresMinimizer(),
    parallel=False,
).unwrap_or_err()
print({k: round(float(v), 3) for k, v in joint.best_pars.items()})

# %% [markdown]
# `fit.joint_mixed` does the same with a residual function per data set,
# so steady-state and time-course data enter one objective. The analyses
# that take several data sets at once (`select`, `identify`, `fit.mcmc`
# and the fitting lab) describe each by a `fit.Condition`, whose `local`
# mapping, such as `{"k2": "k2_mutant"}`, does the renaming without
# changing the model.
#
# When it isn't known which parameters differ, `select.condition_specific`
# runs the L1 procedure of @sec-fit-conditions: the regularisation path
# over 20 penalty strengths, warm-started fits along it, unpenalised refits
# of every structure on the path, and a likelihood-ratio test against the
# model with all fold-changes free. Its penalty is an absolute value
# smoothed very close to zero, so every minimizer works; least squares
# (`fit.LeastSquaresMinimizer()`) is the default. Only structures on the
# path are refitted, so a coarse grid of penalty strengths can step over
# one.

# %%
# | label: fig-condition-path
# | fig-cap: "Regularisation path of `select.condition_specific` for the wild type and the mutant: log fold-changes of $k_1$ and $k_2$ in the mutant against the penalty strength, from strong (left) to weak (right). The fold-change of $k_2$ leaves zero first and approaches that of the doubled rate constant, $\\log 2 \\approx 0.69$ (up to the noise); that of $k_1$ stays at zero. The shading marks the selected structure."
# | warning: false
from mxlpy import plot, select

with contextlib.redirect_stderr(io.StringIO()):
    specific = select.condition_specific(
        {
            name: fit.FitSettings(model=chain_model(), data=d)
            for name, d in conditions.items()
        },
        p0={"k1": 1.0, "k2": 1.0},
        candidates=["k1", "k2"],
        loss_fn=fit.GaussianNll(SIGMA_COND),
        reference="wt",
    )
print("selected:", specific.selected)
plot.condition_specific_path(specific)
plt.show()

# %% [markdown]
# The selection finds the one parameter that differs, and the refit of
# that structure reproduces the joint fit above. Other `regularisation`
# options cover the variants of the lasso: `adaptive`, `group` (a parameter
# differs in all conditions or in none), `fused` (conditions may share a
# value different from the reference's) and `elastic_net`, whose
# quadratic part on the log fold-changes is the penalised-likelihood view
# of a Gaussian random effect. Population estimation as in
# @eq-mixed-effects, with a covariance $\Omega$ estimated from many
# conditions, is not part of MxlPy; condition differences are fixed
# effects, selected by regularisation and likelihood-ratio tests.
#
# **JAX.** For models with neural-network terms, `mxlpy.jax.train`
# optimises differently: it differentiates through the Diffrax solver
# (reverse mode with recursive checkpointing, @sec-checkpoint) and takes
# first-order steps with an Optax optimiser (AdaBelief by default), with
# gradient clipping and curriculum training on growing prefixes of the
# time series. With thousands of parameters, a residual Jacobian is too
# expensive, and adjoint gradients with first-order updates are the
# practical choice. Those models are the subject of @sec-node-ude.
#
# ## Summary
#
# - Least-squares fitting minimises $\tfrac12 \chi^\top \chi$. Its gradient
#   is $S_\chi^\top \chi$ and its Hessian is approximately $S_\chi^\top
#   S_\chi$, both from first derivatives of the predictions.
# - Gradient-free methods need no derivatives but many evaluations.
#   Gradient descent zig-zags in valleys; quasi-Newton methods (L-BFGS-B)
#   learn the curvature from gradients; Gauss–Newton and
#   Levenberg–Marquardt get it from the residual Jacobian and converge in
#   a few iterations. Damping or a trust region is essential far from the
#   optimum.
# - Residual Jacobians come cheapest from forward sensitivities, loss
#   gradients for many parameters from adjoints. Finite differences are the
#   fallback and limit the attainable accuracy.
# - Fitting $\log p$ keeps rate constants positive, makes steps relative,
#   and usually improves the conditioning by orders of magnitude.
# - Losses of ODE models have local minima and plateaus. Multistart from
#   log-uniform starts within bounds, judged by a waterfall plot, is the
#   standard remedy and competitive with global methods.
# - Unknown inputs are fitted through smooth parameterised shapes or
#   splines; hard switches with fitted switch times give wrong
#   sensitivities.
# - Several conditions are fitted jointly. Which parameters are
#   condition-specific can be selected along an L1 regularisation path;
#   mixed-effects models instead treat condition-specific values as draws
#   from a population.
# - In MxlPy, the minimizer, the runner's `derivatives` and `transform`
#   choose method, derivatives and parametrisation; `group_*` fits run
#   multistarts, `joint_*` fits combine conditions, and
#   `select.condition_specific` finds condition-specific parameters.
#
# **In the MxlPy documentation:** *Fitting* (minimizers, gradient-based
# fitting, log transforms, the native Levenberg–Marquardt backend, group,
# ensemble and joint fits), *Fitting lab* (multistart convergence checks
# in a guided workflow), *Condition-specific parameters* (the L1
# regularisation path) and *Time-dependent inputs* (input shapes,
# splines and input estimation).
