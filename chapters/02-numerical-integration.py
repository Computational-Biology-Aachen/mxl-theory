# %% [markdown]
# # Numerical integration essentials {#sec-integration}
#
# Almost nothing in this book can be computed in closed form. To get the
# trajectory $x(t)$ of a model $\dot x = N v(x, p)$ (@eq-ode), MxlPy hands
# the right-hand side to a numerical integrator. Every later result (steady
# states found by simulation, sensitivities, fits, posterior samples)
# inherits the integrator's errors and its cost. Most of the time this is
# invisible. It becomes visible when a fit stalls because each simulation
# takes seconds, when a gradient is noisy, or when a small concentration
# comes out negative.
#
# This chapter explains just enough about integrators to make those
# situations understandable: how explicit and implicit methods differ, what
# *stiffness* is and why biochemical models nearly always have it, what
# the tolerances `rtol` and `atol` actually control, and why discontinuities
# need special treatment. It closes with what each of MxlPy's backends
# offers. For a thorough treatment, @hairer1993 and @hairer1996 are the
# standard references.
#
# ## One step at a time {#sec-one-step}
#
# All integrators in this chapter march along a grid
# $t_0 < t_1 < \dots$ with step sizes $h_k = t_{k+1} - t_k$, and compute an
# approximation $x_k \approx x(t_k)$ from the values before it. The
# simplest such rule follows the tangent for one step, the *explicit Euler*
# method:
#
# $$
# x_{k+1} = x_k + h \, f(x_k).
# $$ {#eq-euler}
#
# A Taylor expansion shows that each step makes an error of $O(h^2)$, the
# *local error*. Integrating over a fixed interval takes $O(1/h)$ steps, so
# the *global error* at the end is $O(h)$: Euler is a method of order 1.
#
# Higher order comes from evaluating $f$ several times per step and
# combining the results so that more Taylor terms cancel. These are the
# *Runge–Kutta* methods. With $s$ stages,
#
# $$
# k_i = f\Bigl(x_k + h \sum_{j} a_{ij} k_j\Bigr), \quad i = 1, \dots, s,
# \qquad
# x_{k+1} = x_k + h \sum_{i} b_i k_i .
# $$ {#eq-rk}
#
# If $a_{ij} = 0$ for $j \ge i$, each stage only needs the ones before it
# and the method is *explicit*. Classical choices are Heun's method (two
# stages, order 2) and "the" Runge–Kutta method (four stages, order 4). A
# method of order $p$ reduces the global error by $2^p$ when the step is
# halved (@fig-order). We check this on the linear chain
# $x \to y \to \varnothing$ with $v_1 = k_1 x$ and $v_2 = k_2 y$, whose
# solution is known in closed form.

# %%
#| label: fig-order
#| fig-cap: "Global error at $t = 5$ of three fixed-step explicit Runge–Kutta methods on the linear chain, against the step size $h$. On a log–log scale the slopes are the orders 1, 2 and 4: halving the step reduces the error by factors of 2, 4 and 16. For very small steps, RK4 reaches round-off error."
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

K_CHAIN = (0.5, 2.0)  # k1, k2
X0_CHAIN = np.array([2.0, 0.0])


def chain_rhs(t: float, x: np.ndarray) -> np.ndarray:
    k1, k2 = K_CHAIN
    return np.array([-k1 * x[0], k1 * x[0] - k2 * x[1]])


def chain_exact(t: np.ndarray) -> np.ndarray:
    k1, k2 = K_CHAIN
    x0 = X0_CHAIN[0]
    e1, e2 = np.exp(-k1 * t), np.exp(-k2 * t)
    return np.stack([x0 * e1, x0 * k1 / (k2 - k1) * (e1 - e2)])


# Butcher tableaux (A, b) of three explicit methods
TABLEAUX = {
    "Euler (order 1)": (np.array([[0.0]]), np.array([1.0])),
    "Heun (order 2)": (np.array([[0, 0], [1, 0]]), np.array([0.5, 0.5])),
    "RK4 (order 4)": (
        np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]]),
        np.array([1, 2, 2, 1]) / 6,
    ),
}


def explicit_rk(f, x0, t_end, h, a, b):
    x, t = np.array(x0, dtype=float), 0.0
    for _ in range(round(t_end / h)):
        k = []
        for i in range(len(b)):
            k.append(f(t, x + h * sum(a[i, j] * k[j] for j in range(i))))
        x = x + h * sum(bi * ki for bi, ki in zip(b, k, strict=True))
        t += h
    return x


hs = 5 / 2 ** np.arange(2, 13)
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, (a, b) in TABLEAUX.items():
    errs = [
        np.abs(explicit_rk(chain_rhs, X0_CHAIN, 5.0, h, a, b) - chain_exact(5.0)).max()
        for h in hs
    ]
    ax.loglog(hs, errs, "o-", ms=3, label=name)
ax.set(xlabel="step size $h$", ylabel="global error at $t = 5$")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# Higher order is not free: RK4 costs four evaluations of $f$ per step,
# Euler one. But for any accuracy worth having, the higher-order method
# needs so many fewer steps that it wins by orders of magnitude. Practical
# explicit solvers use orders 4 to 8. SciPy's default `RK45` is the
# Dormand–Prince pair of orders 5 and 4 [@dormand1980], and `DOP853` is an
# order-8 method [@hairer1993].
#
# ## Stability and stiffness {#sec-stiffness}
#
# Order describes what happens as $h \to 0$. In practice, a second question
# often matters more: what happens when $h$ is *not* small compared with
# the fastest timescale in the model? To answer it, apply a method to
# Dahlquist's linear test equation [@dahlquist1963]
#
# $$
# \dot x = \lambda x, \qquad \lambda \in \mathbb{C}, \ \operatorname{Re} \lambda < 0 .
# $$ {#eq-dahlquist}
#
# The exact solution decays. Any Runge–Kutta method turns one step into a
# multiplication, $x_{k+1} = R(z) \, x_k$ with $z = h \lambda$, where the
# *stability function* $R$ depends only on the method. For explicit Euler,
# $R(z) = 1 + z$; for RK4 it is the Taylor polynomial of $e^z$ up to
# $z^4$. The numerical solution decays only if $|R(z)| \le 1$. This set of
# $z$ is the method's *stability region* (@fig-stability, left).
#
# The test equation is more relevant than it looks. Near any point, a
# nonlinear model behaves like its linearisation $\dot{\delta x} = J \,
# \delta x$, and in the eigenbasis of the Jacobian $J$ that is one copy of
# @eq-dahlquist per eigenvalue. So *every* eigenvalue $\lambda_i$ of $J$
# must satisfy $|R(h \lambda_i)| \le 1$. For explicit methods the
# stability region is bounded, and this gives a step size limit
#
# $$
# h \lesssim \frac{C}{\max_i |\lambda_i|},
# $$ {#eq-step-limit}
#
# with $C$ between 2 (Euler) and about 3.3 (the Dormand–Prince pair) for
# real eigenvalues. The limit depends on the *fastest* mode, whether or not
# that mode does anything interesting.
#
# A system is **stiff** when this stability limit, not accuracy, dictates
# the step size [@curtiss1952; @hairer1996]. Typically it has modes that
# relax quickly to a slowly moving state, and we want to follow the slow
# motion over long times. The *stiffness ratio*
# $\max |\operatorname{Re} \lambda_i| / \min |\operatorname{Re} \lambda_i|$
# measures how many stability-limited steps one slow timescale costs.
# Biochemical models are stiff almost by default: binding equilibria
# settle in microseconds, enzyme pools in seconds, and gene expression in
# hours. Ratios of $10^4$ to $10^8$ are common; the classic test problem
# of @robertson1966, a three-species reaction network with rate constants
# between $0.04$ and $3 \cdot 10^7$, has ratios far beyond that.
#
# Implicit methods escape the limit. The *implicit Euler* method evaluates
# $f$ at the end of the step,
#
# $$
# x_{k+1} = x_k + h \, f(x_{k+1}),
# $$ {#eq-implicit-euler}
#
# so on the test equation $R(z) = 1 / (1 - z)$. Its stability region
# contains the whole left half-plane: the method is *A-stable*, and no
# step size is too large for a decaying mode. It is even *L-stable*:
# $R(z) \to 0$ as $z \to -\infty$, so very fast modes are damped out in a
# single step, just as the exact solution forgets them. The trapezoidal
# rule is A-stable but not L-stable: its $R(z) \to -1$, so stiff modes
# survive as slowly decaying oscillations (@fig-stability, right).

# %%
#| label: fig-stability
#| fig-cap: "Left: stability regions $|R(z)| \\le 1$ in the complex plane $z = h\\lambda$. The regions of the explicit methods are bounded; implicit Euler is stable everywhere outside the dashed circle, which includes the whole left half-plane. Right: $|R(z)|$ along the negative real axis, where the eigenvalues of most biochemical models lie. Explicit methods blow up beyond their stability limit. The trapezoidal rule stays bounded but tends to $1$, so stiff modes are not damped. Implicit Euler and Radau IIA (order 5) tend to $0$ (L-stability)."
STABILITY_FUNCTIONS = {
    "explicit Euler": lambda z: 1 + z,
    "RK4": lambda z: 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
    "trapezoidal": lambda z: (1 + z / 2) / (1 - z / 2),
    "implicit Euler": lambda z: 1 / (1 - z),
    "Radau IIA (5)": lambda z: (
        (1 + 2 * z / 5 + z**2 / 20) / (1 - 3 * z / 5 + 3 * z**2 / 20 - z**3 / 60)
    ),
}
COLORS = dict(zip(STABILITY_FUNCTIONS, ["C0", "C1", "C2", "C3", "C4"], strict=True))

re, im = np.meshgrid(np.linspace(-5, 3, 400), np.linspace(-4, 4, 400))
z = re + 1j * im
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5))
for name in ("explicit Euler", "RK4"):
    r = np.abs(STABILITY_FUNCTIONS[name](z))
    ax1.contourf(re, im, r <= 1, levels=[0.5, 1.5], colors=COLORS[name], alpha=0.35)
    ax1.contour(re, im, r, levels=[1], colors=COLORS[name])
ax1.contour(
    re,
    im,
    np.abs(STABILITY_FUNCTIONS["implicit Euler"](z)),
    levels=[1],
    colors=COLORS["implicit Euler"],
    linestyles="--",
)
ax1.axhline(0, color="0.6", lw=0.5)
ax1.axvline(0, color="0.6", lw=0.5)
ax1.text(-1, 0.3, "Euler", ha="center", fontsize=8)
ax1.text(-2.2, 2.3, "RK4", ha="center", fontsize=8)
ax1.text(1.9, -3.3, "implicit\nEuler", ha="center", fontsize=8)
ax1.set(xlabel=r"$\mathrm{Re}\, z$", ylabel=r"$\mathrm{Im}\, z$", aspect="equal")

x_neg = -np.logspace(-2, 3, 400)
for name, r_fn in STABILITY_FUNCTIONS.items():
    ax2.loglog(-x_neg, np.abs(r_fn(x_neg)), color=COLORS[name], label=name)
ax2.axhline(1, color="0.6", ls=":", lw=1)
ax2.set(xlabel=r"$-z = h|\lambda|$", ylabel="$|R(z)|$", ylim=(1e-4, 1e3))
ax2.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### A stiff example
#
# A minimal stiff model: species $A$ flows in at a constant rate and
# equilibrates quickly with $B$ (rate constant $k$ in both directions),
# and $B$ is drained slowly:
#
# $$
# \varnothing \xrightarrow{1} A \underset{k}{\overset{k}{\rightleftharpoons}} B \xrightarrow{1} \varnothing .
# $$ {#eq-fast-eq}
#
# Its Jacobian is constant, with eigenvalues close to $-2k$ (the
# equilibration $A \rightleftharpoons B$) and $-1/2$ (the slow drain of the
# shared pool). For large $k$ the trajectory hardly depends on $k$ at all:
# $A$ and $B$ stay equal and rise towards 1. That is the quasi-steady-state
# picture taken up in a later chapter. Explicit Euler, though, is stable
# only for $h < 2 / |\lambda_\mathrm{fast}| \approx 1/k$
# (@fig-explicit-implicit).

# %%
#| label: fig-explicit-implicit
#| fig-cap: "Species $B$ of the fast-equilibrium model (@eq-fast-eq) with $k = 100$, whose stability limit for explicit Euler is $h \\approx 0.00998$. Just below the limit, explicit Euler (left, blue) is stable, though the fast mode decays only slowly as a sawtooth. Just above it (orange), the fast mode grows by a factor $1.1$ per step and destroys the solution within a few dozen steps. Implicit Euler (right) is stable with steps 50 times larger, and only its $O(h)$ accuracy limits the step."


def fast_eq_rhs(t: float, x: np.ndarray, k: float) -> np.ndarray:
    a, b = x
    v_eq = k * (a - b)
    return np.array([1.0 - v_eq, v_eq - b])


def fast_eq_jac(t: float, x: np.ndarray, k: float) -> np.ndarray:
    return np.array([[-k, k], [k, -k - 1.0]])


def explicit_euler(f, x0, t_end, h, *args):
    ts, xs = [0.0], [np.array(x0, dtype=float)]
    while ts[-1] < t_end - 1e-12:
        xs.append(xs[-1] + h * f(ts[-1], xs[-1], *args))
        ts.append(ts[-1] + h)
    return np.array(ts), np.array(xs)


def implicit_euler(f, jac, x0, t_end, h, *args, newton_tol=1e-10):
    ts, xs = [0.0], [np.array(x0, dtype=float)]
    eye = np.eye(len(x0))
    while ts[-1] < t_end - 1e-12:
        t_new, x_old = ts[-1] + h, xs[-1]
        x_new = x_old.copy()  # initial guess
        for _ in range(20):  # Newton iteration on g(x) = x - x_old - h f(x)
            g = x_new - x_old - h * f(t_new, x_new, *args)
            dx = np.linalg.solve(eye - h * jac(t_new, x_new, *args), g)
            x_new -= dx
            if np.abs(dx).max() < newton_tol:
                break
        xs.append(x_new)
        ts.append(t_new)
    return np.array(ts), np.array(xs)


K_FAST = 100.0
print("eigenvalues of J:", np.linalg.eigvals(fast_eq_jac(0, None, K_FAST)).round(4))
ref_t = np.linspace(0, 3, 300)
ref = solve_ivp(
    fast_eq_rhs,
    (0, 3),
    [0, 0],
    args=(K_FAST,),
    method="Radau",
    rtol=1e-10,
    atol=1e-12,
    dense_output=True,
)
ref_b = ref.sol(ref_t)[1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True)
for h, color, lw in ((0.0105, "C1", 0.5), (0.0095, "C0", 1.5)):
    t_e, x_e = explicit_euler(fast_eq_rhs, [0, 0], 3.0, h, K_FAST)
    ax1.plot(t_e, x_e[:, 1], color=color, lw=lw, label=f"$h = {h}$")
ax1.plot(ref_t, ref_b, color="black", lw=0.8, label="reference")
ax1.set(xlabel="time", ylabel="$B$", ylim=(-0.2, 1.0), title="explicit Euler")
ax1.legend(frameon=False, fontsize=8)
for h in (0.5, 0.1):
    t_i, x_i = implicit_euler(fast_eq_rhs, fast_eq_jac, [0, 0], 3.0, h, K_FAST)
    ax2.plot(t_i, x_i[:, 1], "o-", ms=3, label=f"$h = {h}$")
ax2.plot(ref_t, ref_b, color="black", lw=0.8, label="reference")
ax2.set(xlabel="time", title="implicit Euler")
ax2.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### The price of implicitness
#
# @eq-implicit-euler defines $x_{k+1}$ only implicitly. Each step solves
# the nonlinear system $x_{k+1} - x_k - h f(x_{k+1}) = 0$ with Newton's
# method, and each Newton iteration solves a linear system with the matrix
#
# $$
# I - h \gamma J ,
# $$ {#eq-newton-matrix}
#
# where $\gamma$ is a method-dependent constant ($\gamma = 1$ for implicit
# Euler). This is where the Jacobian $J = N \, \partial v / \partial x$
# (@eq-jacobian) enters every stiff integrator. Computing $J$ costs $n$
# extra evaluations of $f$ by finite differences, or one evaluation of a
# symbolic Jacobian, and factorising the matrix costs $O(n^3)$ for a dense
# $n \times n$ system. Production solvers therefore reuse $J$ and its LU
# factorisation over many steps, and only recompute them when Newton
# converges slowly. A stale Jacobian only slows Newton down; it does not
# change the solution it converges to.
#
# Implicit methods come in two families:
#
# - **Implicit Runge–Kutta methods** solve for all stages at once. Radau IIA
#   with three stages (`Radau`) has order 5 and is L-stable; it is
#   the work horse of @hairer1996 and MxlPy's `Native` default. Its Newton
#   system has size $3n$, but is solved via a transformation in one real and
#   one complex system of size $n$. Singly diagonally implicit methods,
#   such as the Kværnø method used by Diffrax [@kvaerno2004], solve their
#   stages one at a time.
# - **Backward differentiation formulas (BDF)** are *multistep* methods.
#   They fit a polynomial through the last $q + 1$ solution values and
#   require it to satisfy the ODE at $t_{k+1}$. Each step needs only one
#   Newton solve of size $n$, which makes them cheap per step. Orders 1 and
#   2 are A-stable; orders 3 to 5 lose stability in a wedge near the
#   imaginary axis, which matters for strongly oscillating models. CVODE
#   [@hindmarsh2005] and SciPy's `BDF` vary both step size and order.
#
# For non-stiff problems, implicit methods waste effort: an explicit step
# is cheaper, and the step size is limited by accuracy anyway. LSODA
# [@petzold1983] resolves the dilemma automatically. It starts with
# non-stiff Adams methods, monitors whether the step size is limited by
# stability, and switches to BDF when it is (and back when it isn't).
#
# @fig-stiff-cost shows what this means in practice. With growing $k$, the
# explicit Dormand–Prince solver needs ever more steps, in proportion to
# the stiffness ratio. The step counts of the implicit solvers and LSODA
# barely change, because the trajectory they follow barely changes.

# %%
#| label: fig-stiff-cost
#| fig-cap: "Cost of integrating the fast-equilibrium model to $t = 10$ ($\\mathrm{rtol} = 10^{-6}$) as the equilibration rate $k$, and with it the stiffness ratio, grows. Left: right-hand-side evaluations. The explicit `RK45` grows linearly with $k$; the stiff solvers stay flat. Right: accepted step sizes along the trajectory for $k = 1000$. `RK45` is pinned at its stability limit $\\approx 3.3/|\\lambda_\\mathrm{fast}|$ (dotted) for the whole run, while `Radau` takes steps a hundred times larger as soon as the fast transient is over."
ks = np.logspace(0, 4, 9)
methods = ["RK45", "LSODA", "BDF", "Radau"]
nfev = {m: [] for m in methods}
for k in ks:
    for m in methods:
        sol = solve_ivp(
            fast_eq_rhs, (0, 10), [0, 0], args=(k,), method=m, rtol=1e-6, atol=1e-9
        )
        nfev[m].append(sol.nfev)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5))
for m in methods:
    ax1.loglog(ks, nfev[m], "o-", ms=3, label=m)
ax1.set(xlabel="equilibration rate $k$", ylabel="RHS evaluations")
ax1.legend(frameon=False, fontsize=8)

k = 1000.0
lam_fast = np.abs(np.linalg.eigvals(fast_eq_jac(0, None, k))).max()
for m in ("RK45", "Radau"):
    sol = solve_ivp(
        fast_eq_rhs, (0, 10), [0, 0], args=(k,), method=m, rtol=1e-6, atol=1e-9
    )
    ax2.loglog(sol.t[1:], np.diff(sol.t), label=m)
ax2.axhline(3.3 / lam_fast, color="0.5", ls=":", lw=1)
ax2.set(xlabel="time", ylabel="step size $h$")
ax2.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Error control and tolerances {#sec-tolerances}
#
# No production solver uses a fixed step. It estimates the error of every
# step and adapts $h$ to keep that estimate below a tolerance.
#
# **Estimating the error.** An *embedded* Runge–Kutta pair computes two
# solutions of different orders, $p$ and $p - 1$, from the same stages
# [@dormand1980]. Their difference $e_{k+1}$ estimates the local error of
# the lower-order one at almost no extra cost. Multistep methods get the
# same information by comparing a predicted polynomial with the corrected
# one.
#
# **Measuring it.** The error is compared with a mixed absolute and
# relative tolerance, component by component, in a weighted root-mean-square
# norm:
#
# $$
# \mathrm{err} = \sqrt{\frac{1}{n} \sum_{i=1}^n
# \left( \frac{e_i}{\mathrm{atol}_i + \mathrm{rtol} \, |x_i|} \right)^2 } .
# $$ {#eq-error-norm}
#
# The step is accepted if $\mathrm{err} \le 1$ and repeated with a smaller
# $h$ otherwise. For large $|x_i|$, the error must be below a fraction
# $\mathrm{rtol}$ of the value. For values near zero, $\mathrm{atol}_i$
# takes over, and it is an absolute threshold below which the solver
# considers differences irrelevant.
#
# **Choosing the next step.** The local error behaves like $C h^{p}$ for
# the lower-order solution, so the step that would just meet the tolerance is
#
# $$
# h_\mathrm{new} = h \cdot \min\Bigl(f_\mathrm{max}, \max\bigl(f_\mathrm{min},
# \ \rho \, \mathrm{err}^{-1/p}\bigr)\Bigr),
# $$ {#eq-step-control}
#
# with a safety factor $\rho \approx 0.9$ and limits on how fast $h$ may
# change. Solvers refine this rule (PI controllers, order selection in
# multistep methods), but the principle is the same everywhere.
#
# Two consequences are easy to overlook.
#
# **Tolerances control the local, not the global error.** The error that
# matters, $x_k - x(t_k)$, is the accumulation of all local errors, each
# propagated by the dynamics. For the dissipative dynamics typical of
# biochemistry, errors are damped and the global error stays within a
# modest factor of the tolerance. Integrators are designed to be
# *tolerance proportional*: reducing $\mathrm{rtol}$ by a factor of 10
# reduces the global error by roughly the same factor (@fig-tolerance).
# But the constant differs between methods and problems, and with
# unstable or chaotic dynamics it can grow exponentially in time.

# %%
#| label: fig-tolerance
#| fig-cap: "Global error of SciPy's solvers on the linear chain, against the requested relative tolerance ($\\mathrm{atol} = 10^{-3} \\, \\mathrm{rtol}$). Errors are maxima over 50 output times, measured against the closed-form solution. All methods are close to tolerance proportional (parallel to the diagonal, dotted), each with its own constant. Here the global error stays below the tolerance, because the chain's dynamics damp past errors; that is typical of dissipative models, not guaranteed."
t_eval = np.linspace(0, 10, 50)
exact = chain_exact(t_eval)
rtols = np.logspace(-3, -11, 9)
fig, ax = plt.subplots(figsize=(6, 3.5))
for m in ("RK45", "DOP853", "LSODA", "BDF", "Radau"):
    errs = []
    for rtol in rtols:
        sol = solve_ivp(
            chain_rhs,
            (0, 10),
            X0_CHAIN,
            method=m,
            t_eval=t_eval,
            rtol=rtol,
            atol=rtol * 1e-3,
        )
        errs.append(np.abs(sol.y - exact).max())
    ax.loglog(rtols, errs, "o-", ms=3, label=m)
ax.loglog(rtols, rtols, color="0.5", ls=":", lw=1)
ax.set(xlabel="rtol", ylabel="global error")
ax.invert_xaxis()
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **`atol` must be smaller than the concentrations you care about.** By
# @eq-error-norm, a species whose value is far below $\mathrm{atol}$
# contributes almost nothing to the error norm. The solver may then get
# it wrong by up to $\mathrm{atol}$, including the sign. This hits models
# with low-abundance species (signalling intermediates, enzyme complexes,
# nanomolar metabolites in molar units), and the damage does not stay
# local. If those species feed back into others, an error in them becomes
# an error everywhere. The Robertson problem shows this nicely: the
# intermediate $B$ never exceeds $4 \cdot 10^{-5}$, and with
# $\mathrm{atol} = 10^{-4}$ the solver doesn't resolve it. $B$ turns
# negative, and the slow decay of $A$ comes out wrong by more than an
# order of magnitude (@fig-atol).

# %%
#| label: fig-atol
#| fig-cap: "The Robertson problem integrated with LSODA at $\\mathrm{rtol} = 10^{-6}$ and two absolute tolerances. With $\\mathrm{atol} = 10^{-4}$ (dashed), larger than the intermediate $B$ (right), $B$ is not resolved and becomes negative at late times (marked by crosses where $B < 0$; the log scale shows $|B|$), and the decay of $A$ (left) is wrong at late times."


def robertson_rhs(t: float, x: np.ndarray) -> np.ndarray:
    a, b, c = x
    v1, v2, v3 = 0.04 * a, 3e7 * b * b, 1e4 * b * c
    return np.array([-v1 + v3, v1 - v2 - v3, v2])


t_rob = np.concatenate([[0], np.geomspace(1e-5, 1e9, 200)])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.3))
for atol, ls in ((1e-12, "-"), (1e-4, "--")):
    sol = solve_ivp(
        robertson_rhs,
        (0, t_rob[-1]),
        [1.0, 0.0, 0.0],
        method="LSODA",
        t_eval=t_rob,
        rtol=1e-6,
        atol=atol,
    )
    a, b = sol.y[0], sol.y[1]
    ax1.loglog(sol.t[1:], a[1:], color="C0", ls=ls, label=f"atol = {atol:g}")
    ax2.loglog(sol.t[1:], np.abs(b[1:]), color="C1", ls=ls, label=f"atol = {atol:g}")
    neg = b < 0
    ax2.plot(sol.t[neg], np.abs(b[neg]), "x", color="C3", ms=4)
    print(f"atol = {atol:g}: A(1e9) = {a[-1]:.3g}, min B = {b.min():.2g}")
ax1.set(xlabel="time", ylabel="$A$", title="$A$")
ax2.set(xlabel="time", ylabel="$|B|$", title="$B$")
ax1.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# A practical rule: choose $\mathrm{atol}$ a few orders of magnitude below
# the smallest concentration that matters, or rescale the model so that
# all species are of order one (@sec-units). MxlPy's integrators default to
# $\mathrm{rtol} = \mathrm{atol} = 10^{-8}$, which is tight enough for most
# models in their natural units, but not for species in the nanomolar range
# expressed in molar.
#
# Tolerances interact with everything downstream. Finite-difference
# gradients inherit an error floor of roughly the tolerance
# (@sec-local-sensitivities), and an optimiser that sees a noisy objective
# can stall. A steady state found by simulation is only as accurate as the
# integrator. When in doubt, re-run with tolerances ten times tighter: if
# a result changes, it was not converged.
#
# ## Discontinuities and events {#sec-events}
#
# Everything above assumes that $f$ is smooth. The error estimate of
# @eq-error-norm compares two polynomial approximations, which is only
# meaningful if the solution is locally a polynomial. Models often violate
# this on purpose: a light switched on, a drug added, a nutrient pulse, a
# piecewise rate law. Two things can then go wrong.
#
# **The solver steps over the discontinuity.** Step sizes adapt to what the
# solver has seen so far. If $f$ is constant for a while, the steps grow,
# and a short pulse between two right-hand-side evaluations is simply
# never noticed. Limiting the step size helps only if the limit is
# smaller than the pulse.
#
# **The solver hits the discontinuity.** Then the error estimate is large
# however small the step is, because no polynomial fits a kink. The solver
# rejects step after step, shrinking $h$ until the jump is confined to a
# tiny step and the error happens to pass the test. This is expensive, and
# the solution is accurate only to about the tolerance across the jump.

# %%
#| label: fig-discontinuity
#| fig-cap: "Discontinuous inputs in $\\dot x = u(t) - x$, integrated with `RK45`. Left: a pulse $u = 1$ on $[5, 5.2)$, starting from $x = 0$. Without help, the solver's steps grow to the full interval and the pulse is missed entirely; with `max_step=0.5` it is still missed. Integrating up to each breakpoint and restarting there recovers the exact solution. Right: a step $u = 1$ for $t \\ge 5$, starting from $x = 1$. The solver locates the jump by repeatedly rejecting steps, shrinking $h$ by four orders of magnitude around $t = 5$."


def pulse(t: float) -> float:
    return 1.0 if 5.0 <= t < 5.2 else 0.0


def step(t: float) -> float:
    return 1.0 if t >= 5.0 else 0.0


def relax(t: float, x: np.ndarray, u) -> list[float]:
    return [u(t) - x[0]]


def solve_in_segments(u, x0, breakpoints, **kwargs):
    ts, xs = [], []
    for t_start, t_stop in zip(breakpoints[:-1], breakpoints[1:], strict=True):
        sol = solve_ivp(relax, (t_start, t_stop), x0, args=(u,), **kwargs)
        ts.append(sol.t)
        xs.append(sol.y[0])
        x0 = sol.y[:, -1]
    return np.concatenate(ts), np.concatenate(xs)


tol = {"rtol": 1e-6, "atol": 1e-9}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.3))
plain = solve_ivp(relax, (0, 20), [0.0], args=(pulse,), **tol)
capped = solve_ivp(relax, (0, 20), [0.0], args=(pulse,), max_step=0.5, **tol)
t_seg, x_seg = solve_in_segments(pulse, [0.0], [0, 5, 5.2, 20], **tol)
ax1.plot(plain.t, plain.y[0], "o-", ms=3, label="adaptive")
ax1.plot(capped.t, capped.y[0], "s-", ms=2, label="max_step = 0.5")
ax1.plot(t_seg, x_seg, color="black", lw=1, label="segments")
ax1.set(xlabel="time", ylabel="$x$", title="short pulse")
ax1.legend(frameon=False, fontsize=8)

hit = solve_ivp(relax, (0, 10), [1.0], args=(step,), **tol)
ax2.semilogy(hit.t[1:], np.diff(hit.t), "o-", ms=2)
ax2.set(xlabel="time", ylabel="step size $h$", title="step input")
plt.tight_layout()
plt.show()
print(f"step input: {len(hit.t) - 1} accepted steps, {hit.nfev} RHS evaluations")

# %% [markdown]
# The remedy is the same in both cases: tell the solver where the
# discontinuities are. If their times are known in advance, integrate each
# smooth piece separately and restart at every breakpoint, as on the left
# of @fig-discontinuity. Restarting costs a few small steps while the
# solver picks up its step size again, but every step is now taken on a
# smooth problem.
#
# If the switching time depends on the state, say "add substrate when
# its concentration drops below 0.2", it is an **event**. An event is
# defined by a scalar *trigger function* $g(t, x)$ whose zero crossing
# marks the switch. After each step, the solver checks whether $g$ changed
# sign. If so, it locates the root inside the step with a scalar root
# finder on the solver's dense output (the interpolating polynomial every
# modern solver provides between its steps). It then stops, applies the
# event's assignment, and restarts from there. The event time is found to
# about the integration tolerance, not just to the nearest step:

# %%
k_deg = 0.5


def below_threshold(t: float, x: np.ndarray) -> float:
    return x[0] - 0.2


below_threshold.terminal = True
below_threshold.direction = -1  # falling crossings only

sol = solve_ivp(
    lambda t, x: [-k_deg * x[0]], (0, 10), [1.0], events=below_threshold, **tol
)
t_event = sol.t_events[0][0]
print(f"event at t = {t_event:.10f}, exact ln(5)/k = {np.log(5) / k_deg:.10f}")
print(f"accepted steps before the event: {len(sol.t) - 1}")

# %% [markdown]
# Two practical caveats. Root finding only sees sign changes *between*
# steps, so a trigger that crosses zero twice within one step goes
# unnoticed. And an event that resets a state introduces a jump, after
# which the solver must restart with a small step, exactly as at a known
# breakpoint.
#
# ## Integrators in MxlPy {#sec-mxlpy-integrators}
#
# A `Simulator` turns an MxlPy model into a right-hand side and hands it
# to an integrator class. Every backend wraps one of the methods above:
#
# | Integrator | Methods | Stiff? | Notes |
# |---|---|---|---|
# | `Scipy` | `LSODA` (default), `RK45`, `RK23`, `DOP853`, `Radau`, `BDF` | via `LSODA`, `Radau`, `BDF` | SciPy's `solve_ivp` [@virtanen2020]; always available; the only backend with events |
# | `Assimulo` | CVODE, BDF | yes | Assimulo [@andersson2015]; conda-forge only |
# | `Sundials` | CVODE, `BDF` (default) or `Adams` | `BDF` | official `sundials4py` bindings, same defaults as `Assimulo` |
# | `Native` | `Radau` (default), `LSODA`, `CVODE_BDF`, `CVODE_Adams` | yes except `CVODE_Adams` | compiled model, C solvers; LLVM or WebAssembly backend |
# | `Diffrax` | any Diffrax solver, default `Kvaerno5` (ESDIRK) | yes | JAX, differentiable [@kidger2022] |
#
# Without an explicit choice, MxlPy uses the first available of
# `Assimulo`, `Sundials` and `Scipy`. All backends default to
# $\mathrm{rtol} = \mathrm{atol} = 10^{-8}$. Every backend's default
# method is stiff or stiffness-switching, a sensible choice for
# biochemical models, which are stiff unless shown otherwise.
#
# `Native` differs from the others in *where* the work happens. With
# `Scipy`, every evaluation of $f$ is a call into Python, and for small
# models this overhead dominates the run time. `Native` compiles the
# model's right-hand side (symbolically, so it raises an error for models
# it can't represent) and runs the solver loop in C. Its Radau
# implementation is Hairer's RADAU5 [@hairer1996], its LSODA the same C
# code SciPy runs, and its CVODE methods the solver `Assimulo` wraps.
#
# Here is the Robertson problem in MxlPy. All configurations agree to
# about the tolerance; they differ in speed.

# %%
import time
from functools import partial

import pandas as pd
from mxlpy import Model, Simulator, fns
from mxlpy.integrators import Native, Scipy


def robertson() -> Model:
    return (
        Model()
        .add_parameters({"k1": 0.04, "k2": 3e7, "k3": 1e4})
        .add_variables({"A": 1.0, "B": 0.0, "C": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["A", "k1"], stoichiometry={"A": -1, "B": 1}
        )
        .add_reaction(
            "v2",
            fns.mass_action_2s,
            args=["B", "B", "k2"],
            stoichiometry={"B": -1, "C": 1},
        )
        .add_reaction(
            "v3",
            fns.mass_action_2s,
            args=["B", "C", "k3"],
            stoichiometry={"B": -1, "A": 1},
        )
    )


integrators = {
    "Scipy, LSODA": Scipy,
    "Scipy, BDF": partial(Scipy, method="BDF"),
    "Scipy, Radau": partial(Scipy, method="Radau"),
    "Native, Radau": Native,
    "Native, LSODA": partial(Native, method="LSODA"),
    "Native, CVODE_BDF": partial(Native, method="CVODE_BDF"),
}
t_out = np.concatenate([[0], np.geomspace(1e-5, 1e5, 100)])

# reference with tight tolerances; also compiles the model for Native
reference = (
    Simulator(robertson(), integrator=partial(Native, rtol=1e-12, atol=1e-14))
    .simulate_time_course(t_out)
    .get_result()
    .unwrap_or_err()
    .variables
)

rows = {}
for name, integrator in integrators.items():
    start = time.perf_counter()
    variables = (
        Simulator(robertson(), integrator=integrator)
        .simulate_time_course(t_out)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    rows[name] = {
        "time / ms": 1e3 * (time.perf_counter() - start),
        "max error": (variables - reference).abs().to_numpy().max(),
    }
pd.DataFrame(rows).T.style.format({"time / ms": "{:.1f}", "max error": "{:.1e}"})

# %% [markdown]
# Timings are from the machine that built this book and vary between runs,
# but the pattern is robust: for small models, `Native` is one to two
# orders of magnitude faster, because no Python code runs inside the
# solver loop. For large models, the linear algebra of
# @eq-newton-matrix starts to dominate, and the gap narrows.
#
# Breakpoints and events map onto two MxlPy features. A **protocol** is a
# table of piecewise-constant parameter values. `simulate_protocol`
# integrates each piece separately and restarts at every breakpoint, which
# is exactly the segment strategy of @fig-discontinuity and works with
# every integrator. State-dependent **events** are added to the model with
# `add_event`. They need the `Scipy` integrator, which locates them with
# SciPy's root finding; the compiled backends don't support them yet. Here
# substrate is re-dosed whenever it falls below a threshold:

# %%
#| label: fig-mxlpy-events
#| fig-cap: "A substrate degraded with first-order kinetics and re-dosed by one unit (an MxlPy event) whenever it falls below $c = 0.2$ (dotted). Each event is located to within the integration tolerance at $t = \\ln(6)/k$ after the previous one, and the solver restarts from the new state."
from mxlpy import plot as mxlplot
from mxlpy.types import Derived


def distance_to(s: float, c: float) -> float:
    return s - c


def add_dose(s: float, d: float) -> float:
    return s + d


def redosing() -> Model:
    return (
        Model()
        .add_parameters({"k": 0.5, "c": 0.2, "d": 1.0})
        .add_variables({"S": 1.0})
        .add_reaction(
            "degradation", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1}
        )
        .add_event(
            "redose",
            distance_to,
            trigger_args=["S", "c"],
            assignments={"S": Derived(fn=add_dose, args=["S", "d"])},
            direction="falling",
        )
    )


variables, _ = (
    Simulator(redosing(), integrator=Scipy).simulate(15).get_result().unwrap_or_err()
)
fig, ax = plt.subplots(figsize=(6, 3))
mxlplot.lines(variables, ax=ax)
ax.axhline(0.2, color="0.5", ls=":", lw=1)
ax.set(xlabel="time", ylabel="$S$")
plt.show()

# %% [markdown]
# Finally, MxlPy's model quality report (`mxlpy.qa`) estimates how stiff a
# model is before you simulate it. It computes the eigenvalues of the
# Jacobian at the initial conditions and at the steady state, drops the
# zero eigenvalues that conservation laws guarantee
# (@sec-singular-jacobian), and reports the stiffness ratio. Ratios above
# $10^3$ are flagged as moderate and above $10^6$ as high.
#
# ## Summary
#
# - Integrators advance the solution step by step. A method of order $p$
#   has global error $O(h^p)$; higher order needs more work per step but
#   far fewer steps.
# - Every eigenvalue $\lambda$ of the Jacobian must lie in the method's
#   stability region, $|R(h\lambda)| \le 1$. For explicit methods this
#   limits $h$ to about $1 / \max|\lambda|$, however slowly the solution
#   changes. A model is stiff when this limit, not accuracy, sets the step.
# - Implicit methods (Radau, BDF) are stable for large steps but solve a
#   Newton system with $I - h\gamma J$ in every step. LSODA switches
#   between explicit Adams and BDF methods automatically.
# - Adaptive solvers control the *local* error per step, in a norm that
#   mixes $\mathrm{rtol}$ and $\mathrm{atol}$. The global error is roughly
#   proportional to the tolerance. Species smaller than $\mathrm{atol}$
#   are effectively not controlled.
# - Discontinuities must be announced: integrate in segments between known
#   breakpoints (MxlPy protocols) and use events for state-dependent
#   switches (MxlPy `add_event`, `Scipy` only).
#
# **In the MxlPy documentation:** *Integrators* (choosing and configuring
# `Scipy`, `Assimulo`, `Sundials`, `Diffrax` and `Native`, and passing
# integrators to scans and fits via runners), and protocol time courses in
# *Basics*. Events are documented in the docstring of `Model.add_event`.
