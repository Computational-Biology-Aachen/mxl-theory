# %% [markdown]
# # Local sensitivities {#sec-local-sensitivities}
#
# Fitting, identifiability, experimental design (@sec-experimental-design)
# and metabolic control analysis (@sec-mca) all need the same ingredient: the derivative of what a model
# predicts with respect to its parameters. If $k_1$ increases a little, how
# does the concentration of $y$ at $t = 2$ change? And by how much does
# the mismatch between model and data change?
#
# This chapter shows four ways to answer these questions: finite
# differences, forward sensitivities, discrete adjoints and continuous
# adjoints. Their results agree up to numerical error, but their costs differ
# a lot. Forward methods push a *perturbation of the inputs* through the
# simulation. Adjoint methods pull a *question about the output* backwards
# through it. Which direction is cheaper depends on how many parameters and
# how many outputs there are.
#
# Most of the chapter builds each method by hand in NumPy/SciPy, on models
# small enough to draw, and compares the result with MxlPy afterwards.
#
# ## What we differentiate {#sec-what}
#
# A model $\dot x = f(x, p)$ with $x(0) = x_0$ (@eq-ode) defines the
# trajectory $x(t; p)$ as a function of the parameters $p \in \mathbb{R}^m$.
# Its *local sensitivities* are the derivatives
#
# $$
# S(t) = \frac{\partial x(t; p)}{\partial p} \in \mathbb{R}^{n \times m},
# $$ {#eq-sens}
#
# one column per parameter. Derivatives with respect to initial values are
# defined in the same way, with $x_0$ in place of $p$. Often we only need the
# derivative of one scalar, such as a loss that compares the simulation with
# data at times $t_1, \dots, t_K$:
#
# $$
# \mathcal{L}(p) = \sum_{i=1}^K g_i\bigl(x(t_i; p)\bigr), \qquad
# \frac{\mathrm{d}\mathcal{L}}{\mathrm{d}p} = \sum_{i=1}^K w_i^\top S(t_i), \qquad
# w_i = \frac{\partial g_i}{\partial x}\Big|_{x(t_i)}.
# $$ {#eq-loss-gradient}
#
# The vectors $w_i$ are called *cotangents*. For a least-squares loss they
# are the weighted residuals.
#
# Stack all outputs $x(t_i)$ into one long vector $y$. Then the full
# sensitivity matrix $\partial y / \partial p$ has $nK$ rows and $m$ columns.
# There are two basic ways to obtain parts of it (@fig-jacobian-shape):
#
# - **Forward mode** perturbs the inputs in a direction $\delta p$ and
#   follows that perturbation through the computation. One pass gives the
#   product $(\partial y / \partial p) \, \delta p$, a *Jacobian–vector
#   product* (JVP). With $\delta p = e_j$ that is one *column*.
# - **Reverse mode** starts from a weighting $w$ of the outputs and works
#   backwards. One pass gives $w^\top (\partial y / \partial p)$, a
#   *vector–Jacobian product* (VJP). With $w = e_i$ that is one *row*.
#
# The gradient of a scalar loss is a single row. Forward mode needs $m$
# passes to fill it, reverse mode needs one. This difference is what the
# rest of the chapter is about.

# %%
# | label: fig-jacobian-shape
# | echo: false
# | fig-cap: "What one pass computes. Forward mode (left) seeds a direction $\\delta p$ in parameter space and returns one column of the sensitivity matrix $\\partial y / \\partial p$. Reverse mode (middle) seeds a weighting $w$ of the outputs and returns one row. For a scalar loss (right) the whole gradient is one row, so a single reverse pass replaces $m$ forward passes."
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

TANGENT = "C0"  # forward mode / perturbations, used throughout the chapter
COTANGENT = "C1"  # reverse mode / adjoints


def draw_matrix(ax, n_rows, n_cols, filled, colour, title):
    for i in range(n_rows):
        for j in range(n_cols):
            ax.add_patch(
                Rectangle(
                    (j, n_rows - 1 - i),
                    1,
                    1,
                    facecolor=colour if filled(i, j) else "0.92",
                    edgecolor="white",
                    lw=2,
                )
            )
    ax.set(xlim=(-1.6, n_cols + 1.6), ylim=(-1.4, n_rows + 0.3), aspect="equal")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.6), width_ratios=[1, 1, 1])
draw_matrix(axs[0], 8, 4, lambda i, j: j == 1, TANGENT, "forward: one column\n(JVP)")
axs[0].annotate(
    r"seed $\delta p = e_2$",
    xy=(1.5, 8.1),
    xytext=(1.5, -1.2),
    ha="center",
    fontsize=9,
)
draw_matrix(axs[1], 8, 4, lambda i, j: i == 5, COTANGENT, "reverse: one row\n(VJP)")
axs[1].text(4.2, 2.5, r"$w = e_6$", ha="left", va="center", fontsize=9)
draw_matrix(axs[2], 1, 4, lambda i, j: True, COTANGENT, "loss gradient:\none row")
axs[2].set_ylim(-3.6, 4.6)
axs[2].text(2, -1.0, r"$\mathrm{d}\mathcal{L} / \mathrm{d}p$", ha="center", fontsize=9)
for ax in axs[:2]:
    ax.text(2, -0.6, r"parameters $p$ ($m$)", ha="center", fontsize=8, color="0.3")
    ax.text(
        -0.6,
        4,
        r"outputs $y$ ($nK$)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
        color="0.3",
    )
plt.show()

# %% [markdown]
# ## A running example
#
# Most of the chapter uses the linear chain $x \to y \to \varnothing$ with
# mass-action rates $v_1 = k_1 x$ and $v_2 = k_2 y$. It is small enough to
# draw, and it has a closed-form solution, so every numerical derivative
# can be checked against the exact one. With $x(0) = x_0$ and $y(0) = 0$:
#
# $$
# x(t) = x_0 e^{-k_1 t}, \qquad
# y(t) = \frac{x_0 k_1}{k_2 - k_1}\left(e^{-k_1 t} - e^{-k_2 t}\right).
# $$ {#eq-chain-solution}
#
# The sensitivities follow by differentiating @eq-chain-solution with
# respect to $k_1$ and $k_2$.

# %%
import pandas as pd
from scipy.integrate import solve_ivp

P_CHAIN = np.array([0.5, 2.0])  # k1, k2
X0_CHAIN = np.array([2.0, 0.0])  # x, y


def chain_rhs(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    k1, k2 = p
    return np.array([-k1 * x[0], k1 * x[0] - k2 * x[1]])


def chain_jac(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """J = df/dx."""
    k1, k2 = p
    return np.array([[-k1, 0.0], [k1, -k2]])


def chain_fp(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """df/dp, one column per parameter."""
    return np.array([[-x[0], 0.0], [x[0], -x[1]]])


def chain_exact(t: np.ndarray, p: np.ndarray, x0: float = 2.0) -> np.ndarray:
    k1, k2 = p
    e1, e2 = np.exp(-k1 * t), np.exp(-k2 * t)
    return np.stack([x0 * e1, x0 * k1 / (k2 - k1) * (e1 - e2)], axis=-1)


def chain_exact_sens(t: np.ndarray, p: np.ndarray, x0: float = 2.0) -> np.ndarray:
    """Exact S(t), shape (time, state, parameter)."""
    k1, k2 = p
    e1, e2 = np.exp(-k1 * t), np.exp(-k2 * t)
    d = k2 - k1
    s = np.zeros((len(t), 2, 2))
    s[:, 0, 0] = -t * x0 * e1
    s[:, 1, 0] = x0 * (k2 / d**2 * (e1 - e2) - k1 / d * t * e1)
    s[:, 1, 1] = x0 * (-k1 / d**2 * (e1 - e2) + k1 / d * t * e2)
    return s


# %% [markdown]
# ## Finite differences {#sec-fd}
#
# The simplest approach treats the simulation as a black box. Simulate
# twice, at $p$ and at a slightly shifted $p + h e_j$, and divide:
#
# $$
# \frac{\partial x}{\partial p_j} \approx \frac{x(p + h e_j) - x(p)}{h}
# \quad \text{(forward)}, \qquad
# \frac{\partial x}{\partial p_j} \approx \frac{x(p + h e_j) - x(p - h e_j)}{2h}
# \quad \text{(central)}.
# $$ {#eq-fd}
#
# All $m$ parameters cost $m + 1$ simulations with the forward formula and
# $2m$ with the central one. Choosing the step $h$ is the hard part. A
# Taylor expansion shows that the forward formula has a *truncation error*
# $O(h)$ and the central one $O(h^2)$, so $h$ should be small. But every
# simulated value also carries an error $\delta$, and dividing by $h$
# amplifies it to $\delta / h$, so $h$ shouldn't be too small. The total
# error is smallest where the two balance, at $h \sim \sqrt{\delta}$ for
# forward and $h \sim \delta^{1/3}$ for central differences.
#
# For an exactly computable function, $\delta$ is the machine precision
# $\varepsilon \approx 2 \cdot 10^{-16}$ (@fig-fd-error, left).
#
# For an ODE solution, the integrator's error enters as well, and it is many
# orders of magnitude larger than $\varepsilon$. How it enters depends on
# the step. If $h$ is tiny, the adaptive solver takes the same sequence of
# steps for $p$ and $p + h e_j$, and most of its error cancels. Finite
# differences then measure the derivative of the *computed* solution. That
# derivative differs from the true one by roughly the solver's tolerance,
# which sets a floor that no choice of $h$ gets below (@fig-fd-error,
# right). If $h$ is large enough to change the step sequence, the error no
# longer cancels and behaves like noise. In practice you rarely know which
# regime you are in.

# %%
# | label: fig-fd-error
# | fig-cap: "Error of finite-difference derivatives against the step $h$. Left: $\\mathrm{d} e^p / \\mathrm{d}p$ at $p = 1$. On the right of each V, truncation error dominates (slope 1 for forward, 2 for central differences). On the left, round-off error $\\varepsilon / h$ dominates. Dotted lines mark $\\sqrt{\\varepsilon}$ and $\\varepsilon^{1/3}$. Right: $\\partial y(2) / \\partial k_1$ in the chain, simulated with an adaptive Runge–Kutta method at two tolerances (central differences, relative step). The integrator's error lifts the floor, which sits roughly where the derivative of the computed solution differs from the exact one. Below it, the solver takes identical steps in both simulations, so the curves stay flat until round-off takes over."
eps = np.finfo(float).eps
hs = np.logspace(-15, 0, 151)
exact = np.exp(1.0)
err_fwd = np.abs((np.exp(1.0 + hs) - np.exp(1.0)) / hs - exact)
err_cen = np.abs((np.exp(1.0 + hs) - np.exp(1.0 - hs)) / (2 * hs) - exact)


def y_at(t_end: float, p: np.ndarray, rtol: float) -> float:
    sol = solve_ivp(
        lambda t, x: chain_rhs(x, p), (0, t_end), X0_CHAIN, rtol=rtol, atol=rtol * 1e-3
    )
    return sol.y[1, -1]


hs_ode = np.logspace(-11, -0.5, 60)
exact_ode = chain_exact_sens(np.array([2.0]), P_CHAIN)[0, 1, 0]
k1 = P_CHAIN[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5), sharey=True)
ax1.loglog(hs, err_fwd, label="forward")
ax1.loglog(hs, err_cen, label="central")
for h_opt in (np.sqrt(eps), eps ** (1 / 3)):
    ax1.axvline(h_opt, color="0.6", ls=":", lw=1)
ax1.set(xlabel="step $h$", ylabel="absolute error", title=r"$e^p$, exact arithmetic")
ax1.legend(frameon=False)

for rtol in (1e-6, 1e-10):
    errs = [
        abs(
            (
                y_at(2.0, P_CHAIN + [h * k1, 0], rtol)
                - y_at(2.0, P_CHAIN - [h * k1, 0], rtol)
            )
            / (2 * h * k1)
            - exact_ode
        )
        for h in hs_ode
    ]
    ax2.loglog(hs_ode, errs, label=f"rtol = {rtol:g}")
ax2.set(xlabel="relative step $h$", title="ODE solution")
ax2.legend(frameon=False)
plt.show()

# %% [markdown]
# Finite differences are what you fall back on when nothing else works: a
# model with a neural network inside, or a rate function that can't be
# differentiated symbolically. They are also a useful independent check of
# other methods. Their accuracy, though, is capped by the integrator's
# tolerance, and their cost grows linearly with the number of parameters.
# MxlPy's default relative step for finite differences is $10^{-3}$: large,
# but safely in the region where truncation error, not solver noise,
# dominates.
#
# A related trick, the *complex-step* derivative, evaluates the function at
# $p + i h$ and avoids the subtraction, and with it the round-off error
# [@martins2003]. It needs a solver that runs in complex arithmetic, so it is
# rare for ODE models.
#
# ## Forward sensitivities {#sec-forward}
#
# Instead of differencing two simulations, we can derive an ODE for $S$
# itself. Differentiate $\dot x = f(x, p)$ with respect to $p$ and swap the
# order of the derivatives:
#
# $$
# \dot S = \frac{\partial f}{\partial x} S + \frac{\partial f}{\partial p}
#        = J \, S + \frac{\partial f}{\partial p},
# \qquad S(0) = \frac{\partial x_0}{\partial p}.
# $$ {#eq-forward-sens}
#
# These are the *forward* or *tangent-linear* sensitivity equations. Each
# column $s_j$ of $S$ is a tangent vector: the direction in which the whole
# trajectory moves when $p_j$ is nudged. @eq-forward-sens is linear in $S$,
# but its coefficients $J(x(t))$ and $\partial f / \partial p(x(t))$ depend on
# the trajectory, so we solve it together with the model as one
# *augmented system* of $n(1 + m)$ states. For sensitivities with respect to
# initial values, $S(0)$ is the identity and the $\partial f / \partial p$
# term drops out.


# %%
def forward_sensitivities_by_hand(
    f, jac, fp, x0: np.ndarray, p: np.ndarray, t_eval: np.ndarray, rtol=1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the augmented system; return x (time, n) and S (time, n, m)."""
    n, m = len(x0), len(p)

    def rhs(t, z):
        x, s = z[:n], z[n:].reshape(n, m)
        return np.concatenate([f(x, p), (jac(x, p) @ s + fp(x, p)).ravel()])

    z0 = np.concatenate([x0, np.zeros(n * m)])
    sol = solve_ivp(rhs, (0, t_eval[-1]), z0, t_eval=t_eval, rtol=rtol, atol=1e-12)
    return sol.y[:n].T, sol.y[n:].T.reshape(-1, n, m)


t = np.linspace(0, 6, 121)
x_fs, s_fs = forward_sensitivities_by_hand(
    chain_rhs, chain_jac, chain_fp, X0_CHAIN, P_CHAIN, t
)
max_err = np.abs(s_fs - chain_exact_sens(t, P_CHAIN)).max()
print(f"largest deviation from the exact sensitivities: {max_err:.1e}")
assert max_err < 1e-6

# %% [markdown]
# A sensitivity is a statement about *small* changes. To first order, a
# parameter change $\delta p$ moves the trajectory to
# $x(t; p + \delta p) \approx x(t; p) + S(t) \, \delta p$. @fig-tangent-fan
# shows how good this linear prediction is for small changes, and how it
# fails for large ones.

# %%
# | label: fig-tangent-fan
# | fig-cap: "Forward sensitivities as linear predictions. Solid lines: $y(t)$ simulated for $k_1$ and $k_1 \\pm \\delta k_1$. Dashed lines: the first-order prediction $y + s_{y, k_1} \\, \\delta k_1$ from the forward sensitivity. For a small change (left) the two are indistinguishable. For a large one (right) the curvature of $y$ in $k_1$ shows, and the prediction even dips below zero."
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True)
s_y_k1 = s_fs[:, 1, 0]
for ax, dk in zip(axs, (0.05, 0.35), strict=True):
    ax.plot(t, x_fs[:, 1], color="black", label="$y(t;\\,k_1)$")
    for sign, colour in ((1, TANGENT), (-1, COTANGENT)):
        p_shift = P_CHAIN + [sign * dk, 0.0]
        label = f"$k_1 {'+' if sign > 0 else '-'} {dk}$"
        ax.plot(t, chain_exact(t, p_shift)[:, 1], color=colour, label=label)
        ax.plot(t, x_fs[:, 1] + sign * dk * s_y_k1, color=colour, ls="--")
    ax.set(xlabel="time", title=f"$\\delta k_1 = {dk}$")
axs[0].set_ylabel("$y$")
axs[0].legend(frameon=False)
plt.show()

# %% [markdown]
# The cost of forward sensitivities comes from the size of the augmented
# system. Its Jacobian (@fig-augmented) has $m + 1$ copies of $J$ on the
# diagonal. Explicit solvers pay for the extra $nm$ states in every
# right-hand-side evaluation. Implicit solvers, which stiff models need,
# also solve linear systems with this Jacobian. Factorising it as one dense
# matrix costs $O(n^3 (1 + m)^3)$. Solvers built for sensitivities, such as
# CVODES [@serban2005], use the block structure and reuse the
# factorisation of $J$ for all $m$ blocks. Even then, the cost grows
# linearly with $m$.

# %%
# | label: fig-augmented
# | echo: false
# | fig-cap: "Structure of the Jacobian of the augmented system $(x, s_1, \\dots, s_m)$ for $m = 3$ parameters. Each sensitivity block $s_j$ evolves with the model's Jacobian $J$ (diagonal blocks) and is driven by the state through $\\partial (J s_j + \\partial f / \\partial p_j) / \\partial x$ (first column). Nothing couples two sensitivities to each other, so the matrix is block lower-triangular."
m_demo = 3
fig, ax = plt.subplots(figsize=(4.2, 4.2))
size = m_demo + 1
for i in range(size):
    for j in range(size):
        if i == j:
            colour, text = TANGENT, "$J$"
        elif j == 0:
            colour, text = "#9ecae1", f"$\\partial_x(Js_{i} + f_{{p_{i}}})$"
        else:
            colour, text = "0.95", "0"
        ax.add_patch(
            Rectangle(
                (j, size - 1 - i), 1, 1, facecolor=colour, edgecolor="white", lw=3
            )
        )
        ax.text(
            j + 0.5,
            size - 0.5 - i,
            text,
            ha="center",
            va="center",
            fontsize=8 if j == 0 and i > 0 else 11,
            color="white" if i == j else "0.25",
        )
labels = ["$x$"] + [f"$s_{j}$" for j in range(1, size)]
for k, lab in enumerate(labels):
    ax.text(k + 0.5, size + 0.15, lab, ha="center", va="bottom")
    ax.text(-0.15, size - 0.5 - k, lab, ha="right", va="center")
ax.set(xlim=(-0.6, size), ylim=(0, size + 0.6), aspect="equal")
ax.axis("off")
plt.show()

# %% [markdown]
# Forward sensitivities give the whole matrix $S(t)$, for every state and at
# every time point, in one augmented solve. When you need all of it (Fisher
# information, identifiability, plotting sensitivities over time), that is
# exactly right. When you need only the gradient of one loss, most of that
# work goes to waste.
#
# ## Reverse mode from the bottom up {#sec-reverse}
#
# To see how a backward pass can produce a gradient, leave ODEs aside for a
# moment and look at a computation small enough to write out in full. Take
# two explicit Euler steps of the decay $\dot x = -kx$ with step size $h$,
# and a squared error against a target $d$:
#
# $$
# x_1 = x_0 - h k x_0, \qquad x_2 = x_1 - h k x_1, \qquad \mathcal{L} = (x_2 - d)^2.
# $$ {#eq-two-steps}
#
# A program evaluates this as a sequence of elementary operations. Reverse
# mode needs to replay that sequence backwards, so it records each
# operation on a *tape* while the program runs forward: the operation's
# inputs, its output value and the *local* partial derivatives of the
# output with respect to each input. Everything else is the chain rule.

# %%
from dataclasses import dataclass


@dataclass(frozen=True)
class TapeEntry:
    name: str
    op: str
    inputs: tuple[str, ...]
    partials: tuple[float, ...]  # d(this) / d(input), evaluated during the forward run
    value: float


def record_two_euler_steps(k: float, x0: float, h: float, d: float) -> list[TapeEntry]:
    tape = [TapeEntry("k", "input", (), (), k), TapeEntry("x0", "input", (), (), x0)]
    a1 = k * x0
    tape.append(TapeEntry("a1", "k·x0", ("k", "x0"), (x0, k), a1))
    x1 = x0 - h * a1
    tape.append(TapeEntry("x1", "x0 − h·a1", ("x0", "a1"), (1.0, -h), x1))
    a2 = k * x1
    tape.append(TapeEntry("a2", "k·x1", ("k", "x1"), (x1, k), a2))
    x2 = x1 - h * a2
    tape.append(TapeEntry("x2", "x1 − h·a2", ("x1", "a2"), (1.0, -h), x2))
    r = x2 - d
    tape.append(TapeEntry("r", "x2 − d", ("x2",), (1.0,), r))
    tape.append(TapeEntry("L", "r²", ("r",), (2 * r,), r * r))
    return tape


def forward_sweep(tape: list[TapeEntry], seed: dict[str, float]) -> dict[str, float]:
    """Push a tangent from the inputs to every node, in recording order."""
    dot = dict(seed)
    for e in tape:
        if e.inputs:
            dot[e.name] = sum(
                d * dot[i] for i, d in zip(e.inputs, e.partials, strict=True)
            )
    return dot


def reverse_sweep(tape: list[TapeEntry], output: str) -> dict[str, float]:
    """Pull the cotangent of `output` back to every node, in reverse order."""
    bar = {e.name: 0.0 for e in tape}
    bar[output] = 1.0
    for e in reversed(tape):
        for i, d in zip(e.inputs, e.partials, strict=True):
            bar[i] += d * bar[e.name]
    return bar


tape = record_two_euler_steps(k=0.5, x0=2.0, h=0.5, d=1.0)
tangent = forward_sweep(tape, {"k": 1.0, "x0": 0.0})
adjoint = reverse_sweep(tape, "L")
pd.DataFrame(
    {
        "operation": [e.op for e in tape],
        "local partials": [", ".join(f"{d:g}" for d in e.partials) for e in tape],
        "value": [e.value for e in tape],
        "tangent (seed k̇ = 1)": [tangent[e.name] for e in tape],
        "adjoint (seed L̄ = 1)": [adjoint[e.name] for e in tape],
    },
    index=[e.name for e in tape],
).round(4)

# %% [markdown]
# Read the table top to bottom for forward mode. The tangent column starts
# with $\dot k = 1$, $\dot x_0 = 0$, and each row combines the tangents of its
# inputs with its local partials. The last row is $\mathrm{d}\mathcal{L}/\mathrm{d}k$.
# To get $\mathrm{d}\mathcal{L} / \mathrm{d}x_0$ as well, we would need a second sweep
# with the seed $\dot x_0 = 1$.
#
# Read it bottom to top for reverse mode. The adjoint column starts at
# $\bar{\mathcal{L}} = 1$. Each row passes its adjoint back to its inputs, weighted by
# the local partials. A node that feeds several others (here $k$ and $x_1$)
# collects contributions from each. One sweep gives the adjoints of *all*
# inputs: $\bar k = \mathrm{d}\mathcal{L}/\mathrm{d}k$ agrees with the last tangent,
# and $\bar x_0 = \mathrm{d}\mathcal{L} / \mathrm{d}x_0$ comes for free.

# %%
assert np.isclose(adjoint["k"], tangent["L"])

# %%
# | label: fig-graph
# | echo: false
# | fig-cap: "The computation of @eq-two-steps as a graph. Top: forward mode pushes the tangent of one input ($\\dot k = 1$) along the arrows, left to right. Bottom: reverse mode pulls the cotangent of the output ($\\bar{\\mathcal{L}} = 1$) against the arrows, right to left, and in one sweep reaches every input. Small grey numbers are the local partial derivatives stored on the tape; the number under each node is its tangent or adjoint."
positions = {
    "k": (0, 1.6),
    "x0": (0, 0),
    "a1": (1, 0.8),
    "x1": (2, 0),
    "a2": (3, 0.8),
    "x2": (4, 0),
    "r": (5, 0),
    "L": (6, 0),
}
labels = {"x0": "$x_0$", "x1": "$x_1$", "x2": "$x_2$", "a1": "$a_1$", "a2": "$a_2$"}


def draw_graph(ax, values, colour, reverse, title):
    for e in tape:
        for i, d in zip(e.inputs, e.partials, strict=True):
            start, end = positions[i], positions[e.name]
            if reverse:
                start, end = end, start
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": colour,
                    "shrinkA": 13,
                    "shrinkB": 13,
                    "lw": 1.3,
                },
            )
            mid = (np.array(start) + np.array(end)) / 2
            ax.text(
                *mid,
                f"{d:g}",
                fontsize=7,
                color="0.4",
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )
    for name, (px, py) in positions.items():
        ax.scatter(px, py, s=600, color="white", edgecolor=colour, lw=1.5, zorder=3)
        ax.text(
            px, py, labels.get(name, f"${name}$"), ha="center", va="center", zorder=4
        )
        ax.text(
            px,
            py - 0.42,
            f"{values[name]:.3g}",
            ha="center",
            fontsize=8,
            color=colour,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    ax.set(xlim=(-0.5, 6.5), ylim=(-0.8, 2.0), title=title)
    ax.axis("off")


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5))
draw_graph(ax1, tangent, TANGENT, reverse=False, title="forward mode: tangents")
draw_graph(ax2, adjoint, COTANGENT, reverse=True, title="reverse mode: adjoints")
plt.show()

# %% [markdown]
# The price of reverse mode is memory. The backward sweep needs the local
# partials, and they depend on values from the forward run ($x_0$, $x_1$,
# $r$). So the forward run has to store them all before the backward sweep
# can start. Automatic-differentiation tools work exactly like this:
# operator overloading records the tape, and a reverse sweep plays it back
# [@griewank2008; @baydin2018].
#
# ## The tape of an ODE solver, geometrically {#sec-tape}
#
# Now apply the same idea to an entire ODE solve. A numerical solver is
# itself a computation: a sequence of steps
#
# $$
# x_{k+1} = \Phi_k(x_k, p), \qquad k = 0, \dots, K - 1,
# $$ {#eq-steps}
#
# where $\Phi_k$ is one step of the method. For explicit Euler,
# $\Phi_k(x) = x + h f(x, p)$. Differentiating the steps gives two
# recursions, one in each direction. Forward mode pushes a perturbation of
# the state through each step's Jacobian $\Phi_k' = \partial \Phi_k /
# \partial x$:
#
# $$
# \delta x_{k+1} = \Phi_k' \, \delta x_k.
# $$ {#eq-pushforward}
#
# Reverse mode starts from the cotangent of the loss, $\lambda_K = w$, and
# pulls it back through the transposed Jacobians:
#
# $$
# \lambda_k = \Phi_k'^{\top} \lambda_{k+1}, \qquad
# \frac{\mathrm{d}\mathcal{L}}{\mathrm{d}p} = \sum_{k=0}^{K-1} \lambda_{k+1}^\top
# \frac{\partial \Phi_k}{\partial p}.
# $$ {#eq-pullback}
#
# Each $\Phi_k'$ depends on the state $x_k$, so the forward solve must store
# every $x_k$. That stored trajectory is the solver's tape.
#
# Why does this give the gradient? The two recursions are tied together by
# a simple identity. Multiply @eq-pushforward from the left by
# $\lambda_{k+1}^\top$:
#
# $$
# \lambda_{k+1}^\top \delta x_{k+1}
# = \lambda_{k+1}^\top \Phi_k' \, \delta x_k
# = \lambda_k^\top \delta x_k.
# $$ {#eq-pairing}
#
# The number $\lambda_k^\top \delta x_k$ is the same at every step. At the end
# it is $w^\top \delta x_K = \delta \mathcal{L}$, the change in the loss. At the start it
# is $\lambda_0^\top \delta x_0$. So $\lambda_0$ is the gradient of $\mathcal{L}$ with
# respect to the initial state, valid for *every* perturbation $\delta x_0$
# at once.
#
# @fig-tape shows this geometrically, on a chain whose second step is
# Michaelis–Menten, so that $J$, and with it $\Phi_k'$, changes along the
# trajectory. Draw the tangent $\delta x_k$ as an arrow. Draw the cotangent
# $\lambda_k$ as a stack of parallel lines, the level lines of the linear
# function $z \mapsto \lambda_k^\top z$. The pairing $\lambda_k^\top \delta x_k$
# counts how many of these lines the arrow crosses. Along the trajectory, the
# solver stretches, shrinks and turns the arrow; the pullback squeezes and
# turns the lines to match. The number of lines crossed never changes.

# %%
P_MM = np.array([1.0, 1.0, 0.3])  # k1, vmax, km


def mm_rhs(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    k1, vmax, km = p
    v1, v2 = k1 * x[0], vmax * x[1] / (km + x[1])
    return np.array([-v1, v1 - v2])


def mm_jac(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    k1, vmax, km = p
    return np.array([[-k1, 0.0], [k1, -vmax * km / (km + x[1]) ** 2]])


def mm_fp(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    k1, vmax, km = p
    return np.array(
        [
            [-x[0], 0.0, 0.0],
            [x[0], -x[1] / (km + x[1]), vmax * x[1] / (km + x[1]) ** 2],
        ]
    )


def euler_tape(f, x0: np.ndarray, p: np.ndarray, h: float, n_steps: int) -> np.ndarray:
    """Forward solve that keeps every state: the tape."""
    xs = [x0]
    for _ in range(n_steps):
        xs.append(xs[-1] + h * f(xs[-1], p))
    return np.array(xs)


def euler_adjoint(
    tape: np.ndarray,
    p: np.ndarray,
    h: float,
    jac,
    fp,
    cotangents: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reverse sweep over the tape. Cotangents are keyed by step index.

    Returns dL/dx0, dL/dp and all lambda_k.
    """
    n_steps = len(tape) - 1
    lam = cotangents.get(n_steps, np.zeros(tape.shape[1]))
    grad_p = np.zeros(len(p))
    lams = [lam]
    for k in reversed(range(n_steps)):
        xk = tape[k]
        grad_p = grad_p + h * fp(xk, p).T @ lam  # lambda_{k+1}^T dPhi_k/dp
        lam = lam + h * jac(xk, p).T @ lam  # Phi_k'^T lambda_{k+1}
        lam = lam + cotangents.get(k, 0.0)
        lams.append(lam)
    return lam, grad_p, np.array(lams[::-1])


H_EULER, N_STEPS = 0.1, 30
w_final = np.array([0.0, 1.0])  # L = y(T)
tape_mm = euler_tape(mm_rhs, X0_CHAIN, P_MM, H_EULER, N_STEPS)
grad_x0, grad_p, lams = euler_adjoint(
    tape_mm, P_MM, H_EULER, mm_jac, mm_fp, {N_STEPS: w_final}
)


def loss_of_euler(x0: np.ndarray, p: np.ndarray) -> float:
    return w_final @ euler_tape(mm_rhs, x0, p, H_EULER, N_STEPS)[-1]


def central_difference(fun, z: np.ndarray, h: float = 1e-6) -> np.ndarray:
    return np.array(
        [(fun(z + h * e) - fun(z - h * e)) / (2 * h) for e in np.eye(len(z))]
    )


fd_x0 = central_difference(lambda z: loss_of_euler(z, P_MM), X0_CHAIN)
fd_p = central_difference(lambda z: loss_of_euler(X0_CHAIN, z), P_MM)
print(
    "dL/dx0  reverse sweep:", grad_x0.round(10), " finite differences:", fd_x0.round(10)
)
print(
    "dL/dp   reverse sweep:", grad_p.round(10), " finite differences:", fd_p.round(10)
)
assert np.allclose(grad_x0, fd_x0, atol=1e-8) and np.allclose(grad_p, fd_p, atol=1e-8)

# %%
# | label: fig-tape
# | fig-cap: "Pushforward and pullback along an explicit-Euler solve of the Michaelis–Menten chain (grey dots: the stored states $x_k$, the tape). Left: at four steps, the tangent $\\delta x_k$ (blue arrow), pushed forward from $\\delta x_0$, and the cotangent $\\lambda_k$ (orange level lines), pulled back from $\\lambda_K = (0, 1)$, the gradient of $\\mathcal{L} = y(T)$. Both change size and direction along the way, but the arrow always crosses the same number of lines. Right: the lengths $\\|\\delta x_k\\|$ and $\\|\\lambda_k\\|$ change, while their pairing $\\lambda_k^\\top \\delta x_k$ stays constant."
dx = [np.array([0.6, 0.8])]
for k in range(N_STEPS):
    dx.append(dx[-1] + H_EULER * mm_jac(tape_mm[k], P_MM) @ dx[-1])
dx = np.array(dx)
pairing = np.einsum("ki,ki->k", lams, dx)
assert np.allclose(pairing, pairing[0])

ARROW_SCALE = 0.35
spacing = ARROW_SCALE * pairing[0] / 3  # three level lines per arrow
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.8), width_ratios=[1.3, 1])
ax1.plot(tape_mm[:, 0], tape_mm[:, 1], color="0.6", marker=".", ms=4, lw=0.8)
for k in (0, 8, 16, 30):
    xk, lam, d = tape_mm[k], lams[k], ARROW_SCALE * dx[k]
    unit = lam / np.linalg.norm(lam)
    along = np.array([-unit[1], unit[0]])
    for j in range(-1, 5):
        centre = xk + j * spacing * lam / (lam @ lam)
        seg = np.array([centre - 0.13 * along, centre + 0.13 * along])
        ax1.plot(seg[:, 0], seg[:, 1], color=COTANGENT, lw=1.2)
    ax1.annotate(
        "",
        xy=xk + d,
        xytext=xk,
        arrowprops={"arrowstyle": "-|>", "color": TANGENT, "lw": 1.8},
    )
    ax1.text(xk[0] + 0.05, xk[1] - 0.12, f"$k={k}$", fontsize=8)
ax1.set(xlabel="$x$", ylabel="$y$", aspect="equal", xlim=(-0.1, 2.5), ylim=(-0.2, 1.2))

steps = np.arange(N_STEPS + 1)
ax2.plot(steps, np.linalg.norm(dx, axis=1), color=TANGENT, label=r"$\|\delta x_k\|$")
ax2.plot(steps, np.linalg.norm(lams, axis=1), color=COTANGENT, label=r"$\|\lambda_k\|$")
ax2.plot(steps, pairing, color="black", ls="--", label=r"$\lambda_k^\top \delta x_k$")
ax2.set(xlabel="step $k$", ylim=(0, None))
ax2.legend(frameon=False)
plt.show()

# %% [markdown]
# The reverse sweep agrees with finite differences of the *same Euler
# solver* to about $10^{-10}$, the accuracy of the finite-difference check
# itself. That is the defining property of a **discrete adjoint**: it is
# the exact gradient of the *computed* solution, discretisation error
# included. This approach is called "discretise, then optimise"
# [@kidger2022]. An
# optimiser that evaluates the loss with this solver sees a gradient that
# exactly matches the loss it evaluates.
#
# Real solvers are adaptive and implicit, which complicates the picture in
# three ways. MxlPy's `Native` integrator handles them as follows. Its C
# solvers (Radau5, LSODA, CVODE) record every *accepted* step on a tape in
# memory: for Radau the stage values, for the multistep methods the
# operations on their history array.
#
# - *Step sizes* depend on error estimates, which depend on $p$. The
#   backward pass treats them as constants, as diffrax does, so derivatives
#   through the step-size controller are left out.
# - *Implicit steps* solve a nonlinear equation with Newton's method. Instead
#   of differentiating every Newton iteration, the backward pass uses the
#   implicit function theorem at the converged solution. While recording, the
#   Newton tolerance is tightened by a factor of 1000 so that the solution
#   really is converged.
# - *Memory* grows with the number of steps. A cap (`max_tape_bytes`,
#   1 GiB by default) bounds it. Beyond the cap, MxlPy switches to the
#   continuous adjoint of the next section.
#
# ## The continuous adjoint {#sec-continuous}
#
# Let the step size go to zero in @eq-pullback. With
# $\Phi_k' = I + h J(x_k)$, the recursion
# $\lambda_k = \lambda_{k+1} + h J^\top \lambda_{k+1}$ becomes an ODE that is
# solved *backwards* in time, from $t_K$ to $0$:
#
# $$
# \dot\lambda = -J(x(t))^\top \lambda, \qquad
# \lambda(t_i^-) = \lambda(t_i^+) + w_i, \qquad
# \frac{\mathrm{d}\mathcal{L}}{\mathrm{d}p} = \int_0^{t_K} \lambda^\top
#   \frac{\partial f}{\partial p} \, \mathrm{d}t
#   + \lambda(0)^\top \frac{\partial x_0}{\partial p}.
# $$ {#eq-continuous-adjoint}
#
# The adjoint state $\lambda(t)$ starts at zero after the last
# observation. It jumps by $w_i$ at every observation time $t_i$, because
# from there on backwards, the loss also depends on $x(t_i)$. Between
# observations it follows the transposed linearised dynamics. As in the
# discrete case, $\lambda(0)$ is the gradient with respect to the initial
# state. The integral collects the parameter gradient on the way
# [@cao2003].
#
# @eq-continuous-adjoint has $n$ states (plus $m$ uncoupled quadratures for
# the integral), no matter how many parameters there are. Its coefficients
# $J(x(t))$ need the forward trajectory at arbitrary times in the backward
# pass. We store the forward solution as a dense (interpolated) output,
# which plays the role of the tape. In the code below, the quadrature
# $\mu' = -\lambda^\top \partial f / \partial p$ runs along with $\lambda$, so
# that $\mu(0)$ is the integral.

# %%
T_OBS = np.array([0.5, 1.0, 2.0, 4.0])
W_OBS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [2.0, 0.0]])  # w_i for (x, y)


def continuous_adjoint_by_hand(
    f, jac, fp, x0: np.ndarray, p: np.ndarray, t_obs, w_obs, rtol=1e-10
) -> tuple[np.ndarray, np.ndarray, list]:
    """Return dL/dx0, dL/dp and the backward segments (t, lambda) for plotting."""
    n = len(x0)
    fwd = solve_ivp(
        lambda t, x: f(x, p),
        (0, t_obs[-1]),
        x0,
        dense_output=True,
        rtol=rtol,
        atol=1e-12,
    )

    def backward_rhs(t, z):
        x, lam = fwd.sol(t), z[:n]
        return np.concatenate([-jac(x, p).T @ lam, -fp(x, p).T @ lam])

    z = np.concatenate([w_obs[-1], np.zeros(len(p))])
    segments = []
    bounds = np.concatenate([[0.0], t_obs])
    for i in range(len(t_obs) - 1, -1, -1):
        t_span = (bounds[i + 1], bounds[i])
        sol = solve_ivp(
            backward_rhs,
            t_span,
            z,
            t_eval=np.linspace(*t_span, 50),
            rtol=rtol,
            atol=1e-12,
        )
        segments.append((sol.t, sol.y[:n].T))
        z = sol.y[:, -1].copy()
        if i > 0:
            z[:n] += w_obs[i - 1]  # jump at the next observation (backwards)
    return z[:n], z[n:], segments


grad_x0_ca, grad_p_ca, segments = continuous_adjoint_by_hand(
    chain_rhs, chain_jac, chain_fp, X0_CHAIN, P_CHAIN, T_OBS, W_OBS
)
grad_p_exact = np.einsum("ki,kij->j", W_OBS, chain_exact_sens(T_OBS, P_CHAIN))
print("continuous adjoint:", grad_p_ca.round(8), " exact:", grad_p_exact.round(8))
assert np.allclose(grad_p_ca, grad_p_exact, atol=1e-7)

# %%
# | label: fig-continuous-adjoint
# | fig-cap: "The continuous adjoint for $\\mathcal{L} = \\sum_i w_i^\\top x(t_i)$ on the linear chain. Top: forward solution with the four observation times. Bottom: the adjoint $\\lambda(t)$, solved backwards from $t = 4$. It jumps by $w_i$ at each observation and relaxes between them according to $\\dot\\lambda = -J^\\top \\lambda$. Its value at $t = 0$ is the gradient of $\\mathcal{L}$ with respect to $x_0$ and $y_0$."
t_fine = np.linspace(0, T_OBS[-1], 200)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 4.5), sharex=True)
ax1.plot(t_fine, chain_exact(t_fine, P_CHAIN), label=["$x$", "$y$"])
ax1.set(ylabel="state")
ax1.legend(frameon=False)
for i, (ts, lam) in enumerate(segments):
    ax2.plot(ts, lam[:, 0], color="C0", label=r"$\lambda_x$" if i == 0 else None)
    ax2.plot(ts, lam[:, 1], color="C1", label=r"$\lambda_y$" if i == 0 else None)
for ax in (ax1, ax2):
    for t_i in T_OBS:
        ax.axvline(t_i, color="0.8", ls=":", zorder=0)
ax2.annotate(
    "",
    xy=(2.6, 0.35),
    xytext=(3.8, 0.35),
    arrowprops={"arrowstyle": "-|>", "color": "0.4"},
)
ax2.text(3.2, 0.42, "backwards in time", ha="center", fontsize=8, color="0.4")
ax2.set(xlabel="time", ylabel="adjoint")
ax2.legend(frameon=False)
plt.show()

# %% [markdown]
# Two practical points matter here. First, the backward pass needs $x(t)$,
# and there are two ways to get it. One is to store the forward solution
# (as here, and in MxlPy). The other is to integrate the model *backwards*
# alongside $\lambda$, as the original neural-ODE paper did [@chen2018].
# That saves memory, but running a stable, stiff model backwards in time is
# unstable: errors grow as fast as the forward dynamics decay. Biochemical
# models are usually stiff, so MxlPy never integrates them backwards.
#
# Second, the continuous adjoint is the gradient of the *exact* solution,
# not of the computed one. The solver of @eq-continuous-adjoint and the
# forward solver each make their own errors. The result is close to the
# true gradient, but it is not exactly the derivative of the loss an
# optimiser evaluates. This approach is called "optimise, then discretise".
# @fig-discrete-vs-continuous compares the two kinds of adjoint, once on our
# fixed-step Euler solver and once with MxlPy's adaptive `Native` solvers.

# %%
# | label: fig-discrete-vs-continuous
# | fig-cap: "Discrete vs continuous adjoints. Left: explicit Euler on the linear chain. The discrete adjoint (reverse sweep over the tape) matches finite differences of the computed loss to round-off, for every step size. The exact gradient, which a perfect continuous adjoint returns, differs from the computed loss's gradient by $O(h)$, the solver's error. Right: MxlPy with `Native` (Radau). Both adjoints approach the exact gradient as the tolerance shrinks, each with its own $O(\\mathrm{tol})$ error."
import functools

from mxlpy import Model, adjoint_sensitivities, fns, forward_sensitivities
from mxlpy.integrators import Native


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


step_sizes = 0.5 / 2.0 ** np.arange(0, 9)
disc_vs_fd, exact_vs_fd = [], []
for h in step_sizes:
    n_steps = round(T_OBS[-1] / h)
    obs = {round(t_i / h): w for t_i, w in zip(T_OBS, W_OBS, strict=True)}

    def loss_euler(p: np.ndarray, h=h, n_steps=n_steps, obs=obs) -> float:
        xs = euler_tape(chain_rhs, X0_CHAIN, p, h, n_steps)
        return sum(w @ xs[k] for k, w in obs.items())

    tape_chain = euler_tape(chain_rhs, X0_CHAIN, P_CHAIN, h, n_steps)
    _, grad_disc, _ = euler_adjoint(tape_chain, P_CHAIN, h, chain_jac, chain_fp, obs)
    grad_fd = central_difference(loss_euler, P_CHAIN)
    disc_vs_fd.append(np.abs(grad_disc - grad_fd).max())
    exact_vs_fd.append(np.abs(grad_p_exact - grad_fd).max())

cotangents = pd.DataFrame(W_OBS, index=T_OBS, columns=["x", "y"])
tolerances = np.logspace(-4, -11, 8)
mxlpy_errors: dict[str, list[float]] = {
    "discrete_adjoint": [],
    "continuous_adjoint": [],
}
for rtol in tolerances:
    native = functools.partial(Native, method="Radau", rtol=rtol, atol=rtol * 1e-2)
    for method, errors in mxlpy_errors.items():
        res = adjoint_sensitivities.time_course(
            chain_model(), cotangents, ["k1", "k2"], method=method, integrator=native
        ).unwrap_or_err()
        assert res.method == method
        errors.append(np.abs(res.gradient.to_numpy() - grad_p_exact).max())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5))
ax1.loglog(step_sizes, disc_vs_fd, "o-", color=COTANGENT, label="discrete adjoint")
ax1.loglog(step_sizes, exact_vs_fd, "s-", color="0.3", label="exact gradient")
ax1.set(
    xlabel="Euler step $h$",
    ylabel="difference to FD of computed loss",
    title="fixed-step Euler",
)
ax1.legend(frameon=False)
ax2.loglog(
    tolerances,
    mxlpy_errors["discrete_adjoint"],
    "o-",
    color=COTANGENT,
    label="discrete",
)
ax2.loglog(
    tolerances,
    mxlpy_errors["continuous_adjoint"],
    "s-",
    color="C2",
    label="continuous",
)
ax2.set(xlabel="rtol", ylabel="error vs exact gradient", title="MxlPy, Native Radau")
ax2.invert_xaxis()
ax2.legend(frameon=False)
fig.tight_layout()
plt.show()

# %% [markdown]
# In practice the difference between the two matters less than it might
# seem: at the tolerances used for fitting, both are accurate to several
# digits [@ma2021]. The discrete adjoint has two advantages. A line search
# never sees a gradient that disagrees with the loss values. And no second
# ODE has to be solved accurately. Its drawback is memory. The continuous
# adjoint works with any integrator and needs only the stored trajectory.
#
# ## Storing the forward pass: checkpointing {#sec-checkpoint}
#
# Both kinds of adjoint read the forward pass in reverse order, so it must
# be available when the backward pass runs. Storing all of it costs memory
# proportional to the number of steps $K$. For a model with millions of
# steps, or an expensive state, that can be too much. *Checkpointing* trades
# memory for computation. The forward pass stores only a few states, the
# checkpoints. The backward pass then recomputes each segment from its
# checkpoint just before it needs it (@fig-checkpointing). With $c$ evenly
# spaced checkpoints, memory falls from $K$ to about $c + K/c$, and the price
# is one extra forward pass. Griewank's *revolve* schedule places
# checkpoints recursively and needs only logarithmic memory for a
# logarithmic number of extra passes [@griewank1992; @griewank2000].

# %%
# | label: fig-checkpointing
# | echo: false
# | fig-cap: "Checkpointing. Left: the order of work for $K = 12$ steps and checkpoints every 4 steps (black squares). After the forward pass (top), each segment is recomputed forward from its checkpoint (thin blue) and then swept backwards (thick orange), last segment first. Right: states held in memory for $K = 1000$ steps, against the number of evenly spaced checkpoints $c$. Storing everything costs $K$; $c \\approx \\sqrt{K}$ checkpoints need about $2\\sqrt{K}$, for one extra forward pass."
n_steps_demo, every = 12, 4
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.4), width_ratios=[1.3, 1])
row = 0
ax1.annotate(
    "",
    xy=(n_steps_demo, row),
    xytext=(0, row),
    arrowprops={"arrowstyle": "-|>", "color": TANGENT, "lw": 2},
)
ax1.text(-0.4, row, "forward", ha="right", va="center", fontsize=8)
checkpoints = list(range(0, n_steps_demo, every))
ax1.scatter(checkpoints, [row] * len(checkpoints), marker="s", color="black", zorder=3)
for start in reversed(checkpoints):
    end = start + every
    row -= 1
    ax1.annotate(
        "",
        xy=(end, row),
        xytext=(start, row),
        arrowprops={"arrowstyle": "-|>", "color": TANGENT, "lw": 1, "ls": "--"},
    )
    ax1.text(-0.4, row, "recompute", ha="right", va="center", fontsize=8)
    row -= 1
    ax1.annotate(
        "",
        xy=(start, row),
        xytext=(end, row),
        arrowprops={"arrowstyle": "-|>", "color": COTANGENT, "lw": 2.5},
    )
    ax1.text(-0.4, row, "reverse", ha="right", va="center", fontsize=8)
ax1.set(xlim=(-4, n_steps_demo + 0.5), ylim=(row - 0.7, 0.7), xlabel="step")
ax1.set_xticks(range(0, n_steps_demo + 1, every))
ax1.set_yticks([])
for side in ("left", "right", "top"):
    ax1.spines[side].set_visible(False)

n_long = 1000
c = np.arange(1, 400)
ax2.loglog(c, c + n_long / c, color="black", label="checkpoints $c + K/c$")
ax2.axhline(n_long, color="0.6", ls="--", label="store all ($K$)")
ax2.set(xlabel="checkpoints $c$", ylabel="states in memory")
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# MxlPy doesn't checkpoint. Typical biochemical models take hundreds to tens
# of thousands of steps, so the tape fits in memory. The discrete adjoint
# stores the full tape up to its memory cap. The continuous adjoint stores
# the forward trajectory and interpolates it with Hermite polynomials,
# refining the grid where an ODE defect test says the interpolant is too
# coarse.
#
# ## Cost: parameters against outputs {#sec-cost}
#
# We can now compare costs. Let $n$ be the number of states and $m$ the
# number of parameters, for the gradient of one scalar loss:
#
# | method | what is solved | grows with $m$ |
# |---|---|---|
# | central finite differences | $2m$ simulations of $n$ states | linearly |
# | forward sensitivities | one simulation of $n(1+m)$ states | linearly (dense implicit solvers: cubically) |
# | adjoint | one forward simulation of $n$ states, one backward solve of $n$ states plus $m$ quadratures | barely |
#
# For large biochemical models, the adjoint's advantage grows to orders of
# magnitude [@frohlich2017].
#
# For a full sensitivity matrix with many outputs the comparison reverses:
# each output row needs its own adjoint solve, while one forward solve gives
# every row. @fig-cost measures the gradient's cost on a model with
# $n = 16$ states and a variable number of parameters,
# $\dot x = -x + V \tanh(Wx + b)$. This is the form of the neural-network
# terms that universal differential equations add to mechanistic models
# (@sec-node-ude). Its parameter count grows with the hidden width $H$ as
# $m = 2nH + H$.

# %%
import time


def make_hybrid(n: int, n_hidden: int, seed: int = 0):
    """f, J, df/dp and parameters of dx/dt = -x + V tanh(W x + b)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=0.5, size=(n_hidden, n))
    b = rng.normal(scale=0.1, size=n_hidden)
    v = rng.normal(scale=1 / np.sqrt(n_hidden), size=(n, n_hidden))
    p = np.concatenate([w.ravel(), b, v.ravel()])

    def unpack(p):
        w = p[: n_hidden * n].reshape(n_hidden, n)
        b = p[n_hidden * n : n_hidden * (n + 1)]
        v = p[n_hidden * (n + 1) :].reshape(n, n_hidden)
        return w, b, v

    def f(x, p):
        w, b, v = unpack(p)
        return -x + v @ np.tanh(w @ x + b)

    def jac(x, p):
        w, b, v = unpack(p)
        slope = 1 - np.tanh(w @ x + b) ** 2
        return -np.eye(n) + (v * slope) @ w

    def fp(x, p):
        w, b, v = unpack(p)
        act = np.tanh(w @ x + b)
        v_slope = v * (1 - act**2)
        d_w = (v_slope[:, :, None] * x[None, None, :]).reshape(n, -1)
        d_v = (np.eye(n)[:, :, None] * act[None, None, :]).reshape(n, -1)
        return np.hstack([d_w, v_slope, d_v])

    return f, jac, fp, p


N_HYBRID = 16
T_HYB = np.array([1.0, 2.0, 3.0, 4.0])
W_HYB = np.random.default_rng(1).normal(size=(len(T_HYB), N_HYBRID))
X0_HYB = np.full(N_HYBRID, 0.5)
TOL = {"rtol": 1e-6, "atol": 1e-9}


def grad_fd(f, jac, fp, p):
    def loss(p):
        sol = solve_ivp(
            lambda t, x: f(x, p), (0, T_HYB[-1]), X0_HYB, t_eval=T_HYB, **TOL
        )
        return np.sum(W_HYB * sol.y.T)

    return central_difference(loss, p, h=1e-4)


def grad_forward(f, jac, fp, p):
    n, m = N_HYBRID, len(p)

    def rhs(t, z):
        x, s = z[:n], z[n:].reshape(n, m)
        return np.concatenate([f(x, p), (jac(x, p) @ s + fp(x, p)).ravel()])

    z0 = np.concatenate([X0_HYB, np.zeros(n * m)])
    sol = solve_ivp(rhs, (0, T_HYB[-1]), z0, t_eval=T_HYB, **TOL)
    s = sol.y[n:].T.reshape(len(T_HYB), n, m)
    return np.einsum("ki,kij->j", W_HYB, s)


def grad_adjoint(f, jac, fp, p):
    fwd = solve_ivp(
        lambda t, x: f(x, p), (0, T_HYB[-1]), X0_HYB, dense_output=True, **TOL
    )
    n = N_HYBRID

    def backward_rhs(t, z):
        x, lam = fwd.sol(t), z[:n]
        return np.concatenate([-jac(x, p).T @ lam, -fp(x, p).T @ lam])

    z = np.concatenate([W_HYB[-1], np.zeros(len(p))])
    bounds = np.concatenate([[0.0], T_HYB])
    for i in range(len(T_HYB) - 1, -1, -1):
        z = solve_ivp(backward_rhs, (bounds[i + 1], bounds[i]), z, **TOL).y[:, -1]
        if i > 0:
            z[:n] += W_HYB[i - 1]
    return z[n:]


def best_time(fun, *args, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fun(*args)
        times.append(time.perf_counter() - start)
    return min(times)


widths = [1, 2, 4, 8, 16, 32, 64, 128]
timings = []
for n_hidden in widths:
    f, jac, fp, p = make_hybrid(N_HYBRID, n_hidden)
    row = {"m": len(p)}
    row["adjoint"] = best_time(grad_adjoint, f, jac, fp, p)
    row["forward"] = best_time(grad_forward, f, jac, fp, p)
    if len(p) <= 300:  # beyond this, finite differences take too long to build
        row["finite differences"] = best_time(grad_fd, f, jac, fp, p, repeats=1)
    timings.append(row)

f, jac, fp, p = make_hybrid(N_HYBRID, 4)
g_fd, g_fw, g_adj = (g(f, jac, fp, p) for g in (grad_fd, grad_forward, grad_adjoint))
scale = np.abs(g_fw).max()
assert np.abs(g_adj - g_fw).max() < 1e-3 * scale
assert np.abs(g_fd - g_fw).max() < 1e-3 * scale
timings = pd.DataFrame(timings).set_index("m")

# %%
# | label: fig-cost
# | fig-cap: "Wall time for the gradient of one loss on $\\dot x = -x + V \\tanh(Wx + b)$ with $n = 16$ states, against the number of parameters $m$ (hand-written SciPy implementations, explicit Runge–Kutta, same tolerances). Finite differences grow linearly from the start. Forward sensitivities grow once the $nm$ sensitivity states outweigh the solver's fixed overhead. The adjoint grows only slowly, through the $m$ quadratures."
fig, ax = plt.subplots(figsize=(6, 3.5))
styles = {
    "finite differences": ("0.4", "^"),
    "forward": (TANGENT, "s"),
    "adjoint": (COTANGENT, "o"),
}
for name, (colour, marker) in styles.items():
    series = timings[name].dropna()
    ax.loglog(series.index, series, marker=marker, color=colour, label=name)
ax.set(xlabel="parameters $m$", ylabel="wall time / s")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The absolute numbers depend on the implementation, but the shape doesn't.
# For a handful of parameters, all three methods are cheap, and forward
# sensitivities have the advantage of also giving the full $S(t)$. MxlPy's
# `method="auto"` therefore uses forward sensitivities for time courses
# until the number of variables times the number of parameters reaches
# `adjoint_sensitivities.ADJOINT_THRESHOLD`, a crossover measured on models
# like this one. Beyond that it uses adjoints. With `Native` it always uses
# the discrete adjoint, which runs entirely in compiled code.
#
# There is one important exception. Least-squares methods such as
# Levenberg–Marquardt need the Jacobian of the *residual vector*, one row
# per data point, not the gradient of a scalar. That is the many-outputs
# case where forward sensitivities win, so MxlPy computes residual Jacobians
# with them.
#
# ## Steady states {#sec-ss-sens}
#
# At a steady state, sensitivities need no integration at all. Differentiate
# $f(x^*(p), p) = 0$ with respect to $p$. By the implicit function theorem,
#
# $$
# J \, \frac{\partial x^*}{\partial p} = -\frac{\partial f}{\partial p},
# $$ {#eq-ift}
#
# one linear system with $m$ right-hand sides. The adjoint version again
# swaps the order: for a scalar $g(x^*)$, solve $J^\top \mu = \nabla g$ once
# and read off $\mathrm{d}g / \mathrm{d}p = -\mu^\top \partial f / \partial p$,
# one linear solve for all parameters.
#
# The catch is the one we met in @sec-singular-jacobian: conservation laws
# make $J$ singular, so @eq-ift has no unique solution. Physically, the
# steady state also depends on the pool sizes, which come from the initial
# values. MxlPy adds the conservation laws $L x^* = L x_0$ to the system,
# which makes it uniquely solvable and turns initial values into valid
# sensitivity targets. Here is the kinase model from @sec-models, with
# sensitivities of every species with respect to every parameter and to the
# initial ATP:


# %%
def kinase_model() -> Model:
    return (
        Model()
        .add_parameters({"k_in": 1.0, "k1": 1.0, "vmax": 2.0, "km": 0.5, "k3": 1.0})
        .add_variables({"S": 0.0, "P": 0.0, "ATP": 2.0, "ADP": 0.0})
        .add_reaction("v_in", fns.constant, args=["k_in"], stoichiometry={"S": 1})
        .add_reaction(
            "v1",
            fns.mass_action_2s,
            args=["S", "ATP", "k1"],
            stoichiometry={"S": -1, "ATP": -1, "P": 1, "ADP": 1},
        )
        .add_reaction(
            "v2",
            fns.michaelis_menten_1s,
            args=["P", "vmax", "km"],
            stoichiometry={"P": -1},
        )
        .add_reaction(
            "v3",
            fns.mass_action_1s,
            args=["ADP", "k3"],
            stoichiometry={"ADP": -1, "ATP": 1},
        )
    )


wrt = ["k_in", "k1", "vmax", "km", "k3", "ATP"]
species = ["S", "P", "ATP", "ADP"]
ss = forward_sensitivities.steady_state(kinase_model(), wrt).unwrap_or_err()
ss_table = pd.DataFrame({k: ss.derivatives[k].iloc[0][species] for k in wrt})
ss_table.round(3)

# %% [markdown]
# The rows are species, the columns the parameters and the initial ATP. The
# steady state we computed by hand in @sec-models ($S^* = 1$, $P^* = 0.5$,
# $\mathrm{ATP}^* = \mathrm{ADP}^* = 1$) explains every entry. For example,
# the flux is fixed by the inflow, so $P^*$ depends only on $k_\mathrm{in}$ and
# the Michaelis–Menten parameters. Adding ATP initially enlarges the pool,
# and since $\mathrm{ADP}^* = k_\mathrm{in} / k_3$ is fixed, all of the extra
# ends up as ATP. That in turn lowers $S^* = k_\mathrm{in} / (k_1
# \mathrm{ATP}^*)$.
#
# The adjoint version gives one row of this table from one linear solve:

# %%
adj = adjoint_sensitivities.steady_state(
    kinase_model(), pd.Series({"S": 1.0}), wrt
).unwrap_or_err()
print(adj.gradient.round(3).to_dict())
assert np.allclose(adj.gradient[wrt].to_numpy(), ss_table.loc["S"].to_numpy())

# %% [markdown]
# Scaled by $p / x^*$, these steady-state sensitivities are the *response
# coefficients* of metabolic control analysis (@sec-mca), which splits them further
# into elasticities and control coefficients.
#
# ## Sensitivities in MxlPy
#
# Two modules cover everything in this chapter. `mxlpy.forward_sensitivities`
# returns the full $S(t)$ (or $\partial x^* / \partial p$).
# `mxlpy.adjoint_sensitivities` returns gradients $\sum_i w_i^\top S(t_i)$
# for given cotangents. Both differentiate the model symbolically: MxlPy
# converts the rate functions to sympy and generates code for $J$,
# $\partial f / \partial p$ and their transposed products. The forward
# sensitivities of the chain agree with the closed form, and the adjoint
# gradient with our hand-written continuous adjoint:

# %%
sens = forward_sensitivities.time_course(
    chain_model(), t, ["k1", "k2", "x"]
).unwrap_or_err()
print("method:", sens.method)
s_mxlpy = np.stack(
    [sens.derivatives[k].loc[:, ["x", "y"]].to_numpy() for k in ("k1", "k2")], axis=-1
)
assert np.abs(s_mxlpy - chain_exact_sens(t, P_CHAIN)).max() < 1e-5

res = adjoint_sensitivities.time_course(
    chain_model(), cotangents, ["k1", "k2", "x", "y"], method="continuous_adjoint"
).unwrap_or_err()
print(res.gradient.round(6).to_dict())
assert np.allclose(res.gradient[["k1", "k2"]].to_numpy(), grad_p_ca, atol=1e-4)
assert np.allclose(res.gradient[["x", "y"]].to_numpy(), grad_x0_ca, atol=1e-4)

# %% [markdown]
# In a fit, the cotangents come from the loss, which needs the simulation
# first. A *pullback* splits the two steps, like `jax.vjp`: simulate once,
# compute the loss and its cotangents from `pullback.simulated`, then call
# the pullback for the gradient, without simulating again.

# %%
target = pd.DataFrame({"x": [1.5, 1.0, 0.5, 0.2]}, index=T_OBS)
pullback = adjoint_sensitivities.time_course_pullback(
    chain_model(), T_OBS, ["k1", "k2"], columns=["x"]
).unwrap_or_err()
residual = pullback.simulated[["x"]] - target
loss = float((residual**2).sum().sum())
print(
    f"loss = {loss:.4f}, gradient:",
    pullback(2 * residual).unwrap_or_err().gradient.round(4).to_dict(),
)

# %% [markdown]
# Which method runs depends on the `method` argument and on the integrator:
#
# | | scipy / Assimulo | `Native` (LLVM or wasm) | `Diffrax` (JAX) |
# |---|---|---|---|
# | finite differences | yes | yes | yes |
# | forward sensitivities | augmented system, solved in Python | augmented system, compiled | finite differences instead (time courses) |
# | discrete adjoint | — | all methods, compiled tape | — |
# | continuous adjoint | yes | yes (compiled for Radau, LSODA) | yes |
# | steady states (IFT and its adjoint) | yes | yes | yes |
# | `method="auto"`, time course | forward below `ADJOINT_THRESHOLD`, adjoint above | discrete adjoint | finite differences below `ADJOINT_THRESHOLD`, adjoint above |
#
# Whatever the integrator, `auto` falls back to finite differences, with a
# one-time warning, when the model can't be differentiated symbolically
# (neural-network surrogates, functions sympy can't parse) or has events. An
# explicitly requested method raises an error instead of falling back.
#
# ## Summary
#
# - Local sensitivities $S = \partial x / \partial p$ are the columns of a
#   Jacobian. Forward methods compute columns (one per parameter), reverse
#   methods rows (one per scalar output).
# - Finite differences are simple but cost $2m$ simulations, and the
#   integrator's tolerance limits their accuracy.
# - Forward sensitivities solve $\dot S = JS + \partial f / \partial p$, an
#   augmented system of $n(1 + m)$ states. They give all of $S(t)$ at once.
# - Reverse mode pulls cotangents back through the transposed step
#   Jacobians. The pairing $\lambda_k^\top \delta x_k$ is constant, which is
#   why one backward pass yields the gradient for every input direction.
#   It needs the forward pass stored: the tape.
# - The discrete adjoint differentiates the solver's own steps and gives the
#   exact gradient of the computed loss. The continuous adjoint solves
#   $\dot\lambda = -J^\top\lambda$ backwards and gives the gradient of the
#   exact solution, up to $O(\mathrm{tol})$.
# - For one loss and many parameters, adjoints win. For many outputs and few
#   parameters (residual Jacobians, Fisher information), forward
#   sensitivities win.
# - At steady states, the implicit function theorem replaces integration.
#   Conservation laws must be added to make it solvable.
#
# **In the MxlPy documentation:** *Forward sensitivities* (time courses,
# steady states, compiled sensitivities with `Native`), *Adjoint gradients*
# (pullbacks, discrete vs continuous adjoints, when adjoints pay off) and
# the gradient options of *Fitting*.
