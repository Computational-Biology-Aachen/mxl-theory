# %% [markdown]
# # Jacobian, steady states and stability {#sec-steady-states}
#
# Many questions about a model are questions about its long-term
# behaviour. Where does the system settle? Does it return there after a
# small disturbance, or does it run off to somewhere else? Does it settle at
# all, or does it oscillate? Steady-state scans, metabolic control analysis
# (@sec-mca) and steady-state sensitivities (@sec-ss-sens) all assume that these
# questions have been answered: that a steady state exists, that we have
# found it, and that it is stable.
#
# This chapter covers the three steps. *Linearisation* turns the
# behaviour near a steady state into a linear problem governed by the
# Jacobian. Its eigenvalues decide *stability*. And there are two ways to
# *find* a steady state in the first place: solve $f(x) = 0$ directly with a
# root finder, or simulate until nothing changes any more. They have
# different strengths, and conservation laws (@sec-conservation) trip up
# the first one in a characteristic way. Multistability and oscillations
# show where each approach reaches its limits. The chapter ends with what
# MxlPy does.
#
# ## Linearisation {#sec-linearisation}
#
# A *steady state* (or fixed point, or equilibrium in the mathematical
# sense) of $\dot x = f(x, p)$ is a point $x^*$ with
#
# $$
# f(x^*, p) = N \, v(x^*, p) = 0 .
# $$ {#eq-ss}
#
# In biochemistry, a steady state is usually not a thermodynamic
# equilibrium: fluxes keep flowing, they only balance (@sec-steady-fluxes).
# Write a state near $x^*$ as $x = x^* + \delta x$ and expand $f$ to first
# order. Since $f(x^*) = 0$,
#
# $$
# \dot{\delta x} = J \, \delta x + O\bigl(\lVert \delta x \rVert^2\bigr),
# \qquad J = \frac{\partial f}{\partial x}\Big|_{x^*} = N \,
# \frac{\partial v}{\partial x}\Big|_{x^*} ,
# $$ {#eq-linearised}
#
# with the Jacobian of @eq-jacobian. Dropping the quadratic term leaves a
# linear ODE with constant coefficients. If $J$ has a basis of
# eigenvectors $u_i$ with eigenvalues $\lambda_i$, its solution is a sum of
# *modes*
#
# $$
# \delta x(t) = \sum_{i=1}^{n} c_i \, e^{\lambda_i t} \, u_i ,
# $$ {#eq-modes}
#
# where the coefficients $c_i$ expand the initial perturbation in the
# eigenbasis. Each mode is one copy of Dahlquist's test equation
# (@eq-dahlquist), the same picture that explained stiffness in
# @sec-stiffness. Here we read it differently: not as a constraint on the
# step size, but as a statement about the model.
#
# - A real eigenvalue $\lambda < 0$ is a mode that decays monotonically with
#   time constant $1 / |\lambda|$.
# - A complex pair $\lambda = \sigma \pm i \omega$ is a mode that rotates in
#   the plane spanned by the real and imaginary parts of its eigenvector,
#   with angular frequency $\omega$, while its amplitude changes as
#   $e^{\sigma t}$: damped oscillations for $\sigma < 0$.
# - Any eigenvalue with positive real part is a mode that grows.
#
# In the long run, the mode with the largest real part dominates. Its real
# part, the *spectral abscissa*
#
# $$
# \alpha(J) = \max_i \operatorname{Re} \lambda_i ,
# $$ {#eq-spectral-abscissa}
#
# sets the asymptotic rate of return, $\lVert \delta x(t) \rVert \sim
# e^{\alpha t}$. The slowest mode determines how long the approach to a
# steady state takes. This will matter when we simulate to steady state.
# (If $J$ is not diagonalisable, polynomial factors $t^k e^{\lambda t}$
# appear, but the growth rate is still set by $\alpha$.)
#
# ## Lyapunov stability {#sec-lyapunov}
#
# @lyapunov1992 made "stable" precise. A steady state $x^*$ is
#
# - **stable** if solutions that start close to $x^*$ stay close: for every
#   $\varepsilon > 0$ there is a $\delta > 0$ with $\lVert x(0) - x^*
#   \rVert < \delta \Rightarrow \lVert x(t) - x^* \rVert < \varepsilon$ for
#   all $t \ge 0$;
# - **asymptotically stable** if it is stable and, in addition, nearby
#   solutions converge to it, $x(t) \to x^*$;
# - **unstable** otherwise.
#
# These definitions are about the nonlinear system, but for most steady
# states the linearisation decides them. Lyapunov's *indirect method*
# states:
#
# 1. If $\alpha(J) < 0$, then $x^*$ is asymptotically stable, and nearby
#    solutions converge exponentially.
# 2. If $\alpha(J) > 0$, then $x^*$ is unstable.
# 3. If $\alpha(J) = 0$, the linearisation does not decide.
#
# A steady state without eigenvalues on the imaginary axis is called
# *hyperbolic*. The Hartman–Grobman theorem [@hartman1960] strengthens the
# first two cases: near a hyperbolic steady state, the nonlinear flow is a
# continuously deformed copy of the linear flow of @eq-linearised. So the
# eigenvalues give not only the stability but the whole qualitative
# picture.
#
# Case 3 really is undecidable from $J$. Both $\dot x = -x^3$ and
# $\dot x = x^3$ have $J = 0$ at $x^* = 0$; the first is asymptotically
# stable and the second unstable. For such *non-hyperbolic* states,
# Lyapunov's *direct method* helps: find a function $V(x)$ that is
# positive except at $x^*$ and decreases along every trajectory,
# $\dot V = \nabla V \cdot f < 0$. Then $x^*$ is asymptotically stable
# ($V = x^2$ works for $\dot x = -x^3$). Finding such a $V$ is an art,
# though, and no general software does it. Non-hyperbolic states are also
# fragile: a small change of a parameter usually moves the critical
# eigenvalue off the axis. They mark the parameter values where the
# behaviour of the model changes qualitatively, its *bifurcations*.
#
# ### Conserved pools
#
# There is one important exception, in which non-hyperbolic steady states
# are not fragile at all. Every conservation law adds an eigenvalue zero
# to the Jacobian (@sec-singular-jacobian), so a model with conserved
# moieties *always* has $\alpha(J) \ge 0$. The zero modes are directions
# in which the pool sizes change. Since the dynamics cannot change a pool,
# a perturbation along such a direction is not undone: it moves the system
# to the steady state that belongs to the perturbed pool. Each steady state
# is one member of a continuous family, parametrised by the pool sizes.
#
# The meaningful question is whether the state is stable *within its
# pool*, and that is decided by the reduced system, whose Jacobian has the
# zero eigenvalues removed. Its eigenvalues are the remaining ones of the
# full $J$ (as we saw for the kinase model in @sec-singular-jacobian). In
# practice, either reduce the model or drop as many eigenvalues closest to
# zero as there are conservation laws before computing $\alpha$.
#
# ## Classification in two dimensions {#sec-classification}
#
# In two dimensions, the eigenvalues follow from the trace
# $\tau = \operatorname{tr} J$ and the determinant
# $\Delta = \det J$:
#
# $$
# \lambda_{1,2} = \frac{\tau \pm \sqrt{\tau^2 - 4 \Delta}}{2} .
# $$ {#eq-trace-det}
#
# This divides the $(\tau, \Delta)$ plane into regions with the same
# qualitative behaviour [@strogatz2018]. For $\Delta < 0$, the eigenvalues
# are real with opposite signs: a *saddle*, which is unstable. For
# $\Delta > 0$, both eigenvalues have the sign of $\tau$, so the state is
# stable for $\tau < 0$ and unstable for $\tau > 0$. Above the parabola
# $\Delta = \tau^2 / 4$ the eigenvalues are complex and trajectories
# *spiral*; below it they are real and trajectories approach or leave
# along straight eigendirections, a *node*. On the line $\tau = 0$ with
# $\Delta > 0$ lies the non-hyperbolic *centre*, purely imaginary
# eigenvalues with closed orbits around $x^*$.

# %%
#| label: fig-trace-det
#| fig-cap: "Left: the trace–determinant plane. The parabola $\\Delta = \\tau^2/4$ separates nodes (real eigenvalues) from spirals (complex eigenvalues); the left half-plane with $\\Delta > 0$ is stable. Right: phase portraits of the four linear systems marked on the left, with the eigenvector directions of real eigenvalues dashed. The centre sits exactly on the boundary between stable and unstable spirals."
import matplotlib.pyplot as plt
import numpy as np

EXAMPLES = {
    "stable node": np.array([[-1.5, 0.5], [0.5, -1.0]]),
    "stable spiral": np.array([[-0.3, 1.0], [-1.0, -0.3]]),
    "saddle": np.array([[0.5, 1.0], [1.0, -0.5]]),
    "centre": np.array([[0.0, 1.0], [-1.0, 0.0]]),
}

fig, axs = plt.subplot_mosaic(
    [["plane", "stable node", "stable spiral"], ["plane", "saddle", "centre"]],
    figsize=(8, 4.5),
    width_ratios=[1.6, 1, 1],
    layout="constrained",
)
ax = axs["plane"]
tau = np.linspace(-3, 3, 200)
ax.plot(tau, tau**2 / 4, color="black", lw=1)
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="black", lw=1, ls=":")
for text, xy in (
    ("stable\nspiral", (-1.2, 2.2)),
    ("unstable\nspiral", (1.2, 2.2)),
    ("stable\nnode", (-2.3, 0.4)),
    ("unstable\nnode", (2.3, 0.4)),
    ("saddle", (0, -0.9)),
):
    ax.text(*xy, text, ha="center", va="center", fontsize=8, color="0.3")
for i, (name, a) in enumerate(EXAMPLES.items()):
    ax.plot(np.trace(a), np.linalg.det(a), "o", color=f"C{i}")
    ax.annotate(
        name,
        (np.trace(a), np.linalg.det(a)),
        textcoords="offset points",
        xytext=(5, -12) if name == "centre" else (5, 4),
        fontsize=8,
        color=f"C{i}",
    )
ax.set(xlabel=r"trace $\tau$", ylabel=r"determinant $\Delta$", xlim=(-3, 3))
ax.set_ylim(-1.5, 3)

grid = np.linspace(-1, 1, 25)
gx, gy = np.meshgrid(grid, grid)
for i, (name, a) in enumerate(EXAMPLES.items()):
    ax = axs[name]
    u = a[0, 0] * gx + a[0, 1] * gy
    v = a[1, 0] * gx + a[1, 1] * gy
    ax.streamplot(gx, gy, u, v, color=f"C{i}", density=0.7, linewidth=0.8)
    eigvals, eigvecs = np.linalg.eig(a)
    if np.all(np.isreal(eigvals)):
        for vec in eigvecs.real.T:
            ax.plot([-vec[0], vec[0]], [-vec[1], vec[1]], "k--", lw=0.8)
    ax.plot(0, 0, "ko", ms=3)
    ax.set(title=name, xticks=[], yticks=[], xlim=(-1, 1), ylim=(-1, 1))
    ax.title.set_fontsize(9)
plt.show()

# %% [markdown]
# In more dimensions there is no such simple picture, but the same
# vocabulary carries over to each eigenvalue or complex pair: the state is a
# (stable or unstable) node if all eigenvalues are real, a spiral (or
# *focus*) if some are complex, and a saddle if the real parts have mixed
# signs.
#
# ## Finding steady states {#sec-finding}
#
# @eq-ss is a system of $n$ nonlinear equations in $n$ unknowns. There are
# two fundamentally different ways to solve it.
#
# ### Root finding with Newton's method {#sec-newton}
#
# Newton's method replaces $f$ by its linearisation at the current iterate
# $x_k$ and jumps to the root of that:
#
# $$
# J(x_k) \, \Delta x_k = -f(x_k), \qquad x_{k+1} = x_k + \Delta x_k .
# $$ {#eq-newton}
#
# Close to a root with non-singular $J$, it converges *quadratically*: the
# number of correct digits roughly doubles with every iteration. Far from
# a root, it can overshoot, jump to negative concentrations, or diverge.
# Robust implementations therefore damp the step, $x_{k+1} = x_k + s_k
# \Delta x_k$ with $s_k \in (0, 1]$, or restrict it to a trust region
# [@deuflhard2011]. SciPy's `scipy.optimize.root` offers several such
# variants.
#
# Conservation laws break @eq-newton. With $L N = 0$, the Jacobian is
# singular at *every* point (@eq-rank), so the linear system has either no
# solution or infinitely many. Worse, the root is not unique: every pool
# size has its own steady state, and $f(x) = 0$ alone does not say which
# one we want. Here is what a black-box root finder does with the kinase
# model from @sec-models, whose steady state for the pool
# $[\mathrm{ATP}] + [\mathrm{ADP}] = 2$ we know:
# $(S, P, \mathrm{ATP}, \mathrm{ADP})^* = (1, 0.5, 1, 1)$.

# %%
from scipy.optimize import root

# species (S, P, ATP, ADP), reactions (v_in, v1, v2, v3), see @eq-stoich
N = np.array(
    [
        [1, -1, 0, 0],
        [0, 1, -1, 0],
        [0, -1, 0, 1],
        [0, 1, 0, -1],
    ],
    dtype=float,
)
K_IN, K1, VMAX, KM, K3 = 1.0, 1.0, 2.0, 0.5, 1.0
X_SS = np.array([1.0, 0.5, 1.0, 1.0])


def kinase_rhs(x: np.ndarray) -> np.ndarray:
    s, p, atp, adp = x
    return N @ np.array([K_IN, K1 * s * atp, VMAX * p / (KM + p), K3 * adp])


def kinase_jac(x: np.ndarray) -> np.ndarray:
    s, p, atp, adp = x
    dv_dx = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [K1 * atp, 0.0, K1 * s, 0.0],
            [0.0, VMAX * KM / (KM + p) ** 2, 0.0, 0.0],
            [0.0, 0.0, 0.0, K3],
        ]
    )
    return N @ dv_dx


guess = np.array([0.5, 0.2, 3.0, 0.5])
for method in ("hybr", "lm"):
    sol = root(kinase_rhs, guess, jac=kinase_jac, method=method)
    print(
        f"{method}: success={sol.success}, x* = {sol.x.round(4)}, "
        f"ATP + ADP = {sol.x[2] + sol.x[3]:.4f}"
    )

# %% [markdown]
# Both solvers report success, and both are right: these *are* steady
# states. But neither is the one we wanted. Their pools are set by the
# initial guess and by the path each solver happened to take, not by the
# model's initial conditions.
#
# The fix follows from @sec-conservation. Each conservation law makes one
# row of $f$ redundant: here $f_\mathrm{ADP} = -f_\mathrm{ATP}$. Replacing
# the redundant rows by the conservation laws themselves gives a square
# system
#
# $$
# F(x) = \begin{pmatrix} f_\mathrm{ind}(x) \\ L x - T \end{pmatrix} = 0,
# \qquad T = L x_0 ,
# $$ {#eq-augmented}
#
# where $f_\mathrm{ind}$ are $\operatorname{rank} N$ linearly independent
# rows of $f$, and the totals $T$ come from the initial conditions. Its
# Jacobian stacks the corresponding rows of $J$ on top of $L$, and is
# non-singular at a hyperbolic steady state. This is equivalent to
# eliminating the dependent variables as in @sec-singular-jacobian; it only
# keeps all of $x$ as unknowns. A hand-written Newton iteration on
# @eq-augmented shows the quadratic convergence:

# %%
L = np.array([[0.0, 0.0, 1.0, 1.0]])
TOTAL = 2.0


def augmented(x: np.ndarray) -> np.ndarray:
    return np.concatenate([kinase_rhs(x)[:3], L @ x - TOTAL])


def augmented_jac(x: np.ndarray) -> np.ndarray:
    return np.vstack([kinase_jac(x)[:3], L])


x = guess.copy()
newton_residuals = [np.linalg.norm(augmented(x))]
while newton_residuals[-1] > 1e-14 and len(newton_residuals) < 20:
    x = x + np.linalg.solve(augmented_jac(x), -augmented(x))
    newton_residuals.append(np.linalg.norm(augmented(x)))
print("x* =", x.round(10))
print("residuals:", " ".join(f"{r:.1e}" for r in newton_residuals))

# %% [markdown]
# After the first step, the residual is roughly squared at every step until
# it hits round-off. Each iteration costs one Jacobian and one linear solve.
#
# ### Simulating to steady state {#sec-simulate-ss}
#
# The second way is to integrate the ODE from the initial conditions until
# it stops changing. This automatically respects the conservation laws:
# the pools are fixed by the initial conditions, exactly as in the real
# system. It also needs no good initial guess. If the trajectory converges,
# it converges to a steady state that is reachable from where the system
# started, which is usually the one we care about.
#
# The price is speed. Near the end, the distance to $x^*$ shrinks like
# $e^{\alpha t}$ (@eq-spectral-abscissa), with $\alpha$ taken over the
# non-zero eigenvalues. To reduce an initial distance $d_0$ to a tolerance
# $\epsilon$ takes a time of about
#
# $$
# t_\epsilon \approx \frac{\ln(d_0 / \epsilon)}{|\alpha|} ,
# $$ {#eq-time-to-ss}
#
# so convergence is only *linear*: every digit costs the same time
# $\ln 10 / |\alpha|$. A model with a slow mode (a large pool that
# fills slowly, a slow gene-expression step) takes correspondingly long,
# and a stiff solver is needed if there are also fast modes (@sec-stiffness).
# @fig-convergence compares the two approaches on the kinase model.

# %%
#| label: fig-convergence
#| fig-cap: "Convergence to the steady state of the kinase model. Left: Newton's method on the augmented system (@eq-augmented) reduces the residual quadratically, after a few iterations to get close. Right: the distance to $x^*$ while simulating from $x_0 = (0, 0, 2, 0)$. It eventually decays at the rate set by the spectral abscissa $\\alpha$ of the non-zero eigenvalues (dashed slope $e^{\\alpha t}$), so every digit costs the same simulated time."
from scipy.integrate import solve_ivp

eigvals = np.linalg.eigvals(kinase_jac(X_SS))
alpha = np.sort(eigvals.real)[-2]  # skip the zero eigenvalue of the ATP + ADP pool
print("eigenvalues:", np.sort_complex(eigvals).round(4), f"alpha = {alpha:.4f}")

t_eval = np.linspace(0, 70, 400)
traj = solve_ivp(
    lambda t, x: kinase_rhs(x),
    (0, t_eval[-1]),
    [0.0, 0.0, 2.0, 0.0],
    method="Radau",
    jac=lambda t, x: kinase_jac(x),
    t_eval=t_eval,
    rtol=1e-12,
    atol=1e-14,
)
distance = np.linalg.norm(traj.y.T - X_SS, axis=1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
ax1.semilogy(newton_residuals, "o-")
ax1.set(xlabel="Newton iteration", ylabel=r"residual $\|F(x_k)\|$")
ax2.semilogy(t_eval, distance, label="simulation")
ax2.semilogy(
    t_eval, distance[100] * np.exp(alpha * (t_eval - t_eval[100])), "k--", lw=1
)
ax2.set(xlabel="time", ylabel=r"distance $\|x(t) - x^*\|$", ylim=(1e-13, 10))
plt.show()

# %% [markdown]
# The two methods are less different than they look. An implicit Euler
# step from $x_k$ with step size $h$, linearised once, solves
# $(I - h J) \Delta x = h f(x_k)$, the linear system of @eq-newton-matrix.
# Divide by $h$ and let $h \to \infty$: the step becomes the Newton step
# @eq-newton. *Pseudo-transient continuation* exploits this [@kelley1998].
# It starts with small steps, which follow the dynamics and are robust far
# from the steady state, and increases $h$ as the residual falls, which
# turns the iteration into Newton's method near the end. The conservation
# laws stay intact along the way, because every step is a step of the
# dynamics.
#
# ## Multiple steady states {#sec-multistability}
#
# Nonlinear models can have several steady states for the same parameters.
# A gene that activates its own expression is the classic example. With
# a basal rate $k_0$, cooperative self-activation and linear degradation,
#
# $$
# \dot x = f(x) = k_0 + \frac{x^2}{1 + x^2} - d \, x ,
# $$ {#eq-autoactivation}
#
# the sigmoidal production can intersect the degradation line three times.
# In one dimension, $J = f'(x^*)$, so a steady state is stable where $f$
# crosses zero from above, and unstable where it crosses from below.

# %%
#| label: fig-bistable
#| fig-cap: "The self-activating gene (@eq-autoactivation) with $k_0 = 0.02$ and $d = 0.4$. Left: $f(x)$ has three roots; the outer two are stable (filled), the middle one is unstable (open). Right: simulations from different initial values end in one of the two stable states. The unstable state (dotted) is the boundary between the two basins of attraction; no simulation ends there."
from scipy.optimize import brentq

K0, D = 0.02, 0.4


def autoactivation(x: np.ndarray) -> np.ndarray:
    return K0 + x**2 / (1 + x**2) - D * x


def autoactivation_slope(x: float) -> float:
    return 2 * x / (1 + x**2) ** 2 - D


x_grid = np.linspace(0, 2.6, 500)
sign_changes = np.flatnonzero(np.diff(np.sign(autoactivation(x_grid))))
roots = [brentq(autoactivation, x_grid[i], x_grid[i + 1]) for i in sign_changes]
for r in roots:
    print(f"x* = {r:.4f}, J = f'(x*) = {autoactivation_slope(r):+.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
ax1.plot(x_grid, autoactivation(x_grid))
ax1.axhline(0, color="black", lw=0.8)
for r in roots:
    stable = autoactivation_slope(r) < 0
    ax1.plot(r, 0, "o", color="C0", mfc="C0" if stable else "white", zorder=3)
ax1.set(xlabel="$x$", ylabel=r"$\dot x = f(x)$")

t_eval = np.linspace(0, 25, 200)
for x0 in np.linspace(0, 2.6, 14):
    traj = solve_ivp(lambda t, x: autoactivation(x), (0, 25), [x0], t_eval=t_eval)
    ax2.plot(t_eval, traj.y[0], color="C0" if x0 < roots[1] else "C1", lw=1)
ax2.axhline(roots[1], color="black", ls=":", lw=1)
ax2.set(xlabel="time", ylabel="$x$")
plt.show()

# %% [markdown]
# This shows the main structural difference between the two ways of
# finding steady states:
#
# - **Simulation** finds only *stable* states, and which one it finds
#   depends on the initial conditions. That is often what we want, since
#   it is what the real system would do. But it can silently answer a
#   different question than intended: a scan that starts every simulation
#   from the same initial conditions never sees the other branch.
# - **Root finding** finds stable and unstable states alike, and which one
#   it finds depends on the initial guess. Stability must then be checked
#   separately via the eigenvalues. Finding *all* steady states would
#   need many starting points, or methods beyond plain Newton
#   (homotopy continuation, or for polynomial rate laws, algebraic
#   elimination).
#
# ## Oscillations {#sec-oscillations}
#
# A steady state can exist and be unstable, with nothing else to converge
# to. Then the system may oscillate forever on a *limit cycle*. Sel'kov's
# model of glycolytic oscillations [@selkov1968] is a minimal example. In
# the dimensionless form of @strogatz2018, ADP ($x$) activates the
# phosphofructokinase step that converts F6P ($y$) into it:
#
# $$
# \begin{aligned}
# \dot x &= -x + a y + x^2 y , \\
# \dot y &= b - a y - x^2 y .
# \end{aligned}
# $$ {#eq-selkov}
#
# The unique steady state is $x^* = b$, $y^* = b / (a + b^2)$. Its
# Jacobian has
#
# $$
# \tau = -\frac{b^4 + (2a - 1) b^2 + a + a^2}{a + b^2}, \qquad \Delta = a +
# b^2 > 0 ,
# $$ {#eq-selkov-trace-det}
#
# so by @fig-trace-det the steady state is never a saddle, and the sign of
# $\tau$ decides its stability. As $b$ decreases, $\tau$ changes sign and
# a complex pair of eigenvalues crosses the imaginary axis. This is a
# *Hopf bifurcation*. Beyond it, trajectories spiral away from $x^*$. In
# two dimensions, the Poincaré–Bendixson theorem then guarantees a limit
# cycle, provided the trajectories stay in a bounded region, which they do
# here [@strogatz2018].
#
# We build the model in MxlPy so that the same model serves the MxlPy
# section below. The three reactions are the supply of $y$, the
# phosphofructokinase step and the removal of $x$:

# %%
from mxlpy import Model, Simulator, fns
from mxlpy import plot as mxlplot


def pfk(x: float, y: float, a: float) -> float:
    return a * y + x**2 * y


def selkov(b: float) -> Model:
    return (
        Model()
        .add_parameters({"a": 0.08, "b": b, "k_out": 1.0})
        .add_variables({"x": 0.5, "y": 0.5})
        .add_reaction("v_in", fns.constant, args=["b"], stoichiometry={"y": 1})
        .add_reaction(
            "v_pfk", pfk, args=["x", "y", "a"], stoichiometry={"y": -1, "x": 1}
        )
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["x", "k_out"], stoichiometry={"x": -1}
        )
    )


def selkov_steady_state(a: float, b: float) -> dict[str, float]:
    return {"x": b, "y": b / (a + b**2)}


# %%
#| label: fig-selkov
#| fig-cap: "Phase portraits of Sel'kov's model (@eq-selkov) with $a = 0.08$. Left: for $b = 1.2$ the steady state (black dot) is a stable spiral, and all trajectories wind into it. Right: for $b = 0.6$ it is an unstable spiral. Trajectories from inside and outside approach the same closed orbit, a stable limit cycle. Arrows show the vector field."
fig, axs = plt.subplots(1, 2, figsize=(7, 3.4), layout="constrained")
for ax, b in zip(axs, (1.2, 0.6), strict=True):
    mxlplot.trajectories_2d(
        selkov(b),
        x1=("x", np.linspace(0.05, 2.5, 15)),
        x2=("y", np.linspace(0.05, 3.0, 15)),
        ax=ax,
    )
    ss = selkov_steady_state(0.08, b)
    for x0, y0 in ((ss["x"] + 0.05, ss["y"]), (0.1, 2.8), (2.4, 0.2)):
        variables, _ = (
            Simulator(selkov(b), y0={"x": x0, "y": y0})
            .simulate(60, steps=3000)
            .get_result()
            .unwrap_or_err()
        )
        ax.plot(variables["x"], variables["y"], lw=1)
    ax.plot(ss["x"], ss["y"], "ko", ms=4)
    ax.set(title=f"$b = {b}$", xlabel="ADP $x$", ylabel="F6P $y$")
plt.show()

# %% [markdown]
# For $b = 0.6$ the steady state still exists, and Newton's method would
# find it as easily as for $b = 1.2$. Simulation never converges: whatever
# the stopping criterion, it is not met. Unstable steady states are not
# irrelevant, though. They organise the dynamics: here, the state at the
# centre of the limit cycle; in @fig-bistable, the threshold between two
# basins of attraction.
#
# ## Steady states and stability in MxlPy {#sec-ss-mxlpy}
#
# **The Jacobian.** MxlPy computes Jacobians symbolically. It converts the
# rate functions to sympy, differentiates each reaction and derived
# quantity with respect to its direct arguments, propagates the
# derivatives through the model graph with the chain rule, and compiles the
# non-zero entries into a numeric function of time and state
# (`mxlpy.symbolic.jacobian_fn`). Parameters stay arguments, so the
# function remains valid when parameter values change. The `Simulator`
# passes the same function to the stiff integrators (@eq-newton-matrix).
# For the kinase model, it reproduces our hand-written Jacobian exactly:

# %%
from mxlpy.symbolic import jacobian_fn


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


model = kinase_model()
print(model.get_variable_names())
jac_mxlpy = jacobian_fn(model)(0.0, X_SS)
print(jac_mxlpy)
assert np.allclose(jac_mxlpy, kinase_jac(X_SS))

# %% [markdown]
# **Finding steady states.** MxlPy finds steady states by simulation
# (@sec-simulate-ss), not by root finding. `Simulator.simulate_to_steady_state`
# integrates in segments and stops when the state changes by less than
# `tolerance` (default $10^{-6}$, in the Euclidean norm, optionally
# relative to the state with `rel_norm=True`) across one segment. The
# `Scipy` and `Native` integrators use segments of 100 time units and
# give up after 1000 of them. `Assimulo`, `Sundials` and `Diffrax`
# integrate to the end times $10^3$, $10^6$ and $10^9$ and compare the last
# two output points of each run. Either way the result is a `Result`, which holds
# the steady state or an error such as `NoSteadyState`. Since simulation
# carries the initial conditions along, conservation laws need no special
# treatment, and the kinase model lands on the steady state of its pool:

# %%
sim = Simulator(kinase_model()).simulate_to_steady_state().get_result().unwrap_or_err()
x_star = sim.get_new_y0()
print({k: round(float(v), 8) for k, v in x_star.items()})
print(f"|f(x*)| = {np.linalg.norm(model.get_right_hand_side(x_star)):.1e}")

# %% [markdown]
# The criterion measures the *change* over a segment, not the residual
# $f(x)$. By @eq-modes, the change over a segment of length $\Delta t$ is
# about $(1 - e^{\alpha \Delta t})$ times the remaining distance. For
# modes much slower than the segment, $|\alpha| \Delta t \ll 1$, the
# remaining distance at the stop can thus be a factor $1 / (|\alpha|
# \Delta t)$ larger than the tolerance. For models with very slow modes,
# check the residual as above, or rescale time.
#
# **Stability.** `mca.steady_state_stability` evaluates the Jacobian at a
# given state, computes its eigenvalues, and classifies the state by the
# signs of their real and imaginary parts (with a threshold of $10^{-10}$
# for "zero"), in the vocabulary of @sec-classification. It applies the
# full Jacobian, so conservation laws show up as a zero eigenvalue
# (@sec-lyapunov), and the state is reported as non-hyperbolic:

# %%
from mxlpy import mca

stability = mca.steady_state_stability(kinase_model(), x_star)
print(stability.classification, np.sort_complex(stability.eigenvalues).round(4))

# %% [markdown]
# For stability within the pool, analyse the reduced model of
# @sec-singular-jacobian, in which ADP is a derived quantity:


# %%
def moiety(x: float, total: float) -> float:
    return total - x


reduced = (
    kinase_model()
    .remove_variable("ADP")
    .add_parameter("A_total", 2.0)
    .add_derived("ADP", moiety, args=["ATP", "A_total"])
)
stability = mca.steady_state_stability(
    reduced, {k: v for k, v in x_star.items() if k != "ADP"}
)
print(stability.classification, np.sort_complex(stability.eigenvalues).round(4))

# %% [markdown]
# MxlPy's model quality report (`mxlpy.qa`) applies the other remedy: it
# drops as many eigenvalues closest to zero as there are conservation laws
# before computing stiffness ratios (@sec-mxlpy-integrators).
#
# **Oscillations.** Without further information, simulating Sel'kov's
# model with $b = 0.6$ to steady state would integrate all 1000 segments,
# $10^5$ time units, before returning `NoSteadyState`. An *oscillation
# detector* stops much earlier. `detect_oscillations` looks for a
# significant secondary peak in the autocorrelation of each variable
# within a segment; `detect_oscillations_scipy` counts prominent peaks
# instead. Both return an `OscillationDetected` error, with the
# oscillating variables and an estimate of the period:

# %%
from mxlpy.integrators import detect_oscillations
from mxlpy.types import OscillationDetected

for b in (1.2, 0.6):
    result = (
        Simulator(selkov(b))
        .simulate_to_steady_state(oscillation_detector=detect_oscillations)
        .get_result()
    )
    stability = mca.steady_state_stability(selkov(b), selkov_steady_state(0.08, b))
    print(
        f"b = {b}: {stability.classification}, eigenvalues",
        stability.eigenvalues.round(3),
    )
    match result.value:
        case OscillationDetected() as err:
            print(
                f"  {type(err).__name__}: species {err.oscillating_species}, period {err.period:.2f}"
            )
        case sim:
            y_ss = sim.get_new_y0()
            print("  steady state", {k: round(float(v), 4) for k, v in y_ss.items()})

# %% [markdown]
# The error message says that no steady state exists. Strictly, one
# does, it is just unstable; the stability classification at the
# analytical steady state shows it. The period estimate is close to
# $2\pi / \omega$ of the eigenvalues at the Hopf bifurcation, though on a
# limit cycle far from it the two need not agree.
#
# **Steady states without dynamics.** Sometimes the steady state is known
# in closed form, and then nothing needs to be solved at all. For the
# kinase model, the flux $k_\mathrm{in}$ fixes
# $\mathrm{ADP}^* = k_\mathrm{in} / k_3$, the pool gives
# $\mathrm{ATP}^* = T - \mathrm{ADP}^*$, and then
# $S^* = k_\mathrm{in} / (k_1 \mathrm{ATP}^*)$ and
# $P^* = K_m k_\mathrm{in} / (V_\mathrm{max} - k_\mathrm{in})$
# (@sec-steady-fluxes). A `SteadyStateModelBuilder` holds only parameters
# and derived quantities, and is *evaluated* instead of simulated:

# %%
from mxlpy import SteadyStateModelBuilder


def ratio(a: float, b: float) -> float:
    return a / b


def difference(a: float, b: float) -> float:
    return a - b


def s_star(k_in: float, k1: float, atp: float) -> float:
    return k_in / (k1 * atp)


def p_star(k_in: float, vmax: float, km: float) -> float:
    return km * k_in / (vmax - k_in)


def kinase_steady_state() -> SteadyStateModelBuilder:
    return (
        SteadyStateModelBuilder()
        .add_parameters(
            {"k_in": 1.0, "k1": 1.0, "vmax": 2.0, "km": 0.5, "k3": 1.0, "A_total": 2.0}
        )
        .add_derived("ADP", ratio, args=["k_in", "k3"])
        .add_derived("ATP", difference, args=["A_total", "ADP"])
        .add_derived("S", s_star, args=["k_in", "k1", "ATP"])
        .add_derived("P", p_star, args=["k_in", "vmax", "km"])
    )


kinase_steady_state().evaluate()

# %% [markdown]
# This agrees with the simulated steady state, at the cost of four
# function calls. Scans, fits and response coefficients accept such a model
# directly. It carries no dynamics, though: it says where the steady state
# is, but not whether it is stable or whether it is reached at all. The
# closed form also hides when the steady state stops existing: for
# $k_\mathrm{in} \ge V_\mathrm{max}$ the inflow exceeds the capacity of
# $v_2$, $P$ grows without bound, and the formula for $P^*$ turns negative.
#
# ## Summary
#
# - Near a steady state, $\dot{\delta x} = J \, \delta x$. The eigenvalues
#   of $J$ are the rates of its modes: real parts set decay or growth,
#   imaginary parts set oscillation frequencies. The spectral abscissa
#   $\alpha(J)$ sets the rate of return.
# - $\alpha < 0$ means asymptotically stable, $\alpha > 0$ unstable.
#   $\alpha = 0$ (non-hyperbolic) is undecided by $J$, except for the zero
#   eigenvalues of conservation laws, which are judged on the reduced
#   system.
# - Newton's method converges quadratically but locally, finds unstable
#   states too, and needs the conservation laws added explicitly
#   (@eq-augmented). Simulation converges linearly at rate $|\alpha|$, finds
#   only stable states, and respects pools automatically.
# - Multistable models have initial-condition-dependent answers;
#   oscillating models have unstable steady states and no convergent
#   simulation.
# - MxlPy computes symbolic Jacobians (`symbolic.jacobian_fn`), finds steady
#   states by simulation (`simulate_to_steady_state`, optionally with an
#   oscillation detector), classifies them (`mca.steady_state_stability`),
#   and evaluates closed-form steady states with `SteadyStateModelBuilder`.
#
# **In the MxlPy documentation:** phase-plane plots (*Stability analysis*),
# algebraic steady-state models with scans, fits and response coefficients
# (*Steady-state models*), and steady-state simulations in *Basics*.
