# %% [markdown]
# # Timescale separation and quasi-steady state {#sec-timescales}
#
# Biochemical networks run on many clocks at once. Binding equilibria settle
# in microseconds, enzyme pools turn over in seconds, and gene expression
# changes over hours. @sec-stiffness showed the numerical side of this: the
# fastest mode sets the step size of explicit solvers, even when nothing
# interesting happens on that timescale. This chapter shows the modelling
# side. If some processes are much faster than others, the fast variables
# are slaved to the slow ones, and the model can be *reduced* to the slow
# variables alone.
#
# This reduction is the quasi-steady-state approximation (QSSA). It is
# older than numerical integration, and most rate laws in common use are
# products of it. The Michaelis–Menten equation (@eq-mm) is the classic
# example. We derive it here as a model reduction, ask when it is valid
# (the answer is less obvious than textbooks suggest), and distinguish it
# from its sibling, the rapid-equilibrium assumption. Finally we see why
# reduction and stiffness are two views of the same thing, and how to build
# reduced models in MxlPy, including QSS surrogates.
#
# ## Fast and slow variables {#sec-singular-perturbation}
#
# Suppose the variables split into slow ones $x$ and fast ones $y$, and the
# ratio of the two timescales is a small number $\varepsilon$. After scaling
# time and concentrations so that all remaining quantities are of order
# one, the model takes the *singularly perturbed* form
#
# $$
# \begin{aligned}
# \dot x &= f(x, y), \\
# \varepsilon \, \dot y &= g(x, y).
# \end{aligned}
# $$ {#eq-singular}
#
# Away from the set where $g = 0$, $\dot y = g / \varepsilon$ is huge, so $y$
# changes quickly while $x$ hardly moves. Setting $\varepsilon = 0$ turns
# the second equation into an algebraic constraint. If it can be solved for
# $y = h(x)$, we get the *reduced model*
#
# $$
# \dot x = f\bigl(x, h(x)\bigr), \qquad g\bigl(x, h(x)\bigr) = 0 .
# $$ {#eq-reduced}
#
# The curve (in general, manifold) $y = h(x)$ is the *slow manifold*. The
# QSSA states that after a short transient the fast variables sit on it, so
# $\dot y \approx 0$ in the sense that $y$ follows $x$ adiabatically. It
# does *not* mean that $y$ is constant.
#
# When is this justified? Tikhonov's theorem [@tikhonov1952] gives
# sufficient conditions. Roughly:
#
# 1. $g(x, y) = 0$ has an isolated root $y = h(x)$;
# 2. this root is *attracting*: all eigenvalues of $\partial g / \partial y$
#    at $y = h(x)$ have negative real parts;
# 3. the initial value $y(0)$ lies in its basin of attraction, for the fast
#    *boundary-layer* system $\mathrm{d}y / \mathrm{d}\tau = g(x(0), y)$ in
#    the fast time $\tau = t / \varepsilon$.
#
# Then, as $\varepsilon \to 0$, the solution of @eq-singular approaches the
# solution of @eq-reduced on any finite time interval, with an error of
# $O(\varepsilon)$ for $x$. The fast variable $y$ is approximated equally
# well after an *initial layer*, a transient of a few multiples of
# $\varepsilon$ during which $y$ travels from $y(0)$ to the slow manifold.
# Geometric singular perturbation theory [@fenichel1979] adds that for
# small $\varepsilon > 0$ there is an invariant slow manifold
# $y = h(x) + O(\varepsilon)$ which attracts nearby trajectories
# exponentially fast. The reduced model is the flow on that manifold at
# leading order.
#
# Two practical points follow. First, $\varepsilon$ is a ratio of
# timescales, and identifying it needs some care with scaling; we will see
# that the obvious candidate can be the wrong one. Second, condition 2 is a
# stability condition. Its link to stiffness is the topic of
# @sec-qss-stiffness.
#
# ## Michaelis–Menten as a model reduction {#sec-mm-qssa}
#
# The mechanism behind Michaelis–Menten kinetics is an enzyme $E$ that binds
# its substrate $S$ reversibly to a complex $C$, which releases the product
# $P$:
#
# $$
# E + S \underset{k_{-1}}{\overset{k_1}{\rightleftharpoons}} C
# \xrightarrow{k_2} E + P .
# $$ {#eq-mm-mechanism}
#
# Enzyme is conserved, $e + c = e_0$, and so is substrate in all its forms,
# $s + c + p = s_0$ (@sec-conservation). With mass action for every step,
# two equations remain:
#
# $$
# \begin{aligned}
# \dot s &= -k_1 (e_0 - c) \, s + k_{-1} c, \\
# \dot c &= k_1 (e_0 - c) \, s - (k_{-1} + k_2) \, c .
# \end{aligned}
# $$ {#eq-mm-full}
#
# The complex is the fast variable. Setting $\dot c = 0$ and solving for $c$
# gives the slow manifold
#
# $$
# c = h(s) = \frac{e_0 \, s}{K_m + s}, \qquad K_m = \frac{k_{-1} + k_2}{k_1},
# $$ {#eq-c-qss}
#
# and inserting it into $\dot s$ yields
#
# $$
# \dot s = -\frac{k_2 \, e_0 \, s}{K_m + s} = -\frac{V_\mathrm{max} \, s}{K_m + s},
# \qquad V_\mathrm{max} = k_2 e_0 .
# $$ {#eq-mm-reduced}
#
# This is @eq-mm, derived by @briggs1925. The reduced model has one
# variable instead of two, and two parameters ($V_\mathrm{max}$, $K_m$)
# instead of four ($k_1$, $k_{-1}$, $k_2$, $e_0$). @fig-mm-phase shows the
# geometry: from any initial state, the trajectory first moves quickly
# towards the curve of @eq-c-qss, then slides slowly along it.

# %%
#| label: fig-mm-phase
#| fig-cap: "Trajectories of the full Michaelis–Menten model (@eq-mm-full) in the $(s, c)$ plane, for $e_0 = 0.1$ and different initial states. Dots mark the first $0.2$ time units in steps of $0.01$; the trajectories then continue to $t = 30$. Each trajectory first crosses quickly to the slow manifold (dashed, @eq-c-qss) along the direction of the binding reaction, where $s$ and $c$ change by opposite amounts. It then creeps along the manifold towards the origin as substrate is consumed. The complex is plotted relative to $e_0$."
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

K1, KM1, K2 = 10.0, 10.0, 1.0  # k_1, k_-1, k_2
KM = (KM1 + K2) / K1  # Michaelis constant, 1.1


def mm_full_rhs(t: float, x: np.ndarray, e0: float) -> list[float]:
    s, c = x
    v_bind = K1 * (e0 - c) * s - KM1 * c
    return [-v_bind, v_bind - K2 * c]


def mm_full_jac(t: float, x: np.ndarray, e0: float) -> np.ndarray:
    s, c = x
    return np.array(
        [[-K1 * (e0 - c), K1 * s + KM1], [K1 * (e0 - c), -K1 * s - KM1 - K2]]
    )


def c_qss(s: np.ndarray, e0: float) -> np.ndarray:
    return e0 * s / (KM + s)


TIGHT = {"rtol": 1e-10, "atol": 1e-12}
E0_PHASE = 0.1
fig, ax = plt.subplots(figsize=(6, 3.5))
for s0, c0 in ((3.0, 0.0), (2.0, 0.0), (1.0, 0.0), (0.5, 0.1), (2.5, 0.1)):
    t_eval = np.concatenate([np.arange(0, 0.2, 0.01), np.linspace(0.2, 30, 300)])
    sol = solve_ivp(
        mm_full_rhs,
        (0, t_eval[-1]),
        [s0, c0],
        args=(E0_PHASE,),
        method="Radau",
        jac=mm_full_jac,
        t_eval=t_eval,
        **TIGHT,
    )
    s_traj, c_traj = sol.y[0], sol.y[1] / E0_PHASE
    ax.plot(s_traj, c_traj, color="C0", lw=1)
    ax.plot(s_traj[:20], c_traj[:20], "o", ms=2.5, color="C0")
s_grid = np.linspace(0, 3, 200)
ax.plot(s_grid, c_qss(s_grid, E0_PHASE) / E0_PHASE, "k--", lw=1, label="slow manifold")
ax.set(xlabel="substrate $s$", ylabel="complex $c / e_0$", ylim=(-0.05, 1.05))
ax.legend(frameon=False, loc="lower right")
plt.show()

# %% [markdown]
# ### When is the QSSA valid? {#sec-mm-validity}
#
# Textbooks often justify @eq-mm-reduced with "the complex forms quickly",
# or "binding is fast". Neither is precise: fast compared with what? Making
# $k_1$ large does not help on its own, because $K_m$ and therefore the
# slow dynamics change with it. @segel1989 identified the right small
# parameter by estimating the two timescales directly.
#
# - The **initial layer**, where the complex forms at almost constant
#   substrate, is governed by $\dot c \approx k_1 e_0 s_0 - k_1 (s_0 + K_m)
#   c$, a linear relaxation with time constant
#   $t_c = 1 / \bigl(k_1 (s_0 + K_m)\bigr)$.
# - The **slow phase**, the depletion of substrate, takes roughly the
#   substrate amount divided by the maximal rate of consumption near
#   $s_0$, so $t_s = (s_0 + K_m) / (k_2 e_0)$.
#
# Their ratio is
#
# $$
# \frac{t_c}{t_s}
# = \frac{k_2 e_0}{k_1 (s_0 + K_m)^2}
# = \underbrace{\frac{k_2 / k_1}{s_0 + K_m}}_{< 1} \cdot \frac{e_0}{s_0 + K_m}
# \le \varepsilon := \frac{e_0}{s_0 + K_m},
# $$ {#eq-segel}
#
# using $k_2 / k_1 \le K_m$. Requiring that $s$ barely changes during the
# initial layer leads to the same $\varepsilon$. So the QSSA needs
# $e_0 \ll s_0 + K_m$: *little enzyme compared with substrate or with
# $K_m$*. The classical condition $e_0 \ll s_0$ [@briggs1925;
# @heineken1967] is sufficient, but too strict: at low substrate, the QSSA
# still holds as long as $e_0 \ll K_m$. The rate constants themselves do not
# need to be separated at all.
#
# The condition matters in practice. In vitro, enzyme concentrations are
# usually tiny compared with the substrate, and $\varepsilon$ is small. In vivo, enzymes and their
# substrates are often present at comparable concentrations (signalling
# cascades, where the "substrate" of one kinase is the next kinase, are the
# standard example), and the Michaelis–Menten rate law can be badly off.
#
# A change of variables rescues much of the lost ground. The *total QSSA*
# (tQSSA) [@borghans1996; @tzafriri2003] uses the total substrate
# $\bar s = s + c$ as the slow variable instead of the free substrate. The
# binding reaction does not change $\bar s$, so $\dot{\bar s} = -k_2 c$
# exactly. Setting $\dot c = 0$ in terms of $\bar s$ gives a quadratic
# equation for $c$, with the root
#
# $$
# c = \frac{(e_0 + K_m + \bar s) - \sqrt{(e_0 + K_m + \bar s)^2 - 4 e_0 \bar s}}{2}.
# $$ {#eq-tqssa}
#
# For $e_0 \ll K_m + \bar s$, a Taylor expansion of the square root recovers
# @eq-c-qss, with $\bar s$ in place of $s$. But @eq-tqssa remains accurate for enzyme concentrations
# comparable to or larger than the substrate. @fig-mm-error compares the
# two approximations with the full model over four orders of magnitude of
# $e_0$.

# %%
#| label: fig-mm-error
#| fig-cap: "Maximal error in the product $p(t)$ of the standard QSSA (@eq-mm-reduced) and the total QSSA (@eq-tqssa), relative to the full model (@eq-mm-full), against the Segel–Slemrod parameter $\\varepsilon = e_0 / (s_0 + K_m)$. Here $s_0 = 1$, $K_m = 1.1$, and $e_0$ ranges from $10^{-3}$ to $10$. The error of the standard QSSA grows in proportion to $\\varepsilon$ (dotted line: slope 1) and approaches the scale of the solution for $\\varepsilon \\approx 1$. The total QSSA stays accurate throughout."


def sqssa_rhs(t: float, x: np.ndarray, e0: float) -> list[float]:
    return [-K2 * e0 * x[0] / (KM + x[0])]


def c_tqssa(s_tot: np.ndarray, e0: float) -> np.ndarray:
    b = e0 + KM + s_tot
    return (b - np.sqrt(b**2 - 4 * e0 * s_tot)) / 2


def tqssa_rhs(t: float, x: np.ndarray, e0: float) -> list[float]:
    return [-K2 * c_tqssa(x[0], e0)]


S0 = 1.0
e0s = np.logspace(-3, 1, 9)
errors = {"standard QSSA": [], "total QSSA": []}
for e0 in e0s:
    t_end = 10 * (S0 + KM) / (K2 * e0)  # ten slow timescales
    t_eval = np.linspace(0, t_end, 1000)
    kw = {"args": (e0,), "method": "Radau", "t_eval": t_eval, **TIGHT}
    full = solve_ivp(mm_full_rhs, (0, t_end), [S0, 0.0], jac=mm_full_jac, **kw)
    p_full = S0 - full.y[0] - full.y[1]
    p_sqssa = S0 - solve_ivp(sqssa_rhs, (0, t_end), [S0], **kw).y[0]
    p_tqssa = S0 - solve_ivp(tqssa_rhs, (0, t_end), [S0], **kw).y[0]
    errors["standard QSSA"].append(np.abs(p_sqssa - p_full).max())
    errors["total QSSA"].append(np.abs(p_tqssa - p_full).max())

eps = e0s / (S0 + KM)
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, err in errors.items():
    ax.loglog(eps, err, "o-", ms=3, label=name)
ax.loglog(eps, 0.3 * eps, color="0.5", ls=":", lw=1)
ax.set(xlabel=r"$\varepsilon = e_0 / (s_0 + K_m)$", ylabel="max. error in $p(t)$")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The standard QSSA error is $O(\varepsilon)$, as Tikhonov's theorem
# predicts. Part of it is plain bookkeeping: @eq-mm-reduced tracks free
# substrate and forgets the substrate stored in the complex, which is of
# order $e_0$. The total QSSA keeps track of it by construction.
#
# ## Rapid equilibrium {#sec-rapid-equilibrium}
#
# @michaelis1913 derived their rate law from a different assumption: that
# binding and unbinding are so much faster than catalysis
# ($k_{-1} \gg k_2$) that $E + S \rightleftharpoons C$ is always at
# equilibrium. The result has the same form as @eq-mm-reduced, but with the
# dissociation constant $K_d = k_{-1} / k_1$ in place of
# $K_m = K_d + k_2 / k_1$. The two coincide in the rapid-equilibrium limit,
# and the QSSA is the more general of the two: it needs no assumption
# about $k_{-1}$ versus $k_2$.
#
# Rapid-equilibrium reasoning is still the right tool in a common
# situation: a *reversible reaction* that is much faster than everything
# else. Then the fast process is not a species but a reaction, and this
# changes which variables are slow. Split the reactions into slow and fast
# ones,
#
# $$
# \dot x = N_s \, v_s(x) + \frac{1}{\varepsilon} N_f \, v_f(x).
# $$ {#eq-fast-reactions}
#
# Any row vector $\ell$ with $\ell N_f = 0$ is a conservation law of the
# fast subnetwork alone (@sec-conservation). The combination $z = \ell x$
# is untouched by the fast reactions and therefore slow:
# $\dot z = \ell N_s v_s(x)$. The fast reactions, in turn, drive the
# system to their equilibrium manifold $v_f(x) = 0$. Stacking a basis of
# such $\ell$ into $L_f$, the reduced model is
#
# $$
# \dot z = L_f N_s \, v_s(x), \qquad L_f x = z, \qquad v_f(x) = 0,
# $$ {#eq-rapid-eq-reduced}
#
# where the last two conditions together determine $x$ from $z$.
#
# The pitfall is to pick individual species as fast variables. Take the
# fast-equilibrium model of @eq-fast-eq: inflow into $A$,
# $A \rightleftharpoons B$ with large rate constant $k$ in both directions,
# outflow from $B$. Neither $A$ nor $B$ is fast; their difference is. The
# slow variable is the pool $T = A + B$, since $(1, 1) N_f = 0$. Equilibrium
# means $A = B = T/2$, and the reduced model is
#
# $$
# \dot T = 1 - B = 1 - \frac{T}{2} .
# $$ {#eq-pool-reduced}
#
# A naive QSSA that sets $\dot A = 0$ instead gives $k (A - B) = 1$, so
# $\dot B = k(A - B) - B = 1 - B$. This equation is wrong by a factor of
# two in the timescale: it forgets that every molecule entering $B$ must
# also fill up $A$ to keep the equilibrium (@fig-rapid-eq).

# %%
#| label: fig-rapid-eq
#| fig-cap: "Species $B$ of the fast-equilibrium model (@eq-fast-eq) with $k = 100$, starting empty. The pool reduction (@eq-pool-reduced, dashed) is indistinguishable from the full model. The naive QSSA on species $A$ (dotted) relaxes twice as fast as the truth, because it ignores the molecules stored in $A$."


def fast_eq_rhs(t: float, x: np.ndarray, k: float) -> list[float]:
    a, b = x
    v_eq = k * (a - b)
    return [1.0 - v_eq, v_eq - b]


t = np.linspace(0, 10, 200)
full = solve_ivp(
    fast_eq_rhs, (0, 10), [0.0, 0.0], args=(100.0,), method="Radau", t_eval=t, **TIGHT
)
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.plot(t, full.y[1], color="black", lw=2.5, alpha=0.4, label="full model, $k = 100$")
ax.plot(t, 1 - np.exp(-t / 2), "--", color="C0", label="pool reduction")
ax.plot(t, 1 - np.exp(-t), ":", color="C3", label=r"naive QSSA ($\dot A = 0$)")
ax.set(xlabel="time", ylabel="$B$")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The same applies to the total QSSA above: the binding reaction conserves
# $\bar s = s + c$, which is why $\bar s$ is the better slow variable. In
# general, the slow variables of a network with fast reversible reactions
# are the conserved moieties of its fast part. Note also what happens to
# initial conditions. If the model starts off the equilibrium manifold,
# say with all of $T$ in $A$, the reduced model must start from the
# *projection* onto the manifold, $A = B = T(0)/2$, not from the original
# values. The initial layer that the reduced model skips is exactly this
# jump.
#
# ## Timescale separation is stiffness {#sec-qss-stiffness}
#
# Look at the Jacobian of @eq-singular. Its fast block is
# $\partial g / \partial y$ divided by $\varepsilon$, so for small
# $\varepsilon$ the Jacobian has eigenvalues close to
# $\lambda_i(\partial g / \partial y) / \varepsilon$, which are large, and
# others close to the eigenvalues of the reduced model, which are of order
# one. Tikhonov's condition 2 says that the large ones have negative real
# parts. Together, these are the definition of stiffness from
# @sec-stiffness: strongly damped fast modes, slow interesting dynamics,
# and a stiffness ratio of order $1 / \varepsilon$. A model for which the
# QSSA is valid is stiff, and the reduced model has the fast modes removed.
#
# @fig-mm-eigs shows this for the Michaelis–Menten model. Along the
# trajectory, the full Jacobian has one eigenvalue near
# $-k_1 (s + K_m)$ and one that tracks the single eigenvalue of the
# reduced model, $\mathrm{d}\dot s / \mathrm{d}s = -k_2 e_0 K_m / (K_m + s)^2$.

# %%
#| label: fig-mm-eigs
#| fig-cap: "Eigenvalues of the Jacobian along a trajectory of the full Michaelis–Menten model with $e_0 = 0.1$ (solid), and the eigenvalue of the reduced model (@eq-mm-reduced, dashed) along the same trajectory. The fast eigenvalue is two to three orders of magnitude larger than the slow one, which the reduced model reproduces. The fast mode is the initial layer; after it is over, it only constrains explicit solvers."
t_eig = np.geomspace(1e-3, 200, 200)
sol = solve_ivp(
    mm_full_rhs,
    (0, t_eig[-1]),
    [S0, 0.0],
    args=(E0_PHASE,),
    method="Radau",
    jac=mm_full_jac,
    t_eval=t_eig,
    **TIGHT,
)
eigs = np.array([np.linalg.eigvals(mm_full_jac(0, x, E0_PHASE)).real for x in sol.y.T])
lam_reduced = -K2 * E0_PHASE * KM / (KM + sol.y[0]) ** 2

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.loglog(t_eig, -eigs.min(axis=1), color="C0", label="full model, fast")
ax.loglog(t_eig, -eigs.max(axis=1), color="C1", label="full model, slow")
ax.loglog(t_eig, -lam_reduced, "--", color="black", lw=1, label="reduced model")
ax.set(xlabel="time", ylabel=r"$|\lambda|$")
ax.legend(frameon=False)
plt.show()
print(f"stiffness ratio at t = 0: {eigs[0].min() / eigs[0].max():.0f}")

# %% [markdown]
# The stiffness ratio at the start is close to $t_s / t_c \approx 440$
# from @eq-segel, which by @eq-segel is at least $1 / \varepsilon$.
#
# A stiff solver does something closely related to the QSSA on its own.
# Apply implicit Euler (@eq-implicit-euler) to the fast equation of
# @eq-singular:
#
# $$
# y_{k+1} = y_k + \frac{h}{\varepsilon} \, g(x_{k+1}, y_{k+1}) .
# $$
#
# For $h \gg \varepsilon$, the only way to keep $y_{k+1}$ bounded is
# $g(x_{k+1}, y_{k+1}) \approx 0$: a large implicit step lands on the slow
# manifold. This is L-stability at work (@sec-stiffness): the fast mode is
# damped in one step. A single implicit Euler step with $h = 1$, about
# twenty times the initial layer, from a state with no complex at all,
# lands close to the manifold. The remaining gap is the $O(h)$ error of
# implicit Euler plus the $O(\varepsilon)$ distance between the true
# trajectory and the manifold:


# %%
def implicit_euler_step(f, jac, x0, h, *args):
    x = np.array(x0, dtype=float)
    for _ in range(50):  # Newton on x - x0 - h f(x) = 0
        dx = np.linalg.solve(
            np.eye(len(x)) - h * jac(0, x, *args),
            x - x0 - h * np.asarray(f(0, x, *args)),
        )
        x -= dx
        if np.abs(dx).max() < 1e-14:
            break
    return x


s1, c1 = implicit_euler_step(mm_full_rhs, mm_full_jac, [S0, 0.0], 1.0, E0_PHASE)
print(f"after one step:  c = {c1:.5f}")
print(f"slow manifold:   c = {c_qss(s1, E0_PHASE):.5f}")

# %% [markdown]
# So why reduce a model at all, if a stiff solver copes with the full one?
#
# - **Speed.** A reduced model has fewer variables and no fast modes, so
#   explicit solvers become competitive and implicit ones factorise smaller
#   matrices. This matters for large models, for ensembles, and for
#   backends that differentiate through every step.
# - **Parameters.** Data on the slow timescale only constrain the
#   parameter combinations that survive the reduction. For Michaelis–Menten
#   kinetics these are $V_\mathrm{max}$ and $K_m$; $k_1$, $k_{-1}$ and $k_2$
#   individually are not identifiable from substrate time courses. Fitting
#   the reduced model avoids the resulting flat directions.
# - **Knowledge.** Often the fast mechanism is not known, and a rate law is
#   all we have. Every rate law in a model is then an implicit QSSA.
#
# The case against: the reduced model is an approximation with an error of
# $O(\varepsilon)$, it cannot describe the fast transients, and it is only
# valid where its conditions hold. A parameter scan or a fit that moves the
# model into a regime with $\varepsilon \approx 1$ (high enzyme, say)
# silently leaves that range. The full model, solved with a stiff
# integrator, has none of these problems; it only costs more.
#
# ## Reduced models in MxlPy {#sec-qss-mxlpy}
#
# MxlPy offers three ways to express a reduction, depending on whether the
# slow manifold has a closed form.
#
# **Replace the mechanism with its rate law.** If the reduction yields a
# known rate law, use it directly. Here is the full mechanism of
# @eq-mm-mechanism, with the free enzyme as a derived quantity
# (@sec-singular-jacobian), and its standard QSSA. The reduced model keeps
# the elementary rate constants as parameters and derives $V_\mathrm{max}$
# and $K_m$ from them, so both models are driven by the same parameter set.

# %%
import pandas as pd
from mxlpy import Model, fns, qa, scan, surrogates

MM_PARAMETERS = {"k1": K1, "km1": KM1, "k2": K2, "E_total": 0.1}


def mm_full() -> Model:
    return (
        Model()
        .add_parameters(MM_PARAMETERS)
        .add_variables({"S": 1.0, "C": 0.0, "P": 0.0})
        .add_derived("E", fns.moiety_1s, args=["C", "E_total"])
        .add_reaction(
            "v_bind",
            fns.mass_action_2s,
            args=["E", "S", "k1"],
            stoichiometry={"S": -1, "C": 1},
        )
        .add_reaction(
            "v_unbind",
            fns.mass_action_1s,
            args=["C", "km1"],
            stoichiometry={"S": 1, "C": -1},
        )
        .add_reaction(
            "v_cat",
            fns.mass_action_1s,
            args=["C", "k2"],
            stoichiometry={"C": -1, "P": 1},
        )
    )


def briggs_haldane_km(k1: float, km1: float, k2: float) -> float:
    return (km1 + k2) / k1


def mm_sqssa() -> Model:
    return (
        Model()
        .add_parameters(MM_PARAMETERS)
        .add_variables({"S": 1.0, "P": 0.0})
        .add_derived("vmax", fns.mul, args=["k2", "E_total"])
        .add_derived("Km", briggs_haldane_km, args=["k1", "km1", "k2"])
        .add_reaction(
            "v_cat",
            fns.michaelis_menten_1s,
            args=["S", "vmax", "Km"],
            stoichiometry={"S": -1, "P": 1},
        )
    )


# %% [markdown]
# **Pool variables and derived species.** For rapid equilibria, the slow
# variables of @eq-rapid-eq-reduced are pools, and the individual species
# become derived quantities computed from the pool and the equilibrium
# condition. This is the same pattern as the moiety elimination in
# @sec-models, with an equilibrium constant in the derived function. The
# total QSSA has this structure too: $\bar s$ is the pool, and $c$ and
# $s = \bar s - c$ follow from it.
#
# **QSS surrogates.** When the slow manifold is given by a function that
# returns several quantities at once, as @eq-tqssa returns the complex and
# with it the catalytic rate, it can be wrapped in a
# `surrogates.qss.Surrogate`. A surrogate is a function of named arguments
# with named outputs. Outputs that have a stoichiometry act as reactions,
# all others as derived quantities. Unlike the neural-network surrogates of
# @sec-surrogates-sbi, a QSS surrogate wraps a plain Python function, typically
# the closed-form or numerically computed solution of $g(x, y) = 0$:


# %%
def tqssa_complex(
    s_total: float, e_total: float, k1: float, km1: float, k2: float
) -> tuple[float, float]:
    km = (km1 + k2) / k1
    b = e_total + km + s_total
    c = (b - np.sqrt(b**2 - 4 * e_total * s_total)) / 2
    return c, k2 * c


def mm_tqssa() -> Model:
    return (
        Model()
        .add_parameters(MM_PARAMETERS)
        .add_variables({"S_total": 1.0, "P": 0.0})
        .add_surrogate(
            "complex_qss",
            surrogates.qss.Surrogate(
                model=tqssa_complex,
                args=["S_total", "E_total", "k1", "km1", "k2"],
                outputs=["C", "v_cat"],
                stoichiometries={"v_cat": {"S_total": -1, "P": 1}},
            ),
        )
        .add_derived("S", fns.moiety_1s, args=["C", "S_total"])
    )


# %% [markdown]
# All three models share the parameter names, so one scan over the enzyme
# concentration runs them side by side (@fig-mxlpy-qss).

# %%
#| label: fig-mxlpy-qss
#| fig-cap: "Product formation in the full Michaelis–Menten model and its two reductions, simulated with MxlPy for low ($e_0 = 0.05$, $\\varepsilon \\approx 0.02$) and high ($e_0 = 2$, $\\varepsilon \\approx 0.6$) enzyme concentrations. At low enzyme all three agree. At high enzyme, the standard QSSA overestimates the rate because it treats all substrate as free, although much of it is bound in the complex, while the total QSSA, implemented as a QSS surrogate, still matches the full model."
#| warning: false
to_scan = pd.DataFrame({"E_total": [0.05, 2.0]})
time_points = np.concatenate([[0.0], np.geomspace(1e-3, 300, 200)])
scans = {
    name: scan.time_course(factory(), to_scan=to_scan, time_points=time_points)
    for name, factory in (
        ("full model", mm_full),
        ("standard QSSA", mm_sqssa),
        ("total QSSA (QSS surrogate)", mm_tqssa),
    )
}

fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True)
for n, (ax, e0) in enumerate(zip(axs, to_scan["E_total"], strict=True)):
    for (name, result), ls in zip(scans.items(), ("-", "--", ":"), strict=True):
        result.variables.loc[n]["P"].plot(ax=ax, ls=ls, label=name, logx=True)
    ax.set(xlabel="time", ylabel="product $P$", title=f"$e_0 = {e0}$")
axs[0].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Because the reduction removes the fast mode, it also removes the
# stiffness, and MxlPy's model quality report (@sec-mxlpy-integrators)
# sees it:

# %%
for name, factory in (("full model", mm_full), ("total QSSA", mm_tqssa)):
    for metric in qa.report(factory()).metrics:
        if metric.name.startswith("Stiffness ratio (initial"):
            print(f"{name:12s} {metric.value}")

# %% [markdown]
# Two practical notes on QSS surrogates.
#
# **Compiled and differentiated backends.** MxlPy translates rate functions
# to symbolic expressions for the `Native` integrator and for symbolic
# sensitivities (@sec-mxlpy-integrators, @sec-local-sensitivities). A QSS
# surrogate built from plain arithmetic, like `tqssa_complex`, is
# translated just like a rate function, so the model above also runs with
# `Native`. If the slow manifold has no closed form and the surrogate calls
# a numerical root finder (`scipy.optimize.brentq`, say), the translation
# fails. `Native` then refuses the model, and sensitivity calculations fall
# back to finite differences. Simulating with `Scipy` still works, at the
# cost of one root-finding problem per evaluation of the right-hand side.
#
# **Validity is not checked.** A surrogate is trusted wherever it is
# evaluated. If a scan or fit can reach the regime where the approximation
# breaks down, compare with the full model there, as in @fig-mxlpy-qss.
#
# ## Summary
#
# - When some variables relax much faster than others, the model is
#   singularly perturbed (@eq-singular). Setting the fast equations to zero
#   gives a reduced model on the slow manifold (@eq-reduced), with an error
#   of $O(\varepsilon)$ after a short initial layer.
# - Tikhonov's conditions require the slow manifold to be attracting. Then
#   the full model is stiff, with a stiffness ratio of order
#   $1/\varepsilon$; the reduced model has the fast modes removed. Large
#   implicit steps of a stiff solver land on the slow manifold by
#   themselves.
# - Michaelis–Menten kinetics is the QSSA of the binding mechanism. It needs
#   $\varepsilon = e_0 / (s_0 + K_m) \ll 1$, not separated rate constants.
#   The total QSSA, written in total substrate, holds far beyond that range.
# - Under rapid equilibrium, the slow variables are the conserved moieties
#   of the fast reactions, not individual species. Choosing a species as
#   the fast variable gives the wrong dynamics.
# - In MxlPy, reductions are rate laws, pool variables with derived
#   species, or QSS surrogates (`surrogates.qss.Surrogate`) that return the
#   fast quantities as functions of the slow ones.
#
# **In the MxlPy documentation:** derived quantities in *Basics*, surrogates
# and their stoichiometries in *Mechanistic learning* (*mxl-surrogates*),
# and the stiffness metrics of the model quality report (`mxlpy.qa`).
