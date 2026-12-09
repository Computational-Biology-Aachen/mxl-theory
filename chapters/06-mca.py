# %% [markdown]
# # Metabolic control analysis {#sec-mca}
#
# Which enzyme controls the flux through a pathway? The classical answer
# was the *rate-limiting step*: one slow enzyme, usually the first committed
# one, sets the pace, and the others follow. Overexpressing it should speed
# up the pathway; overexpressing any other should do nothing. Experiments
# rarely agree. Doubling an enzyme often changes the flux by a few percent,
# and the effect is usually spread over several enzymes.
#
# Metabolic control analysis (MCA) replaces the yes/no question by a number
# [@kacser1973; @heinrich1974]. A *control coefficient* says by how many
# percent a steady-state flux or concentration changes when the activity of
# one enzyme changes by one percent. Control coefficients are properties of
# the whole system. MCA relates them to *elasticities*, the local
# sensitivities of the individual reaction rates, which can be measured or
# computed one reaction at a time. Two theorems connect the two levels: the
# control over a flux sums to one, and it is linked to the elasticities by
# the connectivity relations. Together they explain *why* control is
# distributed, and when it concentrates on a single step after all.
#
# Mathematically, MCA is the steady-state sensitivity analysis of
# @sec-ss-sens, factored along the structure of @eq-ode. This chapter
# derives that factorisation, proves the theorems from it, checks everything
# on a small branched pathway by hand, and ends with what MxlPy computes.
# Throughout, we assume a stable steady state that depends smoothly on the
# parameters (@sec-steady-states, @sec-ss-branch).
#
# A note on notation: the MCA literature writes $J$ for steady-state
# fluxes. This book reserves $J$ for the Jacobian, so steady-state fluxes
# are $j = v(x^*(p), p)$ here.
#
# ## Elasticities {#sec-elasticities}
#
# An elasticity describes a single reaction in isolation. Hold everything
# else fixed, change one concentration $x_k$ (or one parameter $p$), and
# see how the rate $v_i$ responds. The *unscaled* elasticities are the
# partial derivatives we already met in @eq-jacobian,
#
# $$
# E = \frac{\partial v}{\partial x} \in \mathbb{R}^{r \times n}, \qquad
# \Pi = \frac{\partial v}{\partial p} \in \mathbb{R}^{r \times m}.
# $$
#
# Biochemists prefer relative changes, which are dimensionless and do not
# depend on units. The *scaled* elasticities are logarithmic derivatives,
#
# $$
# \varepsilon^i_k = \frac{x_k}{v_i} \frac{\partial v_i}{\partial x_k}
# = \frac{\partial \ln v_i}{\partial \ln x_k}, \qquad
# \pi^i_p = \frac{p}{v_i} \frac{\partial v_i}{\partial p} ,
# $$ {#eq-elasticity}
#
# or in matrix form $\varepsilon = D_v^{-1} E D_x$, with diagonal matrices
# $D_v = \operatorname{diag}(v)$ and $D_x = \operatorname{diag}(x)$. A
# scaled elasticity is the local slope of the rate law on a log–log plot,
# that is, its apparent kinetic order. For the rate laws of
# @sec-rate-laws:
#
# - **Mass action.** $v = k \prod_i x_i^{n_i}$ has $\varepsilon = n_i$, the
#   reaction order, at every state.
# - **Michaelis–Menten.** @eq-mm gives $\varepsilon = K_m / (K_m + s)$: one
#   at low substrate, falling to zero as the enzyme saturates.
# - **Reversible reactions.** For $v = k_+ a - k_- b$, the substrate
#   elasticity is $\varepsilon_a = k_+ a / v = 1 / (1 - \rho)$ and the
#   product elasticity $\varepsilon_b = -\rho / (1 - \rho)$, where
#   $\rho = k_- b / (k_+ a)$ is the *disequilibrium ratio* (mass-action
#   ratio over equilibrium constant). Near equilibrium, $\rho \to 1$, both
#   diverge: a tiny change of a concentration changes the small net rate by
#   a large fraction.
# - **Enzyme activity.** Rates are usually proportional to the enzyme
#   concentration $e_i$, $v_i = e_i \, g_i(x)$, so $\pi^i_{e_i} = 1$.
#   Parameters that enter non-linearly have other elasticities: for
#   Michaelis–Menten, $\pi_{K_m} = -s / (K_m + s)$.
#
# Elasticities are defined at *any* state, not only at a steady state, and
# they are cheap: one derivative of one rate law. Everything that follows
# combines them with the stoichiometry.
#
# ## Control and response coefficients {#sec-control-coefficients}
#
# Now let the system respond. Change a parameter $p$, let the system settle
# again, and compare steady states. The *response coefficients* are the
# scaled derivatives of the steady state,
#
# $$
# R^{x_k}_{p} = \frac{p}{x_k^*} \frac{\mathrm{d} x_k^*}{\mathrm{d} p},
# \qquad
# R^{j_l}_{p} = \frac{p}{j_l} \frac{\mathrm{d} j_l}{\mathrm{d} p} .
# $$ {#eq-response}
#
# These are the steady-state sensitivities of @eq-ift, scaled. To see what
# they consist of, apply the chain rule to $f = N v$: the right-hand side
# of @eq-ift is $\partial f / \partial p = N \Pi$, and $J = N E$. If the
# model has conservation laws, $J$ is singular (@sec-singular-jacobian),
# so we work with the independent variables as in @eq-augmented. Pick
# $n_0 = \operatorname{rank} N$ independent rows $N_R$ of $N$ and write
# the dependent rows as combinations of them, $N = \Lambda N_R$, with the
# *link matrix* $\Lambda \in \mathbb{R}^{n \times n_0}$ [@reder1988]. (It
# is usually called $L$, which this book reserves for the conservation
# laws.) A change of the independent variables moves all variables by
# $\delta x = \Lambda \, \delta x_\mathrm{ind}$, and the reduced Jacobian
# $M = N_R E \Lambda$ is non-singular at a hyperbolic steady state.
# Solving the reduced form of @eq-ift and computing the flux changes by the
# chain rule gives
#
# $$
# \frac{\mathrm{d} x^*}{\mathrm{d} p} = C^x \, \Pi, \quad
# \frac{\mathrm{d} j}{\mathrm{d} p} = C^j \, \Pi, \qquad
# C^x = -\Lambda M^{-1} N_R, \quad C^j = I + E \, C^x .
# $$ {#eq-control-matrices}
#
# The parameter enters only through $\Pi$, the *local* effect on the rates.
# Everything else, collected in $C^x \in \mathbb{R}^{n \times r}$ and
# $C^j \in \mathbb{R}^{r \times r}$, belongs to the network and is the
# same for every parameter. These are the (unscaled) *concentration* and
# *flux control coefficients*. Column $i$ says how the steady state answers
# a unit change of rate $v_i$, whatever caused it. Scaled like
# @eq-elasticity, $\hat C^x = D_x^{-1} C^x D_j$ and
# $\hat C^j = D_j^{-1} C^j D_j$, @eq-control-matrices becomes the
# *partitioned response*
#
# $$
# R^{y}_{p} = \sum_i \hat C^{y}_i \, \pi^i_p , \qquad y \in \{x_k, j_l\} .
# $$ {#eq-partitioned}
#
# If $p$ acts on a single reaction $i$, the sum has one term, and
# $\hat C^y_i = R^y_p / \pi^i_p$. For an enzyme concentration,
# $\pi^i_{e_i} = 1$ and the control coefficient *is* the response
# coefficient: the classical definition, "the relative change of the flux
# per relative change of the enzyme" [@kacser1973; @heinrich1974]. The
# factorisation shows that the choice of parameter does not matter: any
# parameter acting only on $v_i$ gives the same $\hat C^y_i$. A drug that
# lowers $K_m$ of one enzyme acts through the same control coefficient as
# overexpressing it, weighted by a different elasticity.
#
# ### Two steps in a row
#
# The smallest pathway already shows the main message. An external
# substrate $X_0$ is converted reversibly into $S$, which an irreversible
# second step removes:
#
# $$
# v_1 = e_1 (k_1 X_0 - k_{-1} S), \qquad v_2 = e_2 k_2 S .
# $$
#
# The steady state and its flux are
#
# $$
# S^* = \frac{e_1 k_1 X_0}{e_1 k_{-1} + e_2 k_2}, \qquad
# \frac{1}{j} = \frac{1}{e_1 k_1 X_0} + \frac{k_{-1}}{k_1 X_0} \,
# \frac{1}{e_2 k_2} ,
# $$ {#eq-two-step}
#
# a sum of "resistances" like resistors in series. Differentiating gives
# the flux control coefficients
#
# $$
# \hat C^j_1 = \frac{e_2 k_2}{e_1 k_{-1} + e_2 k_2} = 1 - \rho_1, \qquad
# \hat C^j_2 = \frac{e_1 k_{-1}}{e_1 k_{-1} + e_2 k_2} = \rho_1,
# $$ {#eq-two-step-control}
#
# where $\rho_1 = k_{-1} S^* / (k_1 X_0)$ is the disequilibrium ratio of the
# first step. Neither step is rate-limiting in general. If the first step is
# slow and far from equilibrium ($\rho_1 \to 0$), it holds all the
# control; if it is fast enough to sit close to equilibrium
# ($\rho_1 \to 1$), the control moves to the second step. In between, it is
# shared, and the two coefficients always add up to one
# (@fig-two-step). A finite-difference check of @eq-two-step confirms the
# formulas:

# %%
#| label: fig-two-step
#| fig-cap: "Flux control coefficients of the two-step pathway as the activity $e_1$ of the first enzyme varies ($e_2 = 1$, $k_1 X_0 = 2$, $k_{-1} = k_2 = 1$). Lines: @eq-two-step-control; dots: central finite differences of @eq-two-step in $\\ln e_i$. Control passes from step 1 to step 2 as step 1 approaches equilibrium (dashed: its disequilibrium ratio $\\rho_1$, which coincides with $\\hat C^j_2$). The coefficients add up to one everywhere."
import matplotlib.pyplot as plt
import numpy as np

K1X0, KM1, K2 = 2.0, 1.0, 1.0


def two_step_flux(e1: np.ndarray, e2: float | np.ndarray) -> np.ndarray:
    return 1 / (1 / (e1 * K1X0) + KM1 / (K1X0 * e2 * K2))


e1 = np.geomspace(1e-2, 1e2, 201)
c1 = K2 / (e1 * KM1 + K2)
c2 = e1 * KM1 / (e1 * KM1 + K2)
rho1 = KM1 * (e1 * K1X0 / (e1 * KM1 + K2)) / K1X0

e1_fd, h = np.geomspace(1e-2, 1e2, 9), 1e-5
c1_fd = (
    np.log(two_step_flux(e1_fd * np.exp(h), 1.0))
    - np.log(two_step_flux(e1_fd * np.exp(-h), 1.0))
) / (2 * h)
c2_fd = (
    np.log(two_step_flux(e1_fd, np.exp(h))) - np.log(two_step_flux(e1_fd, np.exp(-h)))
) / (2 * h)
assert np.allclose(c1_fd, K2 / (e1_fd * KM1 + K2), atol=1e-8)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(e1, c1, label=r"$\hat C^j_1$")
ax.plot(e1, c2, label=r"$\hat C^j_2$")
ax.plot(e1, rho1, color="0.5", ls="--", label=r"$\rho_1$")
ax.plot(e1_fd, c1_fd, "o", color="C0", ms=4)
ax.plot(e1_fd, c2_fd, "o", color="C1", ms=4)
ax.set(xscale="log", xlabel="activity of enzyme 1, $e_1$", ylabel="coefficient")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The connectivity theorem of the next section turns this into a general
# rule: with $\varepsilon^1_S = -\rho_1 / (1 - \rho_1)$ and
# $\varepsilon^2_S = 1$, the control coefficients of @eq-two-step-control
# are $\hat C^j_1 / \hat C^j_2 = -\varepsilon^2_S / \varepsilon^1_S$.
# A step whose rate responds strongly to its products, typically one close
# to equilibrium, passes its control on to its neighbours.
#
# ## The summation and connectivity theorems {#sec-mca-theorems}
#
# The control matrices of @eq-control-matrices satisfy two families of
# identities that hold for every model, whatever its rate laws.
#
# **Summation.** Let $K$ be a basis of the right null space of $N$, the
# possible steady-state flux distributions of @eq-kernel. Since
# $N_R K = 0$,
#
# $$
# C^x K = 0, \qquad C^j K = K .
# $$ {#eq-summation}
#
# The steady-state flux $j$ lies in the column space of $K$, so in
# particular $C^x j = 0$ and $C^j j = j$. In scaled form, multiplying by
# the vector of ones $\mathbf{1}$ gives $D_x^{-1} C^x D_j \mathbf{1} =
# D_x^{-1} C^x j = 0$, and likewise for the fluxes:
#
# $$
# \sum_i \hat C^{x_k}_i = 0, \qquad \sum_i \hat C^{j_l}_i = 1 .
# $$ {#eq-summation-scaled}
#
# The flux control over *every* flux adds up to one, and the control over
# every concentration to zero [@kacser1973; @heinrich1974]. There is also
# a physical argument. Multiplying all enzyme activities by the same factor
# $\kappa$ multiplies every rate by $\kappa$, which is the same as running
# the clock $\kappa$ times faster. The steady-state concentrations stay
# where they are, and all fluxes grow by $\kappa$. Expressed through the
# partitioned response with $\pi^i_{e_i} = 1$, that is
# @eq-summation-scaled. This is why a single rate-limiting step is the
# exception: if one enzyme has control coefficient one, all others together
# have none. Control coefficients can be negative (an enzyme in a
# competing branch) or larger than one, so they are not fractions, but they
# do form a budget.
#
# **Connectivity.** The second family links control to the elasticities.
# Multiplying @eq-control-matrices from the right by $E \Lambda$ gives
# $C^x E \Lambda = -\Lambda M^{-1} N_R E \Lambda = -\Lambda$, and from
# there
#
# $$
# C^x E \Lambda = -\Lambda, \qquad C^j E \Lambda = 0 .
# $$ {#eq-connectivity}
#
# Without conservation laws, $\Lambda = I$, and the scaled versions read
#
# $$
# \sum_i \hat C^{x_k}_i \, \varepsilon^i_{x_{k'}} = -\delta_{kk'}, \qquad
# \sum_i \hat C^{j_l}_i \, \varepsilon^i_{x_{k'}} = 0 .
# $$ {#eq-connectivity-scaled}
#
# The flux version is the "perturbation that cancels out" argument. Change
# the activities of all enzymes acting on $x_{k'}$ in proportion to their
# elasticities, with the opposite sign: the change of $x_{k'}$ that each
# perturbation would cause is cancelled by the others, so nothing moves.
#
# Summation and connectivity together are $n_0 + \dim \ker N$ equations per
# output, enough to determine all control coefficients from the
# elasticities and the stoichiometry. Stacked, they form the
# *control-matrix equation* $\begin{pmatrix} C^j \\ C^x \end{pmatrix}
# \begin{pmatrix} K & E\Lambda \end{pmatrix} = \begin{pmatrix} K & 0 \\ 0 &
# -\Lambda \end{pmatrix}$ [@reder1988; @heinrich1996]. For the two-step
# pathway, one summation and one connectivity relation give exactly
# @eq-two-step-control. This was the original route to control
# coefficients, before computers made @eq-control-matrices routine: measure
# the elasticities of each enzyme *in vitro*, and solve for the control of
# the pathway *in vivo* [@fell1997].
#
# ### A branched pathway with a conserved pool
#
# To see the matrices at work, take a pathway with a branch and a cofactor
# cycle. An external substrate $X_0$ feeds $S_1$ reversibly. $S_1$ is either
# phosphorylated by ATP to $S_2$, which is consumed by a Michaelis–Menten
# enzyme, or lost through a side branch. ADP is recycled to ATP:
#
# $$
# \begin{aligned}
# v_1 &= e_1 (k_1 X_0 - k_{-1} S_1), &
# v_2 &= e_2 k_2 \, S_1 \, \mathrm{ATP}, &
# v_3 &= e_3 \frac{V_3 \, S_2}{K_3 + S_2}, \\
# v_4 &= e_4 k_4 \, \mathrm{ADP}, &
# v_5 &= e_5 k_5 \, S_1 .
# \end{aligned}
# $$ {#eq-branched}
#
# Every rate is proportional to its own enzyme activity $e_i = 1$, so the
# response coefficients with respect to $e_i$ are the control coefficients
# of reaction $i$. ATP + ADP $= 2$ is conserved, so
# $n = 4$, $r = 5$ and $\operatorname{rank} N = 3$. We take $S_1$, $S_2$
# and ATP as independent; the ADP row of $N$ is minus the ATP row. We find
# the steady state with a root finder on the augmented system
# (@eq-augmented) and build the matrices of @eq-control-matrices by hand.

# %%
import pandas as pd
from scipy.optimize import root

VARS = ["S1", "S2", "ATP", "ADP"]
RXNS = ["v1", "v2", "v3", "v4", "v5"]
P = {"X0": 1.0, "k1": 2.0, "km1": 1.0, "k2": 1.0, "V3": 2.0, "K3": 0.5}
P |= {"k4": 1.0, "k5": 0.5, "A_total": 2.0}
E_ACT = np.ones(5)

N = np.array(
    [
        [1, -1, 0, 0, -1],
        [0, 1, -1, 0, 0],
        [0, -1, 0, 1, 0],
        [0, 1, 0, -1, 0],
    ],
    dtype=float,
)
N_R = N[:3]
LINK = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
assert np.allclose(LINK @ N_R, N)


def rates(x: np.ndarray, e: np.ndarray = E_ACT) -> np.ndarray:
    s1, s2, atp, adp = x
    return e * np.array(
        [
            P["k1"] * P["X0"] - P["km1"] * s1,
            P["k2"] * s1 * atp,
            P["V3"] * s2 / (P["K3"] + s2),
            P["k4"] * adp,
            P["k5"] * s1,
        ]
    )


def elasticity_matrix(x: np.ndarray, e: np.ndarray = E_ACT) -> np.ndarray:
    s1, s2, atp, _ = x
    E = np.zeros((5, 4))
    E[0, 0] = -e[0] * P["km1"]
    E[1, 0], E[1, 2] = e[1] * P["k2"] * atp, e[1] * P["k2"] * s1
    E[2, 1] = e[2] * P["V3"] * P["K3"] / (P["K3"] + s2) ** 2
    E[3, 3] = e[3] * P["k4"]
    E[4, 0] = e[4] * P["k5"]
    return E


def steady_state(e: np.ndarray = E_ACT) -> np.ndarray:
    def augmented(x: np.ndarray) -> np.ndarray:
        return np.append(N_R @ rates(x, e), x[2] + x[3] - P["A_total"])

    sol = root(augmented, x0=np.array([0.5, 0.5, 1.0, 1.0]), tol=1e-12)
    assert sol.success
    return sol.x


x_ss = steady_state()
j_ss = rates(x_ss)
E = elasticity_matrix(x_ss)
M = N_R @ E @ LINK
C_x = -LINK @ np.linalg.solve(M, N_R)
C_j = np.eye(5) + E @ C_x

C_x_scaled = C_x * j_ss / x_ss[:, None]
C_j_scaled = C_j * j_ss / j_ss[:, None]
print("x* =", x_ss.round(4), " j =", j_ss.round(4))
pd.DataFrame(C_j_scaled, index=RXNS, columns=RXNS).round(3)

# %% [markdown]
# Rows are the fluxes, columns the enzymes. The rows for $v_2$, $v_3$ and
# $v_4$ are identical, because these three reactions carry the same
# steady-state flux. Two entries stand out. $e_3$ has no control over any
# flux: $v_3$ is irreversible and nothing upstream depends on $S_2$, so a
# faster $v_3$ only lowers $S_2$ until the rate is back where it was. And
# $e_5$, the side branch, has negative control over the main flux: it
# competes for $S_1$. Both theorems hold to machine precision, including
# the connectivity relations with the link matrix:

# %%
K = np.array([[1, 1, 1, 1, 0], [1, 0, 0, 0, 1]], dtype=float).T
assert np.allclose(N @ K, 0)
checks = {
    "C^x K = 0": np.abs(C_x @ K).max(),
    "C^j K = K": np.abs(C_j @ K - K).max(),
    "C^x E Λ = -Λ": np.abs(C_x @ E @ LINK + LINK).max(),
    "C^j E Λ = 0": np.abs(C_j @ E @ LINK).max(),
    "scaled flux sums - 1": np.abs(C_j_scaled.sum(axis=1) - 1).max(),
    "scaled conc. sums": np.abs(C_x_scaled.sum(axis=1)).max(),
}
for name, err in checks.items():
    print(f"{name:22s} max error {err:.1e}")

# %% [markdown]
# ## Control coefficients are local {#sec-mca-local}
#
# Like every result of @sec-ss-sens, control coefficients are derivatives:
# slopes of $\ln j$ against $\ln e_i$ at the current state. They predict
# the effect of *small* changes. A large change of an enzyme moves the
# steady state, which changes the elasticities, which changes the control
# coefficients. In @eq-two-step-control, starting from
# $e_1 k_{-1} = e_2 k_2$, doubling $e_1$ lowers $\hat C^j_1$ from $1/2$ to
# $1/3$. Typical response curves are hyperbolic: the flux saturates as one
# enzyme is increased, because its own control coefficient falls as its
# share of the "resistance" in @eq-two-step shrinks. The control
# coefficient at the reference point then overestimates the effect of a
# large overexpression, and an enzyme with a small control coefficient can
# still be essential: its flux collapses if the enzyme is removed. This is
# the main reason why overexpressing a single enzyme so often disappoints,
# and why engineering a flux usually means changing several enzymes at
# once [@fell1997].
#
# ## Relation to steady-state sensitivities {#sec-mca-sensitivities}
#
# Response coefficients *are* the steady-state sensitivities of
# @eq-ift, in log–log form. MCA adds two things to them.
#
# - **A factorisation.** @eq-partitioned splits every response into a
#   network part (control coefficients, one per reaction) and a local part
#   (parameter elasticities, one per parameter–reaction pair). With $m$
#   parameters and $r$ reactions, a model typically has $m \gg r$: there are
#   $r$ distinct ways in which a steady state can be pushed, and every
#   parameter is a combination of them. Kinetic parameters of the same
#   reaction always produce proportional response columns.
# - **Structure.** The theorems constrain the control coefficients
#   independently of the kinetics, which makes them interpretable and gives
#   free consistency checks of a numerical result.
#
# Conversely, the sensitivity machinery of @sec-local-sensitivities
# computes MCA quantities. The linear solve with $M$ in
# @eq-control-matrices is the same one as in @eq-ift, with the conservation
# laws handled the same way, and its adjoint version gives one row of the
# control matrix (all control over a single flux) in one solve. The
# extension of control analysis to time courses, *time-dependent response
# coefficients* [@ingalls2003], is exactly the forward sensitivity system
# of @sec-forward, scaled.
#
# Two caveats carry over from @sec-ss-sens. Scaling divides by the
# steady-state values, so scaled coefficients are undefined for outputs at
# zero and noisy for outputs near zero; the unscaled ones are then the
# useful quantity. And everything hinges on $M$ being invertible: near the
# saddle-node bifurcations of @sec-saddle-node, $M$ becomes singular and
# the control coefficients diverge. Small enzyme changes then have large
# effects, which is the signature of a switch.
#
# ## Metabolic control analysis in MxlPy {#sec-mca-mxlpy}
#
# The `mxlpy.mca` module has three main functions:
#
# | function | computes | at |
# |:--|:--|:--|
# | `variable_elasticities` | $\varepsilon$ (or $E$) | any state, or along a trajectory |
# | `parameter_elasticities` | $\pi$ (or $\Pi$) | any state, or along a trajectory |
# | `response_coefficients` | $R$ of variables and fluxes | the steady state, or a time course |
#
# All three return scaled coefficients by default (`normalized=True`) and
# unscaled ones with `normalized=False`. MxlPy computes response
# coefficients, and control coefficients are a special case of them: by
# @eq-partitioned, the response coefficient with respect to a parameter that
# $v_i$ is proportional to, such as an enzyme amount with
# $\pi^i_{e_i} = 1$, *is* the control coefficient of reaction $i$. That is
# why every reaction of @eq-branched carries such a parameter. The response
# coefficients to any other parameter are control coefficients weighted by
# its elasticities.
#
# Here is the branched pathway, written as an MxlPy model. A factory
# function gives a fresh model for every call:

# %%
#| warning: false
from mxlpy import Model, Simulator, mca, scan


def reversible_mass_action(
    x0: float, s: float, kf: float, kr: float, e: float
) -> float:
    return e * (kf * x0 - kr * s)


def mass_action_2s(s: float, a: float, k: float, e: float) -> float:
    return e * k * s * a


def michaelis_menten(s: float, vmax: float, km: float, e: float) -> float:
    return e * vmax * s / (km + s)


def mass_action_1s(s: float, k: float, e: float) -> float:
    return e * k * s


ENZYMES = [f"e{i}" for i in range(1, 6)]


def branched() -> Model:
    return (
        Model()
        .add_parameters({k: v for k, v in P.items() if k != "A_total"})
        .add_parameters(dict.fromkeys(ENZYMES, 1.0))
        .add_variables({"S1": 0.0, "S2": 0.0, "ATP": P["A_total"], "ADP": 0.0})
        .add_reaction(
            "v1",
            reversible_mass_action,
            args=["X0", "S1", "k1", "km1", "e1"],
            stoichiometry={"S1": 1},
        )
        .add_reaction(
            "v2",
            mass_action_2s,
            args=["S1", "ATP", "k2", "e2"],
            stoichiometry={"S1": -1, "ATP": -1, "S2": 1, "ADP": 1},
        )
        .add_reaction(
            "v3",
            michaelis_menten,
            args=["S2", "V3", "K3", "e3"],
            stoichiometry={"S2": -1},
        )
        .add_reaction(
            "v4",
            mass_action_1s,
            args=["ADP", "k4", "e4"],
            stoichiometry={"ADP": -1, "ATP": 1},
        )
        .add_reaction(
            "v5", mass_action_1s, args=["S1", "k5", "e5"], stoichiometry={"S1": -1}
        )
    )


rc = mca.response_coefficients(branched(), to_scan=[*ENZYMES, "K3"])
assert np.allclose(rc.fluxes.loc[RXNS, ENZYMES], C_j_scaled, atol=1e-6)
assert np.allclose(rc.variables.loc[VARS, ENZYMES], C_x_scaled, atol=1e-6)
rc.variables.round(3)

# %% [markdown]
# These are the concentration control coefficients of the hand-built
# $\hat C^x$, and the flux control coefficients (`rc.fluxes`) match
# $\hat C^j$ just as well. Each row of the enzyme columns sums to zero, as
# @eq-summation-scaled demands. The last column is the response to the
# Michaelis constant $K_3$. By @eq-partitioned it must equal
# $\hat C^{y}_3 \, \pi^3_{K_3}$, and $\pi^3_{K_3}$ comes from
# `parameter_elasticities`. Elasticities are evaluated at a given state,
# here the steady state:

# %%
sim = Simulator(branched()).simulate_to_steady_state().get_result().unwrap_or_err()
y_ss = sim.get_new_y0()
pi = mca.parameter_elasticities(branched(), to_scan=["K3"], variables=y_ss)
eps = mca.variable_elasticities(branched(), variables=y_ss)
print(f"pi^3_K3 = {pi.loc['v3', 'K3']:.4f}")
assert np.allclose(rc.combined["K3"], rc.combined["e3"] * pi.loc["v3", "K3"])
assert np.allclose(eps.loc[RXNS, VARS], E * x_ss / j_ss[:, None], atol=1e-6)
eps.round(3)

# %% [markdown]
# The variable elasticities are the scaled $E$: the reaction orders of
# the mass-action terms, the substrate and product elasticities of the
# reversible $v_1$ at $\rho_1 = k_{-1} S_1^* / (k_1 X_0)$, and
# $K_3 / (K_3 + S_2^*)$ for the Michaelis–Menten $v_3$.
#
# **How they are computed.** `variable_elasticities` and
# `parameter_elasticities` at a single state use central finite differences
# of the rate functions with a relative step `displacement` (default
# $10^{-4}$). These are cheap: no simulation, only rate evaluations. With
# `time_points`, both are evaluated along a simulated trajectory, exactly,
# from the same symbolic derivatives that MxlPy uses for Jacobians
# (@sec-ss-mxlpy).
#
# `response_coefficients` first simulates to the steady state
# (@sec-ss-mxlpy) and then asks the runner for steady-state sensitivities.
# For kinetic models, the default runner solves the implicit-function
# system of @eq-ift with symbolic derivatives and the conservation laws
# added, as described in @sec-ss-sens: one steady state and one linear
# solve for all parameters, and the same factorisation as
# @eq-control-matrices. Models that cannot be differentiated symbolically
# (neural-network surrogates, functions sympy cannot parse) fall back to
# central finite differences: every parameter is perturbed by a relative
# step (the runner's `displacement`, default $10^{-3}$) up and down, and
# both steady states are computed in parallel. That costs two steady-state
# simulations per parameter, and its accuracy is limited by the steady-state
# tolerance as in @sec-fd. `runner=KineticRunner(derivatives="finite_difference")`
# forces this path. With `time_points`, `response_coefficients` returns the
# time-dependent response coefficients of @ingalls2003 instead, from one
# integration of the forward sensitivity equations (@sec-forward).
#
# **Local versus global.** A steady-state scan over one enzyme shows the
# locality of @sec-mca-local. On a log–log plot, the flux through the main
# branch is a curve whose slope at $e_i = 1$ is the control coefficient
# (@fig-mca-local). Each scan costs a steady state per point; the control
# coefficients come from one.

# %%
#| label: fig-mca-local
#| fig-cap: "Flux $j_2$ through the main branch of @eq-branched when one enzyme activity is scaled, from `scan.steady_state` (solid). Dashed: the tangent at the reference state, with slope $\\hat C^{j_2}_{e_i}$ from `response_coefficients`. The control coefficients describe the response to small changes; for large ones the curves bend away, and $e_1$ and $e_2$ lose control as they increase."
#| warning: false
factors = np.geomspace(0.1, 10, 21)
fig, ax = plt.subplots(figsize=(6, 3.5))
for color, enzyme in zip(("C0", "C1", "C2"), ("e1", "e2", "e5"), strict=True):
    res = scan.steady_state(branched(), to_scan=pd.DataFrame({enzyme: factors}))
    res.fluxes["v2"].plot(ax=ax, color=color, label=enzyme)
    slope = rc.fluxes.loc["v2", enzyme]
    ax.plot(factors, j_ss[1] * factors**slope, color=color, ls="--", lw=1)
ax.set(
    xscale="log",
    yscale="log",
    ylim=(0.1, 3),
    xlabel="enzyme activity $e_i$ (reference 1)",
    ylabel="flux $j_2$",
)
ax.legend(frameon=False, title="scanned")
plt.show()

# %% [markdown]
# **Supply and demand.** `mca.rate_characteristics` takes the global view
# of a single variable [@hofmeyr2000]. It clamps the variable to a range of
# concentrations around its steady state, recomputes the steady state of
# everything else for each value, and collects the rates of the reactions
# that produce it (*supply*) and consume it (*demand*). Their intersection
# is the steady state, and their log–log slopes there are the elasticities
# of the supply and demand *blocks*, with everything else free to adjust.
# These block elasticities play the role of $\varepsilon^1_S$ and
# $\varepsilon^2_S$ in the two-step pathway, so the same formula,
# $\hat C^j_\mathrm{supply} = \varepsilon_\mathrm{demand} /
# (\varepsilon_\mathrm{demand} - \varepsilon_\mathrm{supply})$, gives the
# control of the supply over the flux through $S_1$:

# %%
#| label: fig-supply-demand
#| fig-cap: "Rate characteristics of $S_1$ in the branched pathway: the supply $v_1$ and the total demand $v_2 + v_5$ with $S_1$ clamped, from `mca.rate_characteristics`. They cross at the steady state (dashed). The slopes there are the block elasticities, which determine how control over the flux is split between supply and demand."
#| warning: false
chars = mca.rate_characteristics(
    branched(), "S1", min_factor=10, max_factor=2, n_points=41
)
log_s = np.log(chars.total_supply.index.to_numpy())
ref = np.argmin(np.abs(log_s - np.log(chars.steady_state_conc)))
eps_supply, eps_demand = (
    np.gradient(np.log(flux.to_numpy()), log_s)[ref]
    for flux in (chars.total_supply, chars.total_demand)
)
c_supply = eps_demand / (eps_demand - eps_supply)
print(
    f"eps_supply = {eps_supply:.3f}, eps_demand = {eps_demand:.3f}, "
    f"C_supply = {c_supply:.3f} (response_coefficients: {rc.fluxes.loc['v1', 'e1']:.3f})"
)
fig, ax = chars.plot_supply_demand()
ax.set(xlabel="$S_1$ (clamped)", ylabel="rate")
plt.show()

# %% [markdown]
# The graphical estimate agrees with the response coefficient up to the
# resolution of the grid. The demand block is slightly more elastic than
# the supply, so the supply holds slightly more than half of the control
# over the flux through $S_1$. (The scan stops below $S_1 = 2$, where $v_1$
# reaches equilibrium and turns negative, which a log–log plot cannot
# show.)
#
# ## Summary
#
# - Elasticities $\varepsilon = \partial \ln v / \partial \ln x$ and
#   $\pi = \partial \ln v / \partial \ln p$ are local properties of single
#   rate laws: apparent kinetic orders, large near equilibrium, small at
#   saturation.
# - Control coefficients are properties of the system: how a steady-state
#   flux or concentration responds to a change of one reaction rate. In
#   matrix form, $C^x = -\Lambda M^{-1} N_R$ and $C^j = I + E C^x$
#   (@eq-control-matrices), with the link matrix $\Lambda$ handling
#   conservation laws.
# - Response coefficients factor into control coefficients times parameter
#   elasticities (@eq-partitioned). For enzyme activities, $\pi = 1$, and
#   control and response coefficients coincide.
# - Flux control coefficients sum to one and concentration control
#   coefficients to zero (summation). Their combination with the
#   elasticities vanishes (connectivity). So control is a shared budget,
#   and a single rate-limiting step is a limiting case.
# - Response coefficients are scaled steady-state sensitivities (@eq-ift).
#   They are local: they predict small changes, not the effect of large
#   overexpression, and they diverge near saddle-node bifurcations.
# - MxlPy computes elasticities (`mca.variable_elasticities`,
#   `mca.parameter_elasticities`) and response coefficients
#   (`mca.response_coefficients`, by the implicit function theorem with a
#   finite-difference fallback), at steady state or along trajectories, and
#   supply–demand rate characteristics (`mca.rate_characteristics`).
#   Response coefficients with respect to parameters that a rate is
#   proportional to, such as enzyme amounts, are the control coefficients.
#
# **In the MxlPy documentation:** *Metabolic control analysis* covers
# elasticities, response coefficients (normalised and unnormalised, by
# sensitivities or finite differences), time-dependent MCA, stability and
# rate characteristics.
