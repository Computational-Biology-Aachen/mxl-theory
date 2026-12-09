# %% [markdown]
# # Models as ODEs {#sec-models}
#
# Almost every method in MxlPy starts from the same object: a system of
# ordinary differential equations (ODEs) for the concentrations of the
# species in a reaction network. This chapter builds that object from its
# parts: the stoichiometry, which says *which* species each reaction
# converts, and the rate laws, which say *how fast*. We then look at what
# the stoichiometry alone tells us before we simulate anything: which
# quantities are conserved, which flux distributions can be steady, and why
# conservation laws make the Jacobian singular. That last point comes back
# in steady-state and stability analysis (@sec-steady-states) and in
# control analysis (@sec-mca).
#
# ## From reactions to differential equations
#
# Take a network of $n$ species and $r$ reactions. Write the species
# concentrations as $x \in \mathbb{R}^n$, the parameters as
# $p \in \mathbb{R}^q$ and the reaction rates as $v(x, p) \in \mathbb{R}^r$.
# Each reaction $j$ changes species $i$ by a fixed number of molecules per
# reaction event: its *stoichiometric coefficient* $N_{ij}$. This is negative
# for a substrate, positive for a product and zero if the species takes no
# part. The rate of change of each species is the sum of all reaction rates,
# each weighted by the species' stoichiometric coefficient:
#
# $$
# \frac{\mathrm{d}x}{\mathrm{d}t} = f(x, p) = N \, v(x, p).
# $$ {#eq-ode}
#
# @eq-ode separates two kinds of information. $N$ is fixed by the network
# structure and the chemistry; it holds no parameters. All the kinetics live
# in $v$. Several useful results follow from $N$ alone, before we know
# anything about $v$ (@sec-conservation, @sec-steady-fluxes).
#
# We use one running example throughout the chapter. Substrate $S$ flows
# into the system. A kinase converts it to a phosphorylated product $P$,
# using up ATP. $P$ is consumed downstream, and ADP is regenerated to ATP:
#
# $$
# \begin{aligned}
# v_\mathrm{in}&: \quad \varnothing \to S \\
# v_1&: \quad S + \mathrm{ATP} \to P + \mathrm{ADP} \\
# v_2&: \quad P \to \varnothing \\
# v_3&: \quad \mathrm{ADP} \to \mathrm{ATP}
# \end{aligned}
# $$ {#eq-example}
#
# With the species ordered as $(S, P, \mathrm{ATP}, \mathrm{ADP})$ and the
# reactions as $(v_\mathrm{in}, v_1, v_2, v_3)$, the stoichiometric matrix is
#
# $$
# N = \begin{pmatrix}
#  1 & -1 &  0 &  0 \\
#  0 &  1 & -1 &  0 \\
#  0 & -1 &  0 &  1 \\
#  0 &  1 &  0 & -1
# \end{pmatrix}.
# $$ {#eq-stoich}
#
# ## Rate laws {#sec-rate-laws}
#
# A rate law gives the rate $v_j$ as a function of concentrations and
# parameters. Three families cover most of what follows.
#
# **Mass action.** For an elementary reaction, the rate is proportional to
# the product of the substrate concentrations, each raised to its
# stoichiometric coefficient: $v = k \prod_i x_i^{|N_{ij}|}$. Both $v_3$
# ($v_3 = k_3 \, [\mathrm{ADP}]$) and $v_1$ ($v_1 = k_1 \, [S] \,
# [\mathrm{ATP}]$) are mass-action rates in our example.
#
# **Michaelis–Menten.** An enzyme-catalysed reaction saturates: when the
# substrate is plentiful, all enzyme is busy, and the rate approaches a
# maximum $V_\mathrm{max}$ [@michaelis1913]:
#
# $$
# v = \frac{V_\mathrm{max} \, s}{K_m + s}.
# $$ {#eq-mm}
#
# $K_m$ is the substrate concentration at half-maximal rate. @eq-mm follows
# from mass-action kinetics of the enzyme–substrate complex, under the
# assumption that the complex is in quasi-steady state. That timescale
# argument is the subject of a later chapter. A reversible version that
# respects thermodynamics (via the Haldane relation [@haldane1930]) appears
# whenever a reaction runs close to equilibrium.
#
# **Hill kinetics.** Cooperative binding makes the response sigmoidal
# [@hill1910]:
#
# $$
# v = \frac{V_\mathrm{max} \, s^h}{K^h + s^h},
# $$ {#eq-hill}
#
# where $h$ is the Hill coefficient. For $h = 1$, @eq-hill is
# Michaelis–Menten. As $h$ grows, the response approaches a switch at
# $s = K$.

# %%
#| label: fig-rate-laws
#| fig-cap: "Common rate laws as a function of substrate concentration. Mass action is linear and never saturates. Michaelis–Menten (Hill coefficient $h=1$) saturates hyperbolically. Larger Hill coefficients give increasingly switch-like responses around $K = 1$."
import matplotlib.pyplot as plt
import numpy as np


def mass_action(k: float, s: float) -> float:
    return k * s


def hill(s: float, vmax: float, k: float, h: float) -> float:
    return vmax * s**h / (k**h + s**h)


s = np.linspace(0, 4, 200)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(s, mass_action(0.5, s), color="black", ls="--", label="mass action")
for h in (1, 2, 4):
    label = "Michaelis–Menten ($h=1$)" if h == 1 else f"Hill, $h={h}$"
    ax.plot(s, hill(s, vmax=1.0, k=1.0, h=h), label=label)
ax.set(xlabel="substrate $s$ / a.u.", ylabel="rate $v$ / a.u.", ylim=(0, 1.2))
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## The example in MxlPy
#
# In MxlPy, a model is assembled exactly along the lines of @eq-ode. Every
# reaction is given a rate function, the arguments it takes, and its
# stoichiometry. For the network in @eq-example we use mass action for
# $v_1$ and $v_3$ and Michaelis–Menten for $v_2$:

# %%
from mxlpy import Model, Simulator


def constant(k: float) -> float:
    return k


def mass_action_2s(k: float, s1: float, s2: float) -> float:
    return k * s1 * s2


def michaelis_menten(s: float, vmax: float, km: float) -> float:
    return vmax * s / (km + s)


def kinase_model() -> Model:
    return (
        Model()
        .add_parameters({"k_in": 1.0, "k1": 1.0, "vmax": 2.0, "km": 0.5, "k3": 1.0})
        .add_variables({"S": 0.0, "P": 0.0, "ATP": 2.0, "ADP": 0.0})
        .add_reaction("v_in", constant, args=["k_in"], stoichiometry={"S": 1})
        .add_reaction(
            "v1",
            mass_action_2s,
            args=["k1", "S", "ATP"],
            stoichiometry={"S": -1, "ATP": -1, "P": 1, "ADP": 1},
        )
        .add_reaction(
            "v2",
            michaelis_menten,
            args=["P", "vmax", "km"],
            stoichiometry={"P": -1},
        )
        .add_reaction(
            "v3",
            mass_action,
            args=["k3", "ADP"],
            stoichiometry={"ADP": -1, "ATP": 1},
        )
    )


model = kinase_model()
model.get_stoichiometries().loc[["S", "P", "ATP", "ADP"], ["v_in", "v1", "v2", "v3"]]

# %% [markdown]
# The table above is $N$ from @eq-stoich: one row per variable, one column
# per reaction. (We reordered the rows and columns to match @eq-stoich;
# MxlPy's own order differs.) Simulating the model integrates @eq-ode numerically from the
# initial conditions:

# %%
#| label: fig-kinase-sim
#| fig-cap: "Time course of the kinase example, starting with no substrate and all adenylates as ATP. All four species change, but ATP + ADP (dashed) stays exactly constant."
variables, fluxes = Simulator(model).simulate(15).get_result().unwrap_or_err()

fig, ax = plt.subplots(figsize=(6, 3.5))
for name in variables.columns:
    ax.plot(variables.index, variables[name], label=name)
ax.plot(
    variables.index,
    variables["ATP"] + variables["ADP"],
    color="black",
    ls="--",
    label="ATP + ADP",
)
ax.set(xlabel="time / a.u.", ylabel="concentration / a.u.")
ax.legend(frameon=False, ncols=3)
plt.show()

# %% [markdown]
# ## Conservation laws {#sec-conservation}
#
# @fig-kinase-sim shows that the total adenylate pool, ATP + ADP, never
# changes. This follows from the structure of the network, not from the rate
# laws or their parameters. Every reaction that consumes ATP produces ADP,
# and vice versa, so the two rows of $N$ add up to zero.
#
# More generally, suppose a row vector $\ell \in \mathbb{R}^n$ satisfies
# $\ell N = 0$. Then by @eq-ode
#
# $$
# \frac{\mathrm{d}}{\mathrm{d}t} (\ell x) = \ell N v(x, p) = 0
# $$ {#eq-conservation}
#
# for *every* rate law. So the weighted sum $\ell x$ stays at its initial
# value forever. Such vectors form the left null space of $N$. Stack a basis
# of it as the rows of a matrix $L$, with $L N = 0$. There are
# $n - \operatorname{rank} N$ independent conservation laws
# [@reder1988; @heinrich1996]. In metabolism they usually express *conserved
# moieties*: a chemical group, such as the adenylate backbone or the NAD
# skeleton, that reactions shuffle between carriers but never create or
# destroy.
#
# For small networks, an exact rational basis is easiest to read:

# %%
import sympy

n_mat = model.get_stoichiometries()
print(f"rank N = {np.linalg.matrix_rank(n_mat.to_numpy())} for {len(n_mat)} variables")
for basis_vector in sympy.Matrix(n_mat.to_numpy().astype(int)).T.nullspace():
    terms = [
        f"{c} {name}"
        for c, name in zip(basis_vector, n_mat.index, strict=True)
        if c != 0
    ]
    print("conserved:", " + ".join(terms))

# %% [markdown]
# For larger networks, exact arithmetic gets expensive. Software then
# computes $L$ in floating point, usually via a QR or singular-value
# decomposition, and has to decide numerically which singular values count
# as zero. @sauro2004 discuss the pitfalls. MxlPy's model quality report
# (`mxlpy.qa`) counts conservation relations from the rank of $N$ in exactly
# this way.
#
# ## Steady-state flux distributions {#sec-steady-fluxes}
#
# The *right* null space of $N$ is just as informative. At a steady state
# $x^*$ we have $N v(x^*, p) = 0$, so every steady-state flux vector lies in
# $\ker N$. Let the columns of $K$ span this kernel. Then
#
# $$
# v^* = K \alpha \quad \text{for some } \alpha \in \mathbb{R}^{r - \operatorname{rank} N}.
# $$ {#eq-kernel}
#
# Which $\alpha$ is realised depends on the kinetics. Which flux
# distributions are possible at all depends only on $N$.

# %%
for basis_vector in sympy.Matrix(n_mat.to_numpy().astype(int)).nullspace():
    print(dict(zip(n_mat.columns, basis_vector, strict=True)))

# %% [markdown]
# Our example has a one-dimensional kernel: at steady state, all four
# reactions must carry the same flux. Inflow fixes it at
# $v^* = k_\mathrm{in} = 1$, and the steady state can then be read off the
# rate laws. With $v_3 = k_3 [\mathrm{ADP}] = 1$ and the pool
# $[\mathrm{ATP}] + [\mathrm{ADP}] = 2$, we get
# $[\mathrm{ADP}]^* = [\mathrm{ATP}]^* = 1$. Then $[S]^* = 1$ from $v_1$,
# and $[P]^* = 0.5$ from $v_2$. We can check that the right-hand side
# vanishes there:

# %%
x_ss = {"S": 1.0, "P": 0.5, "ATP": 1.0, "ADP": 1.0}
model.get_right_hand_side(x_ss)

# %% [markdown]
# ## Why conservation laws make the Jacobian singular {#sec-singular-jacobian}
#
# The Jacobian of the right-hand side is the matrix of partial derivatives
# $J_{ik} = \partial f_i / \partial x_k$. By the chain rule on @eq-ode, it
# factors into stoichiometry and kinetics:
#
# $$
# J = N \, \frac{\partial v}{\partial x}.
# $$ {#eq-jacobian}
#
# The matrix $\partial v / \partial x$ holds the unscaled *elasticities* of
# the reactions, which return in metabolic control analysis (@sec-mca). Multiplying
# @eq-jacobian from the left by $L$ gives $L J = 0$. So every conservation
# law is a left null vector of $J$, and
#
# $$
# \operatorname{rank} J \le \operatorname{rank} N < n
# \quad \text{whenever} \quad L \neq 0.
# $$ {#eq-rank}
#
# The Jacobian is singular, and it has one zero eigenvalue per conservation
# law. This is not a numerical accident; it is guaranteed by the structure.
# We can confirm it for the kinase model with a central finite-difference
# Jacobian:

# %%
import pandas as pd


def numerical_jacobian(
    model: Model, x: dict[str, float], rel_step: float = 1e-6
) -> pd.DataFrame:
    names = list(x)
    jac = np.empty((len(names), len(names)))
    for k, name in enumerate(names):
        h = rel_step * max(1.0, abs(x[name]))
        up = model.get_right_hand_side({**x, name: x[name] + h})
        down = model.get_right_hand_side({**x, name: x[name] - h})
        jac[:, k] = (up - down).loc[names].to_numpy() / (2 * h)
    return pd.DataFrame(jac, index=names, columns=names)


jac = numerical_jacobian(model, x_ss)
print(jac.round(4))
print("eigenvalues:", np.sort_complex(np.linalg.eigvals(jac.to_numpy())).round(4))

# %% [markdown]
# Three eigenvalues have negative real parts. The fourth is zero up to
# finite-difference error. It belongs to the direction ATP + ADP, along
# which the system cannot move.
#
# This matters for every steady-state computation:
#
# - Newton-type steady-state solvers solve linear systems with $J$.
# - Steady-state sensitivities and control coefficients involve $J^{-1}$.
# - The steady state itself is not unique. Every pool size gives a
#   different one, so the initial conditions select it.
#
# Time integration is unaffected. Implicit integrators solve linear systems
# with $I - h \gamma J$, which stay invertible for small step sizes $h$.
#
# ## Reducing the system
#
# The standard remedy is to use the conservation laws to eliminate
# dependent variables [@reder1988; @sauro2004]. Each conservation law
# $\ell x = T$ fixes one variable as a function of the others. Here,
# $[\mathrm{ADP}] = T - [\mathrm{ATP}]$ with total $T = 2$. The remaining
# *independent* variables obey a smaller ODE with a non-singular Jacobian.
#
# In MxlPy, this is a model transformation. Remove ADP as a state variable,
# add the pool size as a parameter, and reintroduce ADP as a *derived*
# quantity: a value computed from other quantities at every evaluation.


# %%
def moiety(x: float, total: float) -> float:
    return total - x


reduced = (
    kinase_model()
    .remove_variable("ADP")
    .add_parameter("A_total", 2.0)
    .add_derived("ADP", moiety, args=["ATP", "A_total"])
)

jac_red = numerical_jacobian(reduced, {"S": 1.0, "P": 0.5, "ATP": 1.0})
print(jac_red.round(4))
print("eigenvalues:", np.sort_complex(np.linalg.eigvals(jac_red.to_numpy())).round(4))

# %% [markdown]
# The zero eigenvalue is gone. The other three eigenvalues match those of
# the full system, because removing the conserved direction leaves the
# dynamics within the pool untouched. The pool size $T$ is now an explicit
# parameter. So "what happens if the cell has more adenylates?" becomes a
# parameter question that scans and sensitivity analysis can answer.
#
# ## Summary
#
# - A kinetic model is $\dot x = N v(x, p)$. The stoichiometry $N$ is fixed by
#   the network; all kinetic parameters sit in the rate laws $v$.
# - The left null space of $N$ gives conservation laws, $L N = 0$. They hold
#   for every rate law and every parameter set.
# - The right null space of $N$ contains every possible steady-state flux
#   distribution.
# - Conservation laws make the Jacobian $J = N \, \partial v / \partial x$
#   singular. Eliminating dependent variables (as derived quantities in
#   MxlPy) restores a non-singular system and turns pool sizes into
#   parameters.
#
# **In the MxlPy documentation:** building models and derived quantities
# (*Basics*), assembling models from parts (*Model composition*), and the
# conservation and stiffness metrics of the model quality report
# (`mxlpy.qa`).
