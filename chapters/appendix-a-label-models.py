# %% [markdown]
# # Isotope label models {#sec-label-models}
#
# Concentrations and fluxes do not always tell the whole story. Two
# pathways that turn the same substrate into the same product, at the
# same total rate, leave identical concentration time courses behind: no
# measurement of concentrations can say how the flux is split between
# them. Feeding the cells a substrate in which some atoms are replaced
# by a stable isotope, usually ${}^{13}\mathrm{C}$ for ${}^{12}\mathrm{C}$,
# changes that. If the two pathways rearrange the carbon skeleton
# differently, the label ends up at different positions of the product,
# and the position tells which pathway it came through.
#
# Isotope labelling is the experimental basis of ${}^{13}\mathrm{C}$
# metabolic flux analysis [@wiechert2001]. Its modelling side is the
# subject of this appendix: how a model of @eq-ode is expanded into a
# model of *isotopomers*, why the expansion leaves the original model
# untouched and only adds observables, why the label dynamics become
# linear at a metabolic steady state, and how MxlPy builds both kinds of
# label model automatically. Throughout, the label is a passive tracer:
# labelled and unlabelled molecules react at the same rates (no kinetic
# isotope effect), and every pool is well mixed.
#
# ## Atom maps and isotopomers {#sec-isotopomers}
#
# Let species $i$ have $c_i$ positions that can carry a label, for
# example its carbon atoms. A *label pattern* $b \in \{0, 1\}^{c_i}$ says
# which of them are labelled, and the molecules of $i$ with pattern $b$
# form an *isotopomer*, with concentration $x_{i,b}$. A species with
# $c_i$ positions has $2^{c_i}$ isotopomers, which add up to the
# original species,
#
# $$
# x_i = \sum_{b \in \{0,1\}^{c_i}} x_{i,b}, \qquad
# \phi_{i,b} = \frac{x_{i,b}}{x_i} .
# $$ {#eq-isotopomers}
#
# The fractions $\phi_{i,b}$ form the *isotopomer distribution* of $i$.
# Patterns are written as strings, $\mathrm{S}_{10}$ being $\mathrm{S}$
# labelled at its first position only.
#
# What happens to the label in a reaction is fixed by its chemistry.
# The *atom map* $\mathcal{A}_r$ of reaction $r$ lists, for every position
# of its products (in the order of the products), which position of its
# substrates (in the order of the substrates) the atom comes from.
# Triose phosphate isomerase, for instance, converts glyceraldehyde
# 3-phosphate into dihydroxyacetone phosphate, and carbon 1 of the
# product is carbon 3 of the substrate: $\mathcal{A} = (3, 2, 1)$. An
# aldolase that joins two trioses into a hexose concatenates the two
# patterns, $\mathcal{A} = (1, \dots, 6)$, and a decarboxylation drops a
# position. Applied to a substrate pattern, the atom map gives the
# product pattern; for the isomerase, $101 \mapsto 101$ and
# $100 \mapsto 001$.
#
# ### The isotopomer expansion {#sec-isotopomer-expansion}
#
# Now take an irreversible reaction $r$ with rate $v_r(x, p)$ and
# labelled substrates $i_1, \dots, i_s$. If isotopomers do not differ in
# their kinetics and the pools are well mixed, a reacting molecule of
# $i_k$ has pattern $b_k$ with probability $\phi_{i_k, b_k}$, and the
# substrates meet independently. So the flux through $r$ splits into one
# *isotopomer reaction* per combination of substrate patterns,
#
# $$
# v_{r, (b_1, \dots, b_s)} = v_r(x, p) \prod_{k=1}^{s} \phi_{i_k, b_k} ,
# $$ {#eq-isotopomer-rate}
#
# which consumes one molecule of each $x_{i_k, b_k}$ and produces the
# product isotopomers whose patterns follow from the concatenated
# substrate pattern by $\mathcal{A}_r$. The rate law is evaluated with
# the *total* concentrations of @eq-isotopomers, so the expansion works
# for any kinetics, including inhibition by labelled species. A
# reversible reaction has to be split into a forward and a backward
# reaction first, because the backward direction moves label from the
# products to the substrates with the inverse atom map.
#
# The expanded model is a model of the form @eq-ode in the isotopomer
# concentrations, and it contains the original one. Summing
# @eq-isotopomer-rate over all pattern combinations gives
# $v_r \prod_k \sum_{b_k} \phi_{i_k, b_k} = v_r$, and every isotopomer
# reaction carries the original stoichiometry, so the totals $x_i$ obey
# exactly the original equations, whatever the label does. Labelling
# adds state variables and observables, not parameters. This is what
# makes labels useful: they are new outputs of the *same* model, in the
# sense of the observation function $o$ of @sec-ident-definitions.
#
# The price is size. A species with $c_i$ positions has $2^{c_i}$
# isotopomers, and a reaction whose substrates carry $c$ positions in
# total splits into $2^{c}$ isotopomer reactions. A hexose has 64
# isotopomers and the aldolase above 64 isotopomer reactions; the
# Calvin–Benson cycle, with its seven-carbon sugar phosphates, quickly
# runs into thousands of equations. Bimolecular reactions also make the
# isotopomer equations nonlinear, through the products in
# @eq-isotopomer-rate. Flux analysis software therefore transforms them,
# into cumomers [@wiechert1999] or elementary metabolite units
# [@antoniewicz2007], which turn the stationary problem into a cascade of
# smaller linear systems and keep only what the measurements need.
#
# ### What can be measured {#sec-label-observables}
#
# Two kinds of label measurement are common, and they see different
# summaries of the isotopomer distribution. NMR resolves positions and
# measures the *positional enrichment*, the fraction of molecules
# labelled at position $k$,
#
# $$
# q_{i,k} = \sum_{b : b_k = 1} \phi_{i,b} .
# $$ {#eq-positional-enrichment}
#
# Mass spectrometry weighs molecules (or fragments of them) and sees only
# how many positions are labelled. It measures the *mass isotopomer
# distribution*, with fractions
#
# $$
# \bar\phi_{i,a} = \sum_{b : |b| = a} \phi_{i,b},
# \qquad a = 0, \dots, c_i ,
# $$ {#eq-mid}
#
# of molecules that are $a$ mass units heavier than the unlabelled one
# ($\mathrm{M}{+}a$). Both are linear functions of the isotopomer
# fractions, but they lose different information, and whether a flux is
# identifiable depends on which one is measured, as the next example
# shows.
#
# ## Labels as extra observables {#sec-label-example}
#
# The running example is the smallest network in which concentrations
# cannot see a flux split. A substrate $\mathrm{S}$ with two carbon atoms
# is supplied at a constant rate $k_\mathrm{in}$ and converted into a
# product $\mathrm{P}$ by two routes, which is then removed,
#
# $$
# \varnothing \xrightarrow{k_\mathrm{in}} \mathrm{S}, \qquad
# \mathrm{S} \xrightarrow{k_\mathrm{A} x_\mathrm{S}} \mathrm{P}, \qquad
# \mathrm{S} \xrightarrow{k_\mathrm{B} x_\mathrm{S}} \mathrm{P}, \qquad
# \mathrm{P} \xrightarrow{k_\mathrm{out} x_\mathrm{P}} \varnothing .
# $$
#
# Route A keeps the carbon order, $\mathcal{A}_\mathrm{A} = (1, 2)$;
# route B swaps the two carbons, $\mathcal{A}_\mathrm{B} = (2, 1)$. The
# totals depend on $k_\mathrm{A}$ and $k_\mathrm{B}$ only through their
# sum, so the split $k_\mathrm{A} / (k_\mathrm{A} + k_\mathrm{B})$ is
# structurally non-identifiable from concentrations
# (@sec-structural-ident). At time zero, with the system at its
# metabolic steady state, the unlabelled supply is replaced by
# $[1\text{-}{}^{13}\mathrm{C}]\mathrm{S}$, labelled at carbon 1 only.
#
# All reactions are unimolecular here, so @eq-isotopomer-rate reduces to
# mass action on each isotopomer: route B, for example, turns
# $\mathrm{S}_{10}$ into $\mathrm{P}_{01}$ at rate $k_\mathrm{B}
# x_{\mathrm{S},10}$. The expansion has $2 \times 4$ equations, built
# below directly from the atom maps.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import expm

PATTERNS = list(itertools.product((0, 1), repeat=2))  # (C1, C2) of S and of P
IDX = {b: i for i, b in enumerate(PATTERNS)}
ATOM_MAPS = {"A": (0, 1), "B": (1, 0)}  # 0-based source position of each atom
K_IN, K_OUT = 1.0, 0.5


def isotopomer_rhs(t, x, k_a, k_b, tracer):
    """Isotopomer expansion: x = (S_00, S_01, S_10, S_11, P_00, ..., P_11)."""
    s, p = x[:4], x[4:]
    ds = -(k_a + k_b) * s
    ds[IDX[tracer]] += K_IN  # the supply carries a single pattern
    dp = -K_OUT * p
    for b in PATTERNS:
        for route, k in (("A", k_a), ("B", k_b)):
            product = tuple(b[j] for j in ATOM_MAPS[route])
            dp[IDX[product]] += k * s[IDX[b]]
    return np.concatenate([ds, dp])


def label_experiment(k_a, k_b, tracer=(1, 0), t_eval=None):
    """Simulate a switch to labelled supply, from the unlabelled steady state."""
    x0 = np.zeros(8)
    x0[IDX[(0, 0)]] = K_IN / (k_a + k_b)  # S* unlabelled
    x0[4 + IDX[(0, 0)]] = K_IN / K_OUT  # P* unlabelled
    t_eval = np.linspace(0, 12, 121) if t_eval is None else t_eval
    sol = solve_ivp(
        isotopomer_rhs,
        (0, t_eval[-1]),
        x0,
        args=(k_a, k_b, tracer),
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.t, sol.y.T


def observables(x):
    """Totals, positional enrichments and mass isotopomers of P."""
    p = x[:, 4:]
    total = p.sum(axis=1)
    phi = p / total[:, None]
    q = np.array([[phi[:, IDX[b]] for b in PATTERNS if b[k]] for k in (0, 1)])
    n_labels = np.array([sum(b) for b in PATTERNS])
    mid = np.array([phi[:, n_labels == a].sum(axis=1) for a in (0, 1, 2)])
    return {
        "S": x[:, :4].sum(axis=1),
        "P": total,
        "q_P": q.sum(axis=1).T,
        "mid_P": mid.T,
    }


SPLITS = {"$k_A, k_B = 0.8, 0.2$": (0.8, 0.2), "$k_A, k_B = 0.2, 0.8$": (0.2, 0.8)}
runs = {name: label_experiment(*k) for name, k in SPLITS.items()}

# %%
# | label: fig-label-split
# | fig-cap: "The two-route network after switching to $[1\\text{-}{}^{13}\\mathrm{C}]$ supply, for two flux splits with the same total. Left: the total product concentration does not change, and is the same for both splits (solid and dashed lines overlap). Middle: the positional enrichment of $\\mathrm{P}$ at carbon 1 tends to the fraction of flux through route A (carbon 2, not shown, receives the rest). Right: the mass isotopomer fractions $\\mathrm{M}{+}0$ and $\\mathrm{M}{+}1$ of $\\mathrm{P}$ coincide for both splits."
fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), layout="constrained")
for (name, (t, x)), color, ls in zip(
    runs.items(), ("C0", "C1"), ("-", "--"), strict=True
):
    obs = observables(x)
    axs[0].plot(t, obs["P"], color=color, ls=ls, label=name)
    axs[1].plot(t, obs["q_P"][:, 0], color=color, ls=ls)
    for a in (0, 1):
        axs[2].plot(t, obs["mid_P"][:, a], color=color, ls=ls)
axs[0].set(xlabel="time $t$", ylabel=r"total $x_\mathrm{P}$", ylim=(0, 2.5))
axs[0].legend(frameon=False, fontsize="small", loc="lower right")
axs[1].set(xlabel="time $t$", ylabel=r"$q_{\mathrm{P},1}$", ylim=(0, 1))
axs[2].set(xlabel="time $t$", ylabel=r"$\bar\phi_{\mathrm{P},a}$", ylim=(0, 1))
axs[2].text(10, 0.85, "M+1", ha="center")
axs[2].text(10, 0.08, "M+0", ha="center")
plt.show()

# %% [markdown]
# The concentrations stay at their steady state, as they must: the
# switch of tracer changes nothing for the totals. The label, in
# contrast, separates the two splits. A molecule of $\mathrm{P}$ made by
# route A carries the label at carbon 1, one made by route B at carbon
# 2, so the positional enrichments approach $k_\mathrm{A} /
# (k_\mathrm{A} + k_\mathrm{B})$ and $k_\mathrm{B} / (k_\mathrm{A} +
# k_\mathrm{B})$. Mass spectrometry would not see this. Both routes make
# $\mathrm{P}$ with exactly one labelled carbon, so the mass isotopomer
# distribution is the same for both splits. In a real experiment one
# would measure a fragment of $\mathrm{P}$ that contains only one of the
# two carbons, which turns the mass isotopomer measurement into a
# positional one.
#
# The Fisher information of @sec-fim makes this quantitative. Take
# $\theta = \log (k_\mathrm{A}, k_\mathrm{B})$, measurements at 16
# times between $t = 0.5$ and $8$, and Gaussian noise with $\sigma =
# 0.02$ on every observable, and compute $\mathcal{I} = S_\chi^\top
# S_\chi$ for different combinations of tracer and measurement. The
# table lists its smallest eigenvalue; zero means that a direction in
# parameter space is invisible to the experiment.

# %%
T_OBS = np.linspace(0.5, 8.0, 16)
SIGMA = 0.02
MEASUREMENTS = {
    "concentrations": ["S", "P"],
    "+ mass isotopomers of P": ["S", "P", "mid_P"],
    "+ positional enrichment of P": ["S", "P", "q_P"],
}
TRACERS = {"[1-13C]": (1, 0), "[1,2-13C]": (1, 1)}


def stacked_outputs(theta, tracer, keys):
    t_eval = np.concatenate([[0.0], T_OBS])
    _, x = label_experiment(*np.exp(theta), tracer=tracer, t_eval=t_eval)
    obs = observables(x[1:])
    return np.concatenate([np.ravel(obs[key]) for key in keys]) / SIGMA


def fisher_information(theta, tracer, keys, h=1e-5):
    """I = S_chi^T S_chi with S_chi from central differences in theta."""
    cols = []
    for j in range(theta.size):
        step = h * np.eye(theta.size)[j]
        up = stacked_outputs(theta + step, tracer, keys)
        down = stacked_outputs(theta - step, tracer, keys)
        cols.append((up - down) / (2 * h))
    s_chi = np.column_stack(cols)
    return s_chi.T @ s_chi


THETA = np.log([0.8, 0.2])
fim_table = pd.DataFrame(
    {
        tracer: {
            name: np.linalg.eigvalsh(fisher_information(THETA, pattern, keys))[0]
            for name, keys in MEASUREMENTS.items()
        }
        for tracer, pattern in TRACERS.items()
    }
)
# eigenvalues below 1e-6 are finite-difference noise around zero
fim_table.map(lambda value: f"{value:.3g}" if value > 1e-6 else "0")

# %% [markdown]
# Only one of the six experiments determines both rate constants:
# $[1\text{-}{}^{13}\mathrm{C}]$ supply with positional measurements.
# Concentrations alone, mass isotopomers, and any measurement with the
# fully labelled tracer all leave the split invisible, because all
# their outputs depend on $k_\mathrm{A} + k_\mathrm{B}$ only; their
# smallest eigenvalues are zero up to finite-difference noise. Choosing the tracer, which positions to label, and what
# to measure is therefore part of the experimental design, and the
# criteria of @sec-experimental-design apply unchanged: the tracer
# pattern is one more design variable of $\mathcal{E}$
# [@mollney1999; @noh2006].
#
# ## Linear label dynamics at metabolic steady state {#sec-linear-labels}
#
# The positional enrichments of @eq-positional-enrichment obey simpler
# equations than the isotopomers. An atom at position $k$ of a product
# comes from exactly one substrate position, $\mathcal{A}_r(k)$, which
# is labelled with probability $q_{\mathrm{src}(r,k)}$, the enrichment of
# that position in its substrate. Counting labelled atoms of species
# $i$ at position $k$ gives $\mathrm{d}(x_i q_{i,k}) / \mathrm{d}t =
# \sum_{r \to i} v_r q_{\mathrm{src}(r,k)} - \sum_{r \leftarrow i} v_r
# q_{i,k}$, the sums running over reactions that produce and consume
# $i$. With the balance of the totals, $\dot x_i = \sum_{r \to i} v_r -
# \sum_{r \leftarrow i} v_r$, this becomes
#
# $$
# x_i \frac{\mathrm{d} q_{i,k}}{\mathrm{d} t}
# = \sum_{r \to i} v_r \left( q_{\mathrm{src}(r,k)} - q_{i,k} \right) .
# $$ {#eq-positional-dynamics}
#
# Each enrichment relaxes towards the flux-weighted mean of the
# enrichments that feed it. @eq-positional-dynamics holds exactly,
# whatever the molecularity of the reactions, because a single atom
# never has to "meet" another one. And it is linear in the enrichments.
# At a metabolic steady state, $x_i = x_i^*$ and $v_r = v_r^*$ are
# constant, so the label dynamics form a linear system with constant
# coefficients: one equation per position instead of $2^{c_i}$ per
# species, solvable in closed form by a matrix exponential
# [@sokol2015]. This is the setting of isotopically non-stationary flux
# analysis: a metabolic steady state, perturbed only by a switch of the
# tracer.
#
# Two properties of @eq-positional-dynamics explain how labelling
# experiments are used. Its steady state solves $\sum_{r \to i} v_r^*
# (q_{\mathrm{src}(r,k)} - q_{i,k}) = 0$, which depends on the fluxes
# only through their ratios and not at all on the pool sizes $x_i^*$.
# Classical, stationary ${}^{13}\mathrm{C}$ flux analysis therefore
# determines relative fluxes and nothing else [@wiechert2001]. The
# approach to that steady state runs on the turnover times $x_i^* /
# \sum_{r \to i} v_r^*$, so the transient carries information about the
# pool sizes as well, which is why non-stationary experiments, with
# their sampling times chosen by design, can determine more
# [@noh2006].
#
# Positional enrichments do not determine the isotopomer distribution,
# though, and mass isotopomers of products of bimolecular reactions
# depend on the joint distribution of the substrate patterns. Fitting
# mass spectrometry data in general needs the full expansion, or the
# cumomer and EMU transformations, which make the problem linear again
# by a different route.
#
# For the two-route network, @eq-positional-dynamics has four equations,
# two for $\mathrm{S}$ (fed by the tracer, $q = (1, 0)$) and two for
# $\mathrm{P}$ (fed by $\mathrm{S}$ through both atom maps). The cell
# below builds the coefficient matrix, solves the system with a matrix
# exponential, and compares the result with the positional enrichments
# from the isotopomer expansion.

# %%
k_a, k_b = SPLITS["$k_A, k_B = 0.8, 0.2$"]
s_ss, p_ss = K_IN / (k_a + k_b), K_IN / K_OUT
tracer_q = np.array([1.0, 0.0])
# q = (q_S1, q_S2, q_P1, q_P2) and dq/dt = W q + w0
W = np.zeros((4, 4))
W[:2, :2] = -K_IN / s_ss * np.eye(2)
for k in range(2):
    W[2 + k, 2 + k] = -(k_a + k_b) * s_ss / p_ss
    for route, rate in (("A", k_a * s_ss), ("B", k_b * s_ss)):
        W[2 + k, ATOM_MAPS[route][k]] += rate / p_ss
w0 = np.concatenate([K_IN / s_ss * tracer_q, np.zeros(2)])
q_inf = np.linalg.solve(W, -w0)
t, x = runs["$k_A, k_B = 0.8, 0.2$"]
q_linear = np.array([q_inf - expm(W * ti) @ q_inf for ti in t])  # q(0) = 0
q_expansion = observables(x)["q_P"]
print("isotopic steady state of P:", q_inf[2:].round(6))
print("max difference to the expansion:", np.abs(q_linear[:, 2:] - q_expansion).max())

# %% [markdown]
# The four linear equations reproduce the eight isotopomer equations to
# integration accuracy, and their steady state is the flux split.
#
# ## Label models in MxlPy {#sec-label-mxlpy}
#
# MxlPy builds both kinds of label model from an ordinary model and two
# dictionaries: `label_variables`, the number of label positions $c_i$ of
# each labelled species, and `label_maps`, the atom map
# $\mathcal{A}_r$ of each reaction, as 0-based indices. As in this
# appendix, entry $k$ of a map is the substrate position that product
# position $k$ receives, counted over the concatenated positions of all
# labelled substrates and products. Triose phosphate isomerase is
# `[2, 1, 0]`.
#
# **The isotopomer expansion.** `LabelMapper.build_model` returns a new
# model with one variable per isotopomer, named `S__10` for
# $\mathrm{S}_{10}$, and a derived `S__total` for each labelled species.
# For each mapped reaction it evaluates the original rate law on the
# totals (as a derived value with the reaction's name), divides it by
# the product of the labelled substrates' totals (`v__scale`), and adds
# one reaction per substrate pattern whose rate is that scale times the
# product of the substrate isotopomers: @eq-isotopomer-rate. This is
# exact for irreversible rate laws; reversible reactions must be split
# into forward and backward reactions, each with its own map. Reactions
# without a map keep their rate law, evaluated on totals. If a reaction
# creates more label positions than its substrates carry, the extra
# positions are filled with label, so supply reactions bring in fully
# labelled material. `initial_labels` puts the initial amount of a
# species into the isotopomer labelled at the given positions; without
# it, everything starts unlabelled.
#
# To feed the network $[1\text{-}{}^{13}\mathrm{C}]$ substrate rather
# than fully labelled substrate, the supply is drawn from an explicit,
# very large source pool $\mathrm{S}_0$, labelled at carbon 1. The
# supply rate is constant, so the source drains all its isotopomers in
# proportion and its pattern does not change.

# %%
import mxlpy.plot as mxlplot
from mxlpy import LabelMapper, LinearLabelMapper, Model, Simulator, fns


def two_routes() -> Model:
    return (
        Model()
        .add_parameters({"k_in": K_IN, "k_a": 0.8, "k_b": 0.2, "k_out": K_OUT})
        .add_variables({"S0": 1e6, "S": 1.0, "P": 2.0})
        .add_reaction(
            "v_in", fns.constant, args=["k_in"], stoichiometry={"S0": -1, "S": 1}
        )
        .add_reaction(
            "v_a",
            fns.mass_action_1s,
            args=["S", "k_a"],
            stoichiometry={"S": -1, "P": 1},
        )
        .add_reaction(
            "v_b",
            fns.mass_action_1s,
            args=["S", "k_b"],
            stoichiometry={"S": -1, "P": 1},
        )
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["P", "k_out"], stoichiometry={"P": -1}
        )
    )


LABEL_VARIABLES = {"S0": 2, "S": 2, "P": 2}
LABEL_MAPS = {"v_in": [0, 1], "v_a": [0, 1], "v_b": [1, 0], "v_out": [0, 1]}

mapper = LabelMapper(
    two_routes(), label_variables=LABEL_VARIABLES, label_maps=LABEL_MAPS
)
label_model = mapper.build_model(initial_labels={"S0": 0})
print("variables:", label_model.get_variable_names())
print(
    "reactions of route B:", [r for r in label_model.get_reaction_names() if "v_b" in r]
)

T_GRID = np.linspace(0, 12, 121)
isotopomers = (
    Simulator(label_model).simulate_time_course(T_GRID).get_result().unwrap_or_err()
).variables
q_mxlpy = np.column_stack(
    [
        isotopomers[mapper.get_isotopomers_of_at_position("P", k)].sum(axis=1)
        / isotopomers["P__total"]
        for k in (0, 1)
    ]
)
print(
    "max difference to the hand-built expansion:", np.abs(q_mxlpy - q_expansion).max()
)

# %% [markdown]
# Besides `get_isotopomers_of_at_position`, which collects the
# isotopomers for @eq-positional-enrichment, the mapper has
# `get_isotopomers_of_with_n_labels` for the mass isotopomers of
# @eq-mid, and `get_isotopomers_by_regex` for any other grouping. The
# label model is an ordinary MxlPy model, so it can be simulated, scanned
# and fitted like any other.
#
# **Linear label models.** `LinearLabelMapper.build_model` builds the
# positional model of @eq-positional-dynamics instead. It takes the same
# two dictionaries plus the steady-state concentrations and fluxes of
# the original model, as `pd.Series`, which become parameters. Its
# variables, named `S__0` and `S__1`, are the positional enrichments
# $q_{\mathrm{S},1}$ and $q_{\mathrm{S},2}$. Every mapped atom becomes
# a reaction with rate $v_r^* q_\mathrm{src}$ and stoichiometry $-1 /
# x^*$ on the source position and $+1 / x^*$ on the product position,
# which sums to @eq-positional-dynamics at the steady state. Atoms that
# enter from outside the labelled species come from a parameter `EXT`,
# the enrichment of the external pool (`external_label`, default
# $1$), the same for every position; atoms that leave are dropped.
# Species not in `label_variables`, such as cofactors, are ignored, and
# stoichiometries must be plain numbers. Here the large source pool
# again supplies the position-specific tracer.

# %%
concs, fluxes = Simulator(two_routes()).simulate(20).get_result().unwrap_or_err()
linear_mapper = LinearLabelMapper(
    two_routes(), label_variables=LABEL_VARIABLES, label_maps=LABEL_MAPS
)
linear_model = linear_mapper.build_model(
    concs=concs.iloc[-1], fluxes=fluxes.iloc[-1], initial_labels={"S0": 0}
)
enrichments = (
    Simulator(linear_model).simulate_time_course(T_GRID).get_result().unwrap_or_err()
).variables
print("variables:", linear_model.get_variable_names())
print(
    "max difference to the isotopomer model:",
    np.abs(enrichments[["P__0", "P__1"]].to_numpy() - q_mxlpy).max(),
)

# %%
# | label: fig-label-mxlpy
# | fig-cap: "Positional enrichments of $\\mathrm{S}$ and $\\mathrm{P}$ in the two-route network ($k_\\mathrm{A} = 0.8$, $k_\\mathrm{B} = 0.2$), plotted with `plot.relative_label_distribution`: from the isotopomer model of `LabelMapper` (coloured) and from the linear model of `LinearLabelMapper` (black dotted). The two agree, and $\\mathrm{P}$ is labelled at C1 and C2 in the ratio of the two routes."
fig, axs = mxlplot.relative_label_distribution(
    mapper, isotopomers, subset=["S", "P"], n_cols=2, row_height=2.6
)
for ax, name in zip(axs, ["S", "P"], strict=True):
    for k in (0, 1):
        ax.plot(T_GRID, enrichments[f"{name}__{k}"], color="k", ls=":", lw=1.5)
    ax.set(xlabel="time $t$", ylabel="positional enrichment", ylim=(0, 1.05))
plt.show()

# %% [markdown]
# The two models agree to about $10^{-5}$, the amount by which the
# enrichment of the finite source pool drifts in the linear model over
# the simulated time.
#
# The `label-models` notebook applies both mappers to triose phosphate
# isomerase and aldolase, where aldolase joins two labelled trioses and
# the isotopomer model has $2^6$ isotopomers of fructose bisphosphate.
# The linear model needs six positions instead.
#
# ## Summary
#
# - An isotopomer is a species with a given label pattern $b$; a species
#   with $c_i$ label positions has $2^{c_i}$ of them. Atom maps
#   $\mathcal{A}_r$ say where every atom of a product comes from.
# - The isotopomer expansion splits each irreversible reaction into one
#   reaction per substrate pattern, with rate $v_r \prod_k \phi_{i_k,
#   b_k}$ (@eq-isotopomer-rate). Summed over patterns, it gives back the
#   original model: labels add observables, not parameters.
# - NMR measures positional enrichments, mass spectrometry mass
#   isotopomer distributions. Which one is measured, and which tracer is
#   fed, decides which fluxes are identifiable; in the two-route example
#   only a position-specific tracer with positional measurements
#   determines the split.
# - Positional enrichments obey @eq-positional-dynamics, which is linear
#   and has constant coefficients at a metabolic steady state. Its
#   steady state depends only on flux ratios, its transient also on
#   pool sizes.
# - MxlPy's `LabelMapper` builds the full isotopomer expansion from an
#   ordinary model, `LinearLabelMapper` the linear positional model at a
#   given steady state; both return ordinary models that can be
#   simulated, scanned and fitted.
#
# **In the MxlPy documentation:** *Labeled models* (`LabelMapper`,
# `LinearLabelMapper`, external and initial labels).
