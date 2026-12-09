# %% [markdown]
# # Compartments and units {#sec-compartments}
#
# @eq-ode treats the state $x$ as concentrations in one well-mixed
# volume. Cells are not like that. Metabolites move between the cytosol,
# mitochondria, chloroplasts and the thylakoid lumen, whose volumes
# differ by an order of magnitude or more, and a cell that grows dilutes
# everything it contains. This appendix shows what changes when a model
# has more than one volume: why the balance equations are statements
# about *amounts*, why transport between compartments of different
# volume needs volume factors in the stoichiometry, and how volumes enter
# rate laws. The second half is about units, which are the cheapest
# check that a model is written down correctly: when they are consistent,
# what an inconsistency reveals, what it cannot reveal, and how missing
# units can be inferred. The last section shows how MxlPy represents
# both.
#
# ## Amounts and concentrations {#sec-amounts}
#
# Stoichiometric coefficients count molecules: one reaction event of
# $\mathrm{S} \to \mathrm{P}$ removes one molecule of $\mathrm{S}$ and
# adds one of $\mathrm{P}$, wherever the two molecules are. The mass
# balance is therefore exact for *amounts*. Let $V_i$ be the volume of
# the compartment that contains species $i$, $\tilde x_i = V_i x_i$ the
# amount of $i$, and $\tilde v_j$ the rate of reaction $j$ in amount per
# time (reaction events per time, divided by Avogadro's number). Then
#
# $$
# \frac{\mathrm{d}\tilde x}{\mathrm{d}t} = N \tilde v(x, p) .
# $$ {#eq-amount-balance}
#
# Dividing row $i$ by a constant volume $V_i$ gives the concentrations,
#
# $$
# \frac{\mathrm{d}x_i}{\mathrm{d}t}
#   = \frac{1}{V_i} \sum_{j=1}^{r} N_{ij} \tilde v_j .
# $$ {#eq-conc-balance}
#
# Rate laws, however, are usually written per volume, in concentration
# per time, because that is how enzyme kinetics is measured: $V_\mathrm{max}$
# in mM/s, not in mmol/s. A rate $v_j$ per volume refers to some
# *reference volume* $V_{\mathrm{ref},j}$, usually that of the compartment
# in which the reaction takes place, with $\tilde v_j = V_{\mathrm{ref},j}
# v_j$. Inserted into @eq-conc-balance,
#
# $$
# \frac{\mathrm{d}x_i}{\mathrm{d}t}
#   = \sum_{j=1}^{r} N_{ij} \frac{V_{\mathrm{ref},j}}{V_i} \, v_j ,
# \qquad
# \frac{\mathrm{d}x}{\mathrm{d}t}
#   = \operatorname{diag}(V)^{-1} N \operatorname{diag}(V_\mathrm{ref}) \, v .
# $$ {#eq-volume-factors}
#
# If all species and reactions share one compartment, the volume factors
# are all one and @eq-volume-factors is @eq-ode. This is why a model of
# a single compartment can be read as a model of amounts or of
# concentrations alike: the equations are identical. As soon as a
# reaction connects compartments of different volume, they are not. The
# matrix that multiplies $v$ is no longer the matrix of integers that
# counts molecules, but $N$ scaled by volume ratios.
#
# ### Transport between compartments {#sec-transport}
#
# Take a metabolite that diffuses passively from a compartment of volume
# $V_1$ into one of volume $V_2 = V_1 / 10$, roughly the ratio of
# cytosol to mitochondria. Across a membrane of area $A$ with
# permeability $k$ (a length per time), the amount transported per time
# is $\tilde v = A k (x_1 - x_2)$, and @eq-conc-balance gives
#
# $$
# \frac{\mathrm{d}x_1}{\mathrm{d}t} = -\frac{\tilde v}{V_1}, \qquad
# \frac{\mathrm{d}x_2}{\mathrm{d}t} = +\frac{\tilde v}{V_2} .
# $$ {#eq-transport}
#
# The same flux of molecules raises the concentration in the small
# compartment ten times faster than it lowers the one in the large
# compartment. A model that writes the transport rate per volume of
# compartment 1, $v = \tilde v / V_1$, and then uses the stoichiometry
# $(-1, +1)$ as for a reaction inside one compartment, gets the first
# equation right and the second one wrong by the factor $V_1 / V_2$. It
# also conserves the wrong quantity. The conservation law of
# @eq-transport is $\ell = (V_1, V_2)$: the total *amount* $V_1 x_1 + V_2
# x_2$ stays constant, while the sum of the concentrations does not. In
# general, a conservation law $\ell N = 0$ of @sec-conservation conserves
# $\ell \tilde x = \ell \operatorname{diag}(V) x$, so in concentration
# coordinates the conservation-law matrix becomes $L \operatorname{diag}(V)$.
#
# Both versions are easy to build in MxlPy; the volume factors enter as
# derived stoichiometries, which @sec-compartments-mxlpy explains.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from mxlpy import Model, Simulator
from mxlpy.types import Derived

V1, V2, KA = 1.0, 0.1, 0.2  # volumes and A * k


def diffusion(x1: float, x2: float, ka: float) -> float:
    """Amount transported per time, A k (x1 - x2)."""
    return ka * (x1 - x2)


def per_volume(ka: float, v: float) -> float:
    """A rate constant per volume, A k / V."""
    return ka / v


def minus_inverse(v: float) -> float:
    return -1.0 / v


def inverse(v: float) -> float:
    return 1.0 / v


def transport_correct() -> Model:
    """Amount flux with volume factors in the stoichiometry, @eq-transport."""
    return (
        Model()
        .add_parameters({"V1": V1, "V2": V2, "kA": KA})
        .add_variables({"x1": 1.0, "x2": 0.0})
        .add_reaction(
            "v",
            diffusion,
            args=["x1", "x2", "kA"],
            stoichiometry={
                "x1": Derived(fn=minus_inverse, args=["V1"]),
                "x2": Derived(fn=inverse, args=["V2"]),
            },
        )
    )


def transport_naive() -> Model:
    """Rate per volume of compartment 1, stoichiometry (-1, +1)."""
    return (
        Model()
        .add_parameters({"V1": V1, "V2": V2, "kA": KA})
        .add_variables({"x1": 1.0, "x2": 0.0})
        .add_derived("k1", per_volume, args=["kA", "V1"])
        .add_reaction(
            "v",
            diffusion,
            args=["x1", "x2", "k1"],
            stoichiometry={"x1": -1, "x2": 1},
        )
    )


runs = {
    name: Simulator(build()).simulate(15).get_result().unwrap_or_err().variables
    for name, build in (("correct", transport_correct), ("naive", transport_naive))
}
for name, conc in runs.items():
    amount = V1 * conc["x1"] + V2 * conc["x2"]
    print(
        f"{name:8s} x1 = {conc['x1'].iloc[-1]:.3f}, x2 = {conc['x2'].iloc[-1]:.3f}, "
        f"amount {amount.iloc[0]:.3f} -> {amount.iloc[-1]:.3f}"
    )

# %%
# | label: fig-transport
# | fig-cap: "Passive diffusion from a compartment of volume $V_1$ into one of volume $V_2 = V_1 / 10$, starting with all material in compartment 1. Left: concentrations with the volume factors of @eq-transport (solid) and with the stoichiometry $(-1, +1)$ of a single compartment (dashed). Both equilibrate at equal concentrations, but at different values. Right: the total amount $V_1 x_1 + V_2 x_2$ is conserved only with the volume factors; the naive model loses material."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3), layout="constrained")
for (name, conc), ls in zip(runs.items(), ("-", "--"), strict=True):
    conc["x1"].plot(ax=ax1, color="C0", ls=ls, label=f"$x_1$, {name}")
    conc["x2"].plot(ax=ax1, color="C1", ls=ls, label=f"$x_2$, {name}")
    (V1 * conc["x1"] + V2 * conc["x2"]).plot(ax=ax2, color="k", ls=ls, label=name)
ax1.set(xlabel="time $t$", ylabel="concentration", ylim=(0, 1.05))
ax2.set(xlabel="time $t$", ylabel=r"amount $V_1 x_1 + V_2 x_2$", ylim=(0, 1.05))
ax1.legend(frameon=False, fontsize="small", ncols=2)
ax2.legend(frameon=False, fontsize="small")
plt.show()

# %% [markdown]
# The naive model reaches the same kind of equilibrium, equal
# concentrations on both sides, but at half the initial concentration
# instead of $V_1 / (V_1 + V_2) \approx 0.91$ of it, and on its way it
# destroys almost half of the material. Nothing in its output looks
# suspicious, which is what makes this error common.
#
# ### Volumes in rate laws {#sec-volume-rate-laws}
#
# When the states are amounts, as in @eq-amount-balance, every rate law
# has to be converted from concentrations, $x_i = \tilde x_i / V_i$. For
# the transport above,
#
# $$
# \tilde v = A k \left( \frac{\tilde x_1}{V_1} - \frac{\tilde x_2}{V_2} \right)
#          = \tilde k_1 \tilde x_1 - \tilde k_2 \tilde x_2 ,
# \qquad \tilde k_i = \frac{A k}{V_i} .
# $$ {#eq-rate-factors}
#
# @hofmeyr2020 recommends exactly this form for compartmentalised
# networks: amounts as state variables, and the kinetic constants
# multiplied by the size of the place where the reaction happens and
# divided by the volume of each reactant's compartment, into *rate
# factors* $\tilde k_i$ (a first-order rate constant on an amount, in
# 1/time). Stoichiometries then stay the integers that count molecules,
# conservation laws keep their integer form, and every volume sits in
# a parameter where it can be seen. Reactions on a membrane fit the
# same scheme with $A$ in place of a volume, and membrane-bound species
# have amounts per area.
#
# The conversion is not neutral for higher-order kinetics. A bimolecular
# mass-action reaction in volume $V$ has $\tilde v = V k x_1 x_2 = (k /
# V) \tilde x_1 \tilde x_2$, so its amount-based constant scales with
# $1 / V$, while a first-order constant inside one compartment does not.
# A rate constant measured in a test tube therefore cannot be reused as
# an amount-based constant in a compartment of another size; the
# concentration-based constant can.
#
# ### Changing volumes {#sec-volume-change}
#
# If a volume changes, @eq-conc-balance acquires a second term. With
# $x_i = \tilde x_i / V_i$ and the product rule,
#
# $$
# \frac{\mathrm{d}x_i}{\mathrm{d}t}
#   = \frac{1}{V_i} \sum_{j=1}^{r} N_{ij} \tilde v_j
#   - \frac{x_i}{V_i} \frac{\mathrm{d}V_i}{\mathrm{d}t} .
# $$ {#eq-dilution}
#
# The second term is *dilution*: a cell whose volume grows at the
# relative rate $\dot V_i / V_i$ lowers each concentration by $x_i \dot
# V_i / V_i$ per time, even for a species that no reaction touches. Growth dilution
# acts like first-order degradation and is often modelled as such. In
# amount coordinates nothing changes, @eq-amount-balance still holds;
# only the rate laws, which depend on $\tilde x_i / V_i$, see the
# volume. This is one more reason to make amounts the state variables
# whenever volumes are not constant. SBML makes the same choice: when a
# compartment changes size, the amounts of its species are kept and
# their concentrations follow [@hucka2003; @keating2020].
#
# ## Units {#sec-units}
#
# Every quantity in a model has a *dimension*, and in a correct equation
# all terms that are added, subtracted or compared have the same one.
# This principle of *dimensional homogeneity* is the cheapest consistency
# check there is: it costs no simulation and needs no data. The base
# dimensions that matter in biochemical models are amount $\mathsf{N}$,
# length $\mathsf{L}$ and time $\mathsf{T}$ (volume being
# $\mathsf{L}^3$), sometimes mass, temperature or light. Write $[q]$ for
# the unit of a quantity $q$ and
#
# $$
# [q] = \mathsf{N}^{a} \mathsf{L}^{b} \mathsf{T}^{c}
# \quad \Longleftrightarrow \quad
# \operatorname{dim}(q) = (a, b, c) \in \mathbb{Q}^3 .
# $$ {#eq-dimension-vector}
#
# A concentration has $\operatorname{dim}(x) = (1, -3, 0)$, a time
# $(0, 0, 1)$. The exponent vectors turn the rules for units into linear
# algebra:
#
# - products add, $\operatorname{dim}(q_1 q_2) = \operatorname{dim}(q_1)
#   + \operatorname{dim}(q_2)$, and powers scale,
#   $\operatorname{dim}(q^e) = e \operatorname{dim}(q)$;
# - sums, differences, comparisons and the two sides of an equation
#   require equal vectors, $\operatorname{dim}(q_1 + q_2) =
#   \operatorname{dim}(q_1) = \operatorname{dim}(q_2)$;
# - arguments of $\exp$, $\log$ and other transcendental functions must
#   be dimensionless, $\operatorname{dim} = 0$, which is why equilibrium
#   constants appear as ratios and $\log K_m$ really means $\log (K_m /
#   1\,\mathrm{mM})$.
#
# ### Consistency of the differential equations {#sec-unit-consistency}
#
# For a model of the form @eq-volume-factors, every term of the
# right-hand side must have the unit of $\mathrm{d}x_i / \mathrm{d}t$:
#
# $$
# \operatorname{dim}(x_i) - \operatorname{dim}(t)
#   = \operatorname{dim}(N_{ij}) + \operatorname{dim}(v_j)
#   \quad \text{for every } j \text{ with } N_{ij} \neq 0 .
# $$ {#eq-unit-ode}
#
# Integer stoichiometries are dimensionless, so a reaction that changes
# species in different units (a transport from a concentration into an
# amount, or into a membrane density) cannot satisfy @eq-unit-ode with
# integer coefficients, and the check flags it. This is how units catch
# a missing volume: in @eq-transport with $x$ in mM and $\tilde v$ in
# mmol/s, the factors $1 / V_i$ in 1/L are needed to make the equation
# consistent.
#
# Units can't catch everything, though. The naive model of
# @fig-transport is dimensionally consistent: it divides by $V_1$ and
# multiplies by a dimensionless $1$ where @eq-transport has $V_1 / V_2$.
# Any wrong dimensionless factor, a ratio of volumes, a stoichiometric
# coefficient of 2 written as 1, a $\log_{10}$ for a natural logarithm,
# passes every unit check. Dimensional analysis doesn't notice a wrong
# *scale* either: mM and M have the same dimension. A check of *units*,
# not only dimensions, does notice it, which is why it pays to compare
# both.
#
# The choice of units also matters numerically. The absolute tolerance
# of a solver is a number, not a quantity, so whether a species is
# resolved depends on the unit it is expressed in (@sec-tolerances), and
# parameters that span many orders of magnitude are better fitted on a
# log scale (@sec-fit-transform). Rewriting a model in dimensionless
# variables, scaling each by a characteristic value, removes this
# arbitrariness altogether and reduces the number of parameters to the
# number of independent dimensionless groups, by the Buckingham
# $\pi$ theorem [@buckingham1914]. The singular perturbation parameter
# $\varepsilon$ of @sec-singular-perturbation came out of exactly such a
# rescaling.
#
# ### Unit inference {#sec-unit-inference}
#
# In practice only some units are written down, typically those of
# measured species, volumes and time, and the rest follow. Since each
# rule above is linear in the exponent vectors, every product, sum and
# differential equation of the model contributes linear equations
# @eq-unit-ode to a system whose unknowns are the exponent vectors of
# the parameters. For Michaelis–Menten kinetics (@eq-mm) with $s$ in mM
# and time in seconds, the sum $K_m + s$ gives $\operatorname{dim}(K_m)
# = \operatorname{dim}(s)$, and the differential equation gives
# $\operatorname{dim}(V_\mathrm{max}) + \operatorname{dim}(s) -
# \operatorname{dim}(K_m + s) = \operatorname{dim}(s) -
# \operatorname{dim}(t)$, so $V_\mathrm{max}$ is in mM/s.
#
# Like any linear system, this one has three possible outcomes. If it
# is consistent and has full rank, every unit is determined. If it is
# inconsistent, the model has a dimensional error, and the equations
# involved point to it. If it is rank deficient, some units are not
# determined: a rate $k e x$ with an unknown rate constant $k$ and an
# unknown enzyme amount $e$ fixes only $\operatorname{dim}(k) +
# \operatorname{dim}(e)$. This is the unit-level version of a
# structurally non-identifiable product of parameters
# (@sec-structural-ident), and the remedy is the same: fix one of them.
#
# ## Compartments and units in MxlPy {#sec-compartments-mxlpy}
#
# MxlPy has no compartment object. A volume is an ordinary parameter,
# and the model author decides between the two formulations above,
# following the recommendations of @hofmeyr2020 in the
# `compartmentalisation` notebook:
#
# - **Amounts as variables.** States are amounts, concentrations are
#   derived values `fns.div(n, V)`, rate laws take the concentrations or
#   rate factors (@eq-rate-factors, derived parameters), and
#   stoichiometries are the integers of @eq-amount-balance. An
#   `InitialAssignment` computes the initial amount from a measured
#   concentration and the volume.
# - **Concentrations as variables.** States are concentrations, and the
#   volume factors of @eq-volume-factors go into the stoichiometry as
#   `Derived` values, as in `transport_correct` above.
#
# Because both are ordinary MxlPy constructs, a change of volume, in a
# scan or a fit, propagates through all derived values automatically.
# The amount-based version of the transport example looks as follows,
# with units attached to some of the components.

# %%
from mxlpy import fns
from mxlpy import units as u
from mxlpy.types import InitialAssignment
from sympy.physics.units import liter, second

mM = u.mmol / liter


def transport_amounts() -> Model:
    """Amounts as variables, concentrations as derived values."""
    return (
        Model()
        .add_parameter("V1", V1, unit=liter)
        .add_parameter("V2", V2, unit=liter)
        .add_parameter("kA", KA)
        .add_parameter("x1_init", 1.0, unit=mM)
        .add_variable("n1", InitialAssignment(fn=fns.mul, args=["x1_init", "V1"]))
        .add_variable("n2", 0.0, unit=u.mmol)
        .add_derived("x1", fns.div, args=["n1", "V1"])
        .add_derived("x2", fns.div, args=["n2", "V2"])
        .add_reaction(
            "v",
            diffusion,
            args=["x1", "x2", "kA"],
            stoichiometry={"n1": -1, "n2": 1},
        )
    )


amounts = Simulator(transport_amounts()).simulate(15).get_result().unwrap_or_err()
print(
    "max |x - x_correct| =",
    (amounts.variables[["x1", "x2"]] - runs["correct"]).abs().max().max(),
)

# %% [markdown]
# The `.variables` of the result contain both the amounts and the
# derived concentrations, and the concentrations agree with
# `transport_correct` up to the solver tolerance.
#
# **Units.** Parameters, variables, derived values and reactions accept
# a `unit`, a `sympy.physics.units` expression; `mxlpy.units` re-exports
# the common units and adds aliases such as `mmol`, `mmol_s` or `ppfd`.
# Two methods use them.
#
# - `Model.infer_units(time_unit)` propagates the known units until
#   nothing changes. It runs forward through the functions of derived
#   values, reactions and readouts (all of whose argument units are
#   known), backward through the differential equations (@eq-unit-ode,
#   from a variable to the reactions it takes part in and back), and
#   backward through functions, solving a function for one argument
#   whose unit is unknown when the units of all other arguments and of
#   its output are known. Functions are converted to SymPy expressions
#   for this. Explicit units are anchors and are never overwritten;
#   when two routes give units of different dimension, the component is
#   reported as a `Conflict`. The model is not modified;
#   `UnitInference.apply_to(model)` writes the inferred units back.
# - `Model.check_units(time_unit)` compares, for every variable with a
#   unit, each reaction's contribution $N_{ij} v_j$ (with the unit of a
#   derived stoichiometry included) to $[x_i] / [t]$, as in
#   @eq-unit-ode, and reports each mismatch with the expected and
#   obtained unit. `qa.report(model, time_unit=...)` includes the result
#   as one row of its quality report, next to the unit coverage.
#
# For the transport model, the units of the volumes, of one initial
# concentration and of one amount determine everything else.

# %%
import sympy


def fmt_unit(unit: sympy.Expr | None) -> str:
    """Short form of a unit via its .mxl.json representation."""
    if unit is None:
        return "unknown"
    if not isinstance(unit, sympy.Expr):  # a Conflict
        return "CONFLICT"
    abbrev = {"mole": "mol", "litre": "L", "second": "s"}
    prefix = {"milli": "m"}
    factors = u.unit_to_json(unit)["factors"]
    parts = [
        prefix.get(f.get("prefix", ""), "")
        + abbrev.get(f["kind"], f["kind"])
        + ("" if f["exponent"] == 1 else f"^{f['exponent']}")
        for f in factors
    ]
    return " ".join(parts) or "1"


model = transport_amounts()
inferred = model.infer_units(time_unit=second)
pd.DataFrame(
    [
        (kind, name, fmt_unit(unit))
        for kind, entries in (
            ("parameter", inferred.parameters),
            ("variable", inferred.variables),
            ("derived", inferred.derived),
            ("reaction", inferred.reactions),
        )
        for name, unit in entries.items()
    ],
    columns=["kind", "name", "unit"],
).set_index(["kind", "name"])

# %% [markdown]
# The amount `n1` gets its unit from its initial assignment, the
# reaction from the differential equation of `n2`, the concentrations
# from their division by a volume, and $Ak$ last, by solving the rate
# law for its only unknown argument: L/s, a volume per time. With the
# inferred units written back, `check_units` confirms both differential
# equations. The same check runs on the two concentration-based models
# of @fig-transport once their concentrations and $Ak$ (in L/s) have
# units.

# %%
inferred.apply_to(model)
print("amounts:", model.check_units(second).correct_diff_eqs())


def with_units(m: Model) -> Model:
    m.update_parameter("V1", unit=liter)
    m.update_parameter("V2", unit=liter)
    m.update_parameter("kA", unit=liter / second)
    m.update_variable("x1", 1.0, unit=mM)
    m.update_variable("x2", 0.0, unit=mM)
    return m


for name, build in (("correct", transport_correct), ("naive", transport_naive)):
    check = with_units(build()).check_units(second)
    print(f"{name}:", check.correct_diff_eqs())

# %% [markdown]
# All three pass, including the naive model, whose error is a
# dimensionless factor (@sec-unit-consistency). A model that forgets the
# volume altogether, using the amount flux $A k (x_1 - x_2)$ directly as
# the rate of change of both concentrations, is caught, and the check
# reports the expected and the obtained unit.

# %%


def transport_forgotten_volume() -> Model:
    return (
        Model()
        .add_parameters({"V1": V1, "V2": V2, "kA": KA})
        .add_variables({"x1": 1.0, "x2": 0.0})
        .add_reaction(
            "v", diffusion, args=["x1", "x2", "kA"], stoichiometry={"x1": -1, "x2": 1}
        )
    )


check = with_units(transport_forgotten_volume()).check_units(second)
for var, per_reaction in check.per_variable.items():
    for rxn, result in per_reaction.items():
        if result is True:
            continue
        print(
            f"d{var}/dt, {rxn}: expected {fmt_unit(result.expected)}, "
            f"obtained {fmt_unit(result.obtained)}"
        )

# %% [markdown]
# Inference has the limits of propagation. Because a function is
# solved for one unknown argument at a time, Michaelis–Menten kinetics
# with only the unit of the substrate known stays unresolved, although
# the sum $K_m + s$ alone determines $[K_m]$ (@sec-unit-inference). Once
# $V_\mathrm{max}$ has a unit, $K_m$ follows. Inference compares
# dimensions, not scales: two routes that give mM and M for the same
# quantity are not a conflict (the first one wins), whereas
# `check_units` compares units exactly and reports such a mismatch.

# %%


def michaelis_menten(vmax_unit: sympy.Expr | None) -> Model:
    return (
        Model()
        .add_parameter("vmax", 1.0, unit=vmax_unit)
        .add_parameter("km", 0.5)
        .add_variable("S", 1.0, unit=mM)
        .add_reaction(
            "v",
            fns.michaelis_menten_1s,
            args=["S", "vmax", "km"],
            stoichiometry={"S": -1},
        )
    )


for vmax_unit in (None, mM / second):
    result = michaelis_menten(vmax_unit).infer_units(time_unit=second)
    print({name: fmt_unit(unit) for name, unit in result.parameters.items()})

# %% [markdown]
# **Exchange formats.** The SBML importer (built on pysbml) keeps
# compartment sizes as parameters, or as variables if they change, and
# converts species given as concentrations into amount variables with a
# derived concentration `{name}_conc`: it substitutes the concentration
# into the rate laws, which then return rates per volume, multiplies
# the stoichiometries by the compartment size (@eq-volume-factors
# multiplied by $V_i$), and applies the product rule behind
# @eq-dilution to rate rules when the compartment changes. Imported
# compartmentalised models therefore integrate amounts. The SBML exporter
# writes all species into a single default compartment of size 1, so
# volumes defined as MxlPy parameters are exported as ordinary
# parameters. In MxlPy's JSON format, units are stored as lists of
# factors, each a kind, an optional SI prefix and an exponent, the unit
# definitions of SBML; `units.unit_to_json` and `units.unit_from_json`
# convert between those and SymPy, and `fmt_unit` above reads them.
#
# ## Summary
#
# - Stoichiometric coefficients count molecules, so the balance
#   @eq-amount-balance holds for amounts. With rates per volume, a
#   reaction between compartments of different volume needs the volume
#   factors $V_{\mathrm{ref},j} / V_i$ of @eq-volume-factors in its
#   stoichiometry, and conservation laws conserve amounts,
#   $\ell \operatorname{diag}(V) x$.
# - With amounts as variables, stoichiometries stay integers and the
#   volumes move into the rate laws as rate factors (@eq-rate-factors).
#   Changing volumes add a dilution term to the concentration equations
#   (@eq-dilution), but not to the amount equations.
# - Dimensional homogeneity turns into linear equations for exponent
#   vectors. They detect missing volumes and wrongly specified rate
#   constants, but not wrong dimensionless factors such as volume
#   ratios. Unit inference solves these equations; underdetermined
#   units mirror non-identifiable parameter products.
# - MxlPy models compartments with ordinary parameters, derived values,
#   initial assignments and derived stoichiometries.
#   `Model.infer_units` propagates units from explicit anchors,
#   `Model.check_units` checks every term of every differential
#   equation, and `qa.report` summarises both.
#
# **In the MxlPy documentation:** *Compartmental models* (amounts,
# concentrations and rate factors for reactions in, at and across
# membranes) and the `units` and `unit_inference` modules of the API
# reference.
