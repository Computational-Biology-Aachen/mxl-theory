# %% [markdown]
# # Augmented systems and the Markov requirement {#sec-augmented}
#
# The universal differential equations of @sec-node-ude learned a missing
# function of the measured variables. That presumes that the measured
# variables are a *state*: that their current values, together with the
# parameters and inputs, fix their future. Often they aren't. An
# intermediate nobody measures, a slow regulatory process, a pool of
# enzyme that was built up before the experiment started: each carries
# information about the past that the measured variables don't, and the
# dynamics of the measured variables then depend on their history. No
# function of the measured variables, mechanistic or learned, can
# reproduce such data, however flexible it is.
#
# This chapter asks when the measured variables are enough. It defines
# the property they need, shows how eliminating a variable creates memory
# and how memory turns back into extra variables, and develops the
# remedy: *augmented* models, which add latent states with learned
# dynamics. It closes with checks that tell from data whether a model
# needs them, and with MxlPy's hidden-state blocks.
#
# ## State sufficiency {#sec-markov}
#
# A set of variables is a *state* of a system if its value at one time
# determines its value at all later times, given the parameters and the
# inputs. For an ODE $\dot x = f(x, p)$ with a Lipschitz right-hand side,
# $x$ is a state: the solution through each point is unique. In
# probability, the same property is the *Markov property*: the future is
# independent of the past given the present. An ODE is the noise-free
# case of a Markov process, which is why the requirement that a model's
# variables form a state is often called the Markov requirement. A neural
# ODE (@eq-node) or a UDE (@eq-ude) on the measured variables assumes it.
#
# Split the state into measured and unmeasured variables,
# $x = (x_\mathrm{m}, x_\mathrm{u})$ with $n_\mathrm{m}$ and
# $n_\mathrm{u}$ entries, and the right-hand side accordingly:
#
# $$
# \dot x_\mathrm{m} = f_\mathrm{m}(x_\mathrm{m}, x_\mathrm{u}, p), \qquad
# \dot x_\mathrm{u} = f_\mathrm{u}(x_\mathrm{m}, x_\mathrm{u}, p).
# $$ {#eq-partition}
#
# The measured variables are a state on their own, the dynamics are
# *closed* in them, if $f_\mathrm{m}$ depends on $x_\mathrm{u}$ only
# through $x_\mathrm{m}$ along every trajectory of interest. Then
# $\dot x_\mathrm{m}$ is a function of $x_\mathrm{m}$ and $p$ alone, and a
# UDE can learn it. Otherwise no such function exists, and the symptom is easy
# to state: two experiments that pass through the same measured state
# leave it with different derivatives, so their trajectories in the space
# of measured variables cross or split. A vector field can't do that.
#
# Hidden variables don't always break closure. Two cases are harmless,
# and both appeared in earlier chapters.
#
# - **Conservation laws.** If $\ell x = T$ (@sec-conservation) involves a
#   single unmeasured variable, that variable is $x_\mathrm{u} = (T -
#   \ell_\mathrm{m} x_\mathrm{m}) / \ell_\mathrm{u}$, a function of the
#   measured ones. The caveat is $T$: if it differs between experiments
#   and isn't known, it is a hidden constant, one unknown per experiment.
# - **Fast variables.** A hidden variable that relaxes much faster than
#   the measured ones sits on the slow manifold, $x_\mathrm{u} \approx
#   h(x_\mathrm{m})$, up to an error of order $\varepsilon$
#   (@sec-singular-perturbation). This is why the Michaelis–Menten rate
#   law works without measuring the complex (@sec-mm-qssa).
#
# What breaks closure is an unmeasured variable that is *slow* compared
# with the sampling, or whose initial value varies between experiments
# without being known. Both are common: unmeasured intermediates of a
# pathway, gene expression behind a measured protein, a pre-culture that
# leaves cells in different states.
#
# ## A hidden intermediate {#sec-hidden-example}
#
# The running example is the chain $\mathrm{S} \to \mathrm{X} \to
# \mathrm{P} \to \varnothing$ with mass-action rates,
#
# $$
# \dot x_1 = -k_1 x_1, \qquad
# \dot x_2 = k_1 x_1 - k_2 x_2, \qquad
# \dot x_3 = k_2 x_2 - k_3 x_3,
# $$ {#eq-hidden-truth}
#
# where $x_1$, $x_2$, $x_3$ are the concentrations of S, X and P, and
# $k_1 = 1$, $k_2 = 0.7$, $k_3 = 0.2$. Only S and P are measured,
# $x_\mathrm{m} = (x_1, x_3)$ and $x_\mathrm{u} = x_2$, ten times between
# $t = 1$ and $10$ with noise of standard deviation $\sigma = 0.02$, in
# three experiments: A starts from $x_1(0) = 1$, B from the same $x_1(0)
# = 1$ but with cells preloaded with $x_2(0) = 0.6$ of the intermediate,
# and C from $x_1(0) = 2$; $x_3(0) = 0$ in all three. The modeller
# doesn't know about X and writes $\mathrm{S} \to \mathrm{P} \to
# \varnothing$, $\dot x_3 = k_1 x_1 - k_3 x_3$.
#
# Experiments A and B start from the same measured state, $(x_1, x_3) =
# (1, 0)$. Any model whose state is $(x_1, x_3)$, mechanistic or learned,
# predicts the same trajectory for both.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

K1, K2, K3, SIGMA = 1.0, 0.7, 0.2, 0.02
T = np.linspace(1, 10, 10)
EXPERIMENTS = {"A": (1.0, 0.0), "B": (1.0, 0.6), "C": (2.0, 0.0)}  # S0, X0


def truth_rhs(t: float, z: np.ndarray) -> list[float]:
    s, x, p = z
    return [-K1 * s, K1 * s - K2 * x, K2 * x - K3 * p]


def truth(s0: float, x0: float, t_eval: np.ndarray = T) -> np.ndarray:
    """Noise-free S, X, P of the chain."""
    sol = solve_ivp(
        truth_rhs, (0, t_eval[-1]), [s0, x0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-12
    )
    return sol.y.T


rng = np.random.default_rng(1)
data = {
    name: pd.DataFrame(
        truth(*e)[:, [0, 2]] + SIGMA * rng.standard_normal((T.size, 2)),
        index=T,
        columns=["S", "P"],
    )
    for name, e in EXPERIMENTS.items()
}

# %%
# | label: fig-markov-split
# | fig-cap: "The chain with an unmeasured intermediate. Left: data (dots) and noise-free truth (lines) of S (dashed) and P (solid) in the three experiments; S is the same in A and B. Right: the same trajectories in the plane of the measured variables. A and B start from the same point and leave it in different directions (arrows: the true $(\\dot x_1, \\dot x_3)$ at $t = 0$), which no vector field on $(x_1, x_3)$ can do."
t_fine = np.linspace(0, 10, 201)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for i, (name, e) in enumerate(EXPERIMENTS.items()):
    ref = truth(*e, t_eval=t_fine)
    ax1.plot(t_fine, ref[:, 0], color=f"C{i}", ls="--", lw=1)
    ax1.plot(t_fine, ref[:, 2], color=f"C{i}", label=name)
    ax1.plot(T, data[name]["P"], "o", color=f"C{i}", ms=4)
    ax1.plot(T, data[name]["S"], "s", color=f"C{i}", ms=3, mfc="none")
    ax2.plot(ref[:, 0], ref[:, 2], color=f"C{i}", label=name)
    ds, _, dp = truth_rhs(0, [e[0], e[1], 0.0])
    ax2.annotate(
        "",
        xy=(e[0] + 0.3 * ds, 0.3 * dp),
        xytext=(e[0], 0),
        arrowprops={"arrowstyle": "->", "color": f"C{i}"},
    )
ax1.set(xlabel="time $t$", ylabel="concentration (S dashed, P solid)")
ax1.legend()
ax2.set(xlabel="$x_1$ (S)", ylabel="$x_3$ (P)")
plt.show()

# %% [markdown]
# @fig-markov-split shows the split. In the $(x_1, x_3)$ plane, A and B
# begin at the same point, B with P rising at once from the preloaded X,
# A only after X has filled up. Because a Markov model predicts one
# trajectory for both, the best it can do on these two experiments is to
# pass halfway between them, and the misfit that remains bounds every
# Markov model on $(x_1, x_3)$ from below, however flexible it is. The
# bound needs no fit. At each time $t_i$, the residuals of P in A and B
# are, up to the noise, at least $\pm \bigl(x_3^\mathrm{A}(t_i) -
# x_3^\mathrm{B}(t_i)\bigr) / 2$, so $\chi^2 \ge \sum_i \bigl(x_3^\mathrm{A}(t_i)
# - x_3^\mathrm{B}(t_i)\bigr)^2 / (2 \sigma^2)$, with the superscript
# naming the experiment. We compare the bound with the mechanistic model
# fitted to all three experiments.

# %%
d = truth(*EXPERIMENTS["A"])[:, 2] - truth(*EXPERIMENTS["B"])[:, 2]
n_ab = 2 * 2 * T.size  # data points of A and B
print(
    f"any Markov model, A and B: chi2/n_y >= {np.sum(d**2) / (2 * SIGMA**2) / n_ab:.1f}"
)


def simulate_all(rhs, args, z0s: dict[str, list[float]]) -> dict[str, np.ndarray]:
    return {
        name: solve_ivp(
            rhs, (0, T[-1]), z0, t_eval=T, args=tuple(args), rtol=1e-8, atol=1e-10
        ).y.T[:, :2]
        for name, z0 in z0s.items()
    }


def chi(pred: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [((pred[n] - data[n].to_numpy()) / SIGMA).ravel() for n in EXPERIMENTS]
    )


def mech_rhs(t: float, z: np.ndarray, k1: float, k3: float) -> list[float]:
    s, p = z
    return [-k1 * s, k1 * s - k3 * p]


z0_mech = {name: [e[0], 0.0] for name, e in EXPERIMENTS.items()}
mech = least_squares(
    lambda u: chi(simulate_all(mech_rhs, u, z0_mech)), [1.0, 0.2], bounds=(1e-6, 100)
)
n_y = sum(df.size for df in data.values())
print(f"mechanistic S -> P: chi2/n_y = {np.sum(mech.fun**2) / n_y:.1f}")

# %% [markdown]
# Already the two experiments A and B force every Markov model about
# twenty times above the noise level, and the mechanistic model, which
# also gets the shape of a single time course wrong, is worse still. The
# bound is a useful diagnostic in its own right: if replicate
# experiments can be arranged to start from the same measured state, a
# difference in their futures proves that something unmeasured
# differs. It also shows what kind of data reveal missing states. A
# single time course rarely crosses itself, and a flexible enough
# function can follow it; the contradiction shows only across
# experiments.
#
# ## Memory {#sec-memory}
#
# What do the measured variables need instead of the missing state? The
# equation of X in @eq-hidden-truth is linear and can be solved for a
# given history of $x_1$:
#
# $$
# x_2(t) = x_2(0) e^{-k_2 t} + \int_0^t k_1 e^{-k_2 \tau} x_1(t - \tau) \,
# \mathrm{d}\tau .
# $$
#
# Inserted into the equation of $x_3$, this eliminates X:
#
# $$
# \dot x_3(t) = -k_3 x_3(t) + \int_0^t \mathcal{K}(\tau) \, x_1(t - \tau) \,
# \mathrm{d}\tau + k_2 x_2(0) e^{-k_2 t},
# \qquad \mathcal{K}(\tau) = k_1 k_2 e^{-k_2 \tau}.
# $$ {#eq-memory}
#
# The equation for the measured variables is exact, and it has three
# parts. The first is *Markovian*: it depends on the current measured
# state. The second is a *memory* term, a convolution of the past of the
# measured $x_1$ with the *memory kernel* $\mathcal{K}$; the time lag $\tau$
# runs over the history. The third depends on the unmeasured initial
# value $x_2(0)$ and decays as the system forgets it. The same decomposition
# holds for any partition of any ODE, linear or not: this is the
# Mori–Zwanzig formalism of statistical physics [@zwanzig1961; @mori1965],
# in which the third term is called the noise term because, over many
# unknown initial values, it acts like one. For nonlinear systems the
# memory term is no longer a simple convolution, but the structure, and
# the lesson, stay [@chorin2002]. Eliminating variables trades dimension
# for memory.
#
# @eq-memory explains both failures of the last section. The
# mechanistic model $\dot x_3 = k_1 x_1 - k_3 x_3$ replaces the kernel by
# an instantaneous conversion, a kernel concentrated at $\tau = 0$, and
# gets the delay of every time course wrong. A Markov model on $(x_1,
# x_3)$ could learn the memory term along a single trajectory, where
# $x_1$ decreases monotonically and so encodes the time, but it has no
# access to $x_2(0)$, which is what separates A and B.
#
# The reverse direction is what makes augmented models work: memory can
# be turned back into states. An exponential kernel, as here, is the
# output of one linear state. A kernel that is a sum of exponentials needs
# one state per term. A gamma-shaped (Erlang) kernel with mean delay
# $t_\mathrm{d}$,
#
# $$
# \mathcal{K}_{n_\mathrm{a}}(\tau) = \Bigl(\frac{n_\mathrm{a}}{t_\mathrm{d}}\Bigr)^{n_\mathrm{a}}
# \frac{\tau^{n_\mathrm{a} - 1}}{(n_\mathrm{a} - 1)!} \,
# e^{-n_\mathrm{a} \tau / t_\mathrm{d}},
# $$ {#eq-erlang}
#
# is the output of a chain of $n_\mathrm{a}$ linear compartments, each
# emptied at the rate $n_\mathrm{a} / t_\mathrm{d}$: the *linear chain
# trick* [@macdonald1978; @smith2011]. As $n_\mathrm{a}$ grows, the
# kernel narrows around $t_\mathrm{d}$ and the chain approaches a fixed
# delay, $\dot x(t) = f(x(t), x(t - t_\mathrm{d}))$. A delay differential
# equation has an infinite-dimensional state, the whole history on
# $[t - t_\mathrm{d}, t]$, and finitely many ODE states only approximate
# it. @fig-memory-kernels shows the kernels and the delayed responses of
# chains of increasing length.

# %%
# | label: fig-memory-kernels
# | fig-cap: "The linear chain trick, for a mean delay $t_\\mathrm{d} = 2$. Left: Erlang kernels of @eq-erlang for chains of $n_\\mathrm{a}$ compartments. Right: the output of each chain when its input is the decaying $x_1(t) = e^{-t}$, against a fixed delay of $t_\\mathrm{d}$ (black, dashed). One compartment smears the delay out; twenty approach the fixed delay."
from scipy.special import gammaln

T_D = 2.0
tau = np.linspace(0, 6, 301)


def erlang(tau: np.ndarray, n_a: int) -> np.ndarray:
    rate = n_a / T_D
    return np.exp(
        n_a * np.log(rate)
        + (n_a - 1) * np.log(tau + 1e-300)
        - gammaln(n_a)
        - rate * tau
    )


def chain_output(n_a: int, t_eval: np.ndarray) -> np.ndarray:
    """Outflow of a chain of n_a compartments fed by S(t) = exp(-t)."""
    rate = n_a / T_D

    def rhs(t: float, c: np.ndarray) -> np.ndarray:
        inflow = np.concatenate([[np.exp(-t)], rate * c[:-1]])
        return inflow - rate * c

    sol = solve_ivp(rhs, (0, t_eval[-1]), np.zeros(n_a), t_eval=t_eval, rtol=1e-8)
    return rate * sol.y[-1]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for i, n_a in enumerate([1, 2, 5, 20]):
    ax1.plot(tau, erlang(tau, n_a), color=f"C{i}", label=f"$n_a = {n_a}$")
    ax2.plot(tau, chain_output(n_a, tau), color=f"C{i}")
ax2.plot(
    tau, np.where(tau >= T_D, np.exp(-(tau - T_D)), 0.0), "k--", label="fixed delay"
)
ax1.set(xlabel=r"time lag $\tau$", ylabel=r"kernel $\mathcal{K}(\tau)$")
ax2.set(xlabel="time $t$", ylabel="output of the chain")
ax1.legend()
ax2.legend()
plt.show()

# %% [markdown]
# Smooth memory with a short horizon needs few extra states; sharp delays
# need many. This is the practical content of the Markov requirement: a
# model of the measured variables needs as many additional states as the
# memory of the hidden part has independent "channels", and the shape of
# the memory decides how many that is.
#
# ## Augmented models {#sec-augmented-models}
#
# An *augmented* model adds $n_\mathrm{a}$ latent states
# $x_\mathrm{a}$ with learned dynamics to the measured ones. For a neural
# ODE this is the augmented neural ODE [@dupont2019]: the network acts on
# $(x_\mathrm{m}, x_\mathrm{a})$, and only $x_\mathrm{m}$ is compared
# with data. In the UDE setting of @sec-ude, the mechanism stays and the
# latent states enter through a correction:
#
# $$
# \dot x_\mathrm{m} = f_\mathrm{mech}(x_\mathrm{m}, p) \oplus \Gamma x_\mathrm{a},
# \qquad
# \dot x_\mathrm{a} = \mathrm{NN}_\Theta(x_\mathrm{m}, x_\mathrm{a}),
# $$ {#eq-augmented-ode}
#
# with a readout matrix $\Gamma \in \mathbb{R}^{n_\mathrm{m} \times
# n_\mathrm{a}}$. The latent states are the memory of @eq-memory in
# differential form: $\mathrm{NN}_\Theta$ learns how they integrate the
# history of $x_\mathrm{m}$, and $\Gamma x_\mathrm{a}$ how that history
# acts back. With $n_\mathrm{a} = 0$, @eq-augmented-ode is a UDE, and the
# extension costs nothing in the formalism: the result is an ODE model
# with more states, which every method of the earlier chapters handles.
#
# Three issues are new.
#
# **Initial latent states.** The third term of @eq-memory is the effect of
# the unmeasured initial state, and an augmented model has to represent
# it through $x_\mathrm{a}(0)$. If all experiments start from the same
# condition, for example a steady state, one shared value (or the steady
# state of the latent dynamics) suffices. If they don't, $x_\mathrm{a}(0)$
# is a nuisance parameter per experiment, as the local parameters of
# @sec-fit-conditions are. Latent ODEs instead *encode* $x_\mathrm{a}(0)$
# from the first measurements with a second network [@rubanova2019],
# which spares the per-experiment parameters but needs many training
# experiments. Without a per-experiment latent initial state, A and B of
# our example remain indistinguishable, however many latent states the
# model has.
#
# **Identifiability.** Latent states have no units and no meaning of their
# own. For any invertible matrix $\Xi$, the latent states $\Xi
# x_\mathrm{a}$ with readout $\Gamma \Xi^{-1}$ and the correspondingly transformed network
# produce exactly the same measured trajectories, so the latent
# coordinates are structurally non-identifiable (@sec-structural-ident),
# and with them $\Gamma$ and the network's weights. What the data
# determine is the correction $\Gamma x_\mathrm{a}(t)$ along the
# trajectories. Interpretation starts there, and naming a latent state
# "the intermediate" is a new mechanistic hypothesis to be tested, not a
# result. For the same reason, weight decay and the correction penalty of
# @sec-ude-regularisation matter more than before: they pick one
# representative from the equivalent ones.
#
# **How many latent states.** Delay-embedding theorems give an upper
# bound: generically, $2 n + 1$ time-delayed copies of one observable
# suffice to reconstruct the state of a system with $n$ species
# [@takens1981; @sauer1991]. Delays and latent states are both ways of storing the past,
# and the bound says that the missing dimension, not the complexity of
# the system, sets the number. In practice the dimension is unknown, and
# $n_\mathrm{a}$ is chosen like any other model size: increase it from
# zero and compare on held-out experiments (@sec-cross-validation).
#
# The simplest augmented model of our example has one latent state with
# linear dynamics, $\dot x_\mathrm{a} = k_\mathrm{in} x_1 - k_\mathrm{out}
# x_\mathrm{a}$, and adds it to the equation of $x_3$ with $\Gamma = 1$,
# which removes the scaling symmetry. It has the mechanistic $k_1$ and
# $k_3$, the latent rate constants $k_\mathrm{in}$ and $k_\mathrm{out}$,
# and one $x_\mathrm{a}(0)$ per experiment, seven parameters in all.


# %%
def aug_rhs(t: float, z: np.ndarray, k1: float, k3: float, k_in: float, k_out: float):
    s, p, xa = z
    return [-k1 * s, xa - k3 * p, k_in * s - k_out * xa]


def aug_chi(u: np.ndarray) -> np.ndarray:
    *rates, xa0_a, xa0_b, xa0_c = u
    z0s = {
        name: [e[0], 0.0, v]
        for (name, e), v in zip(EXPERIMENTS.items(), [xa0_a, xa0_b, xa0_c], strict=True)
    }
    return chi(simulate_all(aug_rhs, rates, z0s))


aug = least_squares(
    aug_chi,
    [1.0, 0.2, 0.5, 0.5, 0.0, 0.0, 0.0],
    bounds=([1e-6] * 4 + [-10] * 3, [100] * 4 + [10] * 3),
)
names = ["k1", "k3", "k_in", "k_out", "xa0_A", "xa0_B", "xa0_C"]
pd.DataFrame(
    {
        "mechanistic": {"chi2/n_y": np.sum(mech.fun**2) / n_y}
        | dict(zip(names[:2], mech.x, strict=True)),
        "one latent state": {"chi2/n_y": np.sum(aug.fun**2) / n_y}
        | dict(zip(names, aug.x, strict=True)),
    }
).T.round(3)

# %% [markdown]
# One latent state brings the fit to the noise level and recovers $k_1$
# and $k_3$. Its estimates are those of $x_\mathrm{a} = k_2 x_2$:
# $k_\mathrm{in} \approx k_1 k_2 = 0.7$, $k_\mathrm{out} \approx k_2 =
# 0.7$, and the latent initial
# values are about zero for A and C and $k_2 x_2(0) = 0.42$ for B. Here the
# latent state *is* the missing intermediate, up to the factor $k_2$
# that fixing $\Gamma = 1$ absorbed, and the fit suggests the mechanistic
# hypothesis $\mathrm{S} \to \mathrm{X} \to \mathrm{P}$ directly. A
# network in place of the linear latent dynamics gives the same
# correction with less prior knowledge and less readable parameters, as
# in @sec-augmented-mxlpy.
#
# ## Is the model adequate? {#sec-adequacy}
#
# A misfit says that a model is wrong, not how. Faced with structured
# residuals, there are three hypotheses, which call for different
# repairs: a wrong rate law, which a UDE term on the measured variables
# can find (@sec-node-ude); missing memory, which needs latent states; or
# a wrong noise model (@sec-likelihoods). An *adequacy check* tests them
# against each other on the data at hand.
#
# **Residuals.** The tests of @sec-residuals, $\chi^2$, runs and
# Ljung–Box, detect that a fit misses systematically. They don't say
# whether the missing part is Markovian; both a wrong rate law and a
# missing state produce autocorrelated residuals.
#
# **Corrections of increasing memory.** The constructive test fits a
# library of corrections to the base model: additive terms on single
# variables and relative terms on single reactions, both without memory,
# and blocks with $n_\mathrm{a} = 1, 2, \dots$ latent states. Each is a
# model in the sense of @sec-model-selection, and the question is which,
# if any, improves the *prediction* of new data. If a memoryless
# correction suffices, the measured variables are a state and the
# mechanism misses a function; if only a latent state helps, they aren't.
# In our example, a Markov correction can't beat the bound of
# @sec-hidden-example, whatever its form.
#
# **Held-out experiments.** Flexible corrections fit better by
# construction, so the comparison has to be on data they weren't fitted
# to. Leaving out whole experiments (@sec-cross-validation) is the right
# unit: memory shows as a disagreement between experiments, and a time
# point left out of one experiment is predicted well from its neighbours
# by almost any smooth correction. A held-out experiment raises the
# question of its latent initial state, which wasn't fitted; using the
# shared default, or fitting it on the first few points of the held-out
# experiment, are the two consistent choices.
#
# **Likelihood ratio by bootstrap.** The base model is nested in every
# correction, at zero readout, $\Gamma = 0$. A likelihood-ratio test
# (@sec-lrt) is the natural test of the base model, but Wilks'
# asymptotics don't apply. With $\Gamma = 0$ the network's weights have
# no effect at all, so they are not identified under the null hypothesis
# [@davies1987], and the penalties shrink the fit towards the null, so
# that no number of degrees of freedom describes the statistic. A *parametric bootstrap* [@efron1993] replaces the
# asymptotic distribution: simulate replicate data sets from the fitted
# base model, fit base model and correction to each, and compare the
# observed $D_\mathrm{LR}$ with the replicates'. The bootstrap is
# expensive, one pair of fits per replicate, but it is the reliable way
# to calibrate a test of a network term.
#
# **Effective degrees of freedom.** For corrections with weight decay
# and a correction penalty, counting weights overstates their
# flexibility: the penalty keeps most combinations of weights near zero.
# The *effective* number of parameters is the trace of the hat matrix of
# the penalised Gauss–Newton fit,
#
# $$
# \operatorname{tr}\Bigl(S_\chi \bigl(S_\chi^\top S_\chi + \nabla^2
# \mathcal{L}_\mathrm{pen}\bigr)^{-1} S_\chi^\top\Bigr),
# $$
#
# with $\mathcal{L}_\mathrm{pen}$ the penalty [@hastie2009]. Without a
# penalty, it is the number of fitted values; with one, it is smaller,
# often much smaller. Among corrections that predict equally well, the one with
# fewer effective parameters is preferred.
#
# None of these checks can find a missing state that the experiments
# don't excite. If every experiment starts from the same state and
# receives the same input, a time-dependent correction on the measured
# variables can absorb any memory, and the data can't tell the two apart.
# Revealing a hidden state takes experiments that differ in what the
# measured variables don't show: different pre-treatments, pulses, or
# changes in the input during the time course.
#
# ## Augmented models in MxlPy {#sec-augmented-mxlpy}
#
# MxlPy's hidden-state blocks (@sec-ude-mxlpy) are augmented models in the
# form of @eq-augmented-ode. `add_hidden_states` with `n_hidden` latent
# states adds the states, a small network for their dynamics, reading the
# variables named in `inputs` and the latent states, and a readout
# matrix (the $\Gamma$ of @eq-augmented-ode) that corrects each target with the
# block's `mechanism`. Everything is lowered to symbolic equations, so
# integrators, sensitivities and fits treat the block like any other part
# of the model. `fit.augmented_time_course` trains it, as in
# @sec-ude-mxlpy; with several data sets and `fit_h0=True`, it fits the
# latent initial state per data set (named like `aug_h0_0_A`), which is
# what experiments A and B need. Initial values of latent states can
# be negative, so we widen their bounds.
#
# We compare two blocks on the mechanistic model $\mathrm{S} \to
# \mathrm{P} \to \varnothing$, both correcting $\dot x_3$ additively: a
# memoryless block, `n_hidden=0`, that sees S and P, the Markov
# correction of @sec-adequacy; and a block with one latent state whose
# network sees S and the latent state. Both are trained on the three
# experiments. They start from the true $k_1$ and $k_3$; the usual start,
# the mechanistic fit, is biased here, because its $k_1$ absorbs part of
# the delay.

# %%
import contextlib
import io

from mxlpy import Model, fit, fns


def mechanistic() -> Model:
    return (
        Model()
        .add_parameters({"k1": 1.0, "k3": 0.2})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k1"], stoichiometry={"S": -1, "P": 1}
        )
        .add_reaction(
            "v3", fns.mass_action_1s, args=["P", "k3"], stoichiometry={"P": -1}
        )
    )


conditions = {
    name: fit.Condition(data[name], y0={"S": e[0]}) for name, e in EXPERIMENTS.items()
}
blocks = {
    "memoryless": {"n_hidden": 0, "inputs": ["S", "P"]},
    "one latent state": {"n_hidden": 1, "inputs": ["S"]},
}
fits = {}
for label, kwargs in blocks.items():
    model = mechanistic().add_hidden_states(
        "aug", targets=["P"], mechanism="additive", layers=(4,), **kwargs
    )
    with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bars
        fits[label] = fit.augmented_time_course(
            model,
            data=conditions,
            p0={"k1": 1.0, "k3": 0.2},
            noise=SIGMA,
            fit_h0=kwargs["n_hidden"] > 0,
            bounds={f"aug_h0_0_{name}": (-10, 10) for name in EXPERIMENTS},
        ).unwrap_or_err()

pd.DataFrame(
    {
        label: {
            "weights": len(r.model.get_weight_names()),
            "chi2/n_y": sum(
                float(((res / SIGMA) ** 2).sum().sum()) for res in r.residuals.values()
            )
            / n_y,
            "chi2/n_y (A, B)": sum(
                float(((r.residuals[name] / SIGMA) ** 2).sum().sum()) for name in "AB"
            )
            / n_ab,
            "k1": r.best_pars["k1"],
            "k3": r.best_pars["k3"],
        }
        for label, r in fits.items()
    }
).T.round(3)

# %% [markdown]
# On A and B, the memoryless block stays above the bound of
# @sec-hidden-example, as it must, and to get there it distorts the
# mechanism: $k_3$ ends far from its true value, traded off against the
# network. One latent state, with about as many weights, fits the data
# near the noise level and keeps $k_1$ and $k_3$ close to the truth. The
# fitted latent initial values differ between A and B, which is how the
# block represents the preloaded intermediate; their values and sign
# depend on the network, as @sec-augmented-models predicts, and only the
# correction they produce is comparable between fits. The fit's
# `correction` holds it per data set and time point, and
# @fig-augmented-correction compares it with the true
# correction, $k_2 x_2 - k_1 x_1$, the difference between @eq-hidden-truth
# and the mechanistic $\dot x_3$.

# %%
# | label: fig-augmented-correction
# | fig-cap: "The correction of $\\dot x_3$ that the block with one latent state learned (dots, at $t = 0$ and the data times), per experiment, and the true correction $k_2 x_2 - k_1 x_1$ (lines). It is negative while the mechanistic model turns S into P faster than the intermediate passes it on, least so in B, where preloaded X delivers P from the start, and positive later, when X still delivers P after S is used up."
correction = fits["one latent state"].correction["aug_P"]
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
for i, (name, e) in enumerate(EXPERIMENTS.items()):
    s, x, _ = truth(*e, t_eval=t_fine).T
    ax.plot(t_fine, K2 * x - K1 * s, color=f"C{i}", label=name)
    learned = correction.loc[name]
    ax.plot(
        learned.index.to_numpy(dtype=float),
        learned.to_numpy(),
        "o",
        color=f"C{i}",
        ms=4,
    )
ax.axhline(0, color="0.5", ls=":")
ax.set(xlabel="time $t$", ylabel=r"correction of $\dot x_3$")
ax.legend()
plt.show()

# %% [markdown]
# `model.remove_hidden_states("aug")` restores the mechanistic model, and
# MxlPy's JAX models offer the same structure for neural ODEs and UDEs:
# `Anode` is an augmented neural ODE, `AugUde` combines a mechanistic
# `Ode` with an `Anode`, and both are trained with `train`
# (@sec-ude-mxlpy).
#
# **Coming in a later release.** The current development version of
# MxlPy automates the adequacy check of @sec-adequacy as
# `select.adequacy`. It takes a fitted model, its data and a
# `CorrectionLibrary` of additive terms on variables, relative terms on
# reactions and blocks with given numbers of hidden states. It fixes the
# noise from the data (never from the residuals, which would make the
# $\chi^2$ test vacuous), reports the residual tests of the base fit,
# trains every correction with `fit.augmented_time_course`, and scores
# each by leave-one-condition-out cross-validation, by its effective
# degrees of freedom, and by a parametric-bootstrap likelihood-ratio test
# against the base model. A correction is selected only if it improves
# the held-out likelihood by more than one standard error and its
# bootstrap test is significant; among those within one standard error of
# the best, the one with the fewest effective degrees of freedom wins. It
# finally re-profiles the mechanistic parameters with the selected
# correction present (@sec-profile-ident), which shows which estimates
# depended on the model being complete.
#
# ## Summary
#
# - A set of variables is a state if its present fixes its future (the
#   Markov property). Neural ODEs and UDEs on the measured variables
#   assume that the measured variables are a state.
# - Unmeasured variables break this unless they are functions of the
#   measured ones: through conservation laws with known totals, or as fast
#   variables on a slow manifold. Slow hidden variables and unknown
#   initial states break it.
# - The symptom is experiments that pass through the same measured state
#   and continue differently. Their difference is a lower bound on the
#   misfit of every Markov model, however flexible.
# - Eliminating variables creates memory (Mori–Zwanzig): a convolution
#   of the past with a memory kernel and a term of the unmeasured initial
#   state. Conversely, memory can be represented by extra states; the
#   linear chain trick turns gamma-distributed delays into chains.
# - Augmented models add latent states with learned dynamics. They need
#   latent initial states per experiment where the experiments differ in
#   what isn't measured, the latent coordinates are non-identifiable, and
#   their number is chosen on held-out experiments.
# - Adequacy checks compare corrections without and with memory on
#   held-out experiments and with bootstrapped likelihood-ratio tests.
#   Only experiments that excite the hidden part can reveal it.
# - In MxlPy, `add_hidden_states` with `n_hidden > 0` and
#   `fit.augmented_time_course` (with `fit_h0=True` for latent initial
#   states per data set) build and train augmented models; `Anode` and
#   `AugUde` are the JAX counterparts. `select.adequacy` follows in a
#   later release.
#
# **In the MxlPy documentation:** *Augmented ODEs* (hidden-state blocks,
# training with `fit.augmented_time_course`, latent initial states per
# data set and scenario chain) and *Universal differential equations*
# (`Anode`, `AugUde`).
