# %% [markdown]
# # Neural ODEs and universal differential equations {#sec-node-ude}
#
# The chapters so far took the equations of a model as known and only its
# parameters as uncertain. @sec-model-selection relaxed that a little: it
# let the data choose between a few candidate mechanisms, all of them
# written down beforehand. Often no candidate list is at hand. We know how
# a metabolite is produced but not how it is removed, or we know the
# reactions of a pathway but not how it is regulated. A wrong guess for
# the missing part biases every parameter that is fitted with it, and the
# residuals only say that something is missing, not what.
#
# This chapter replaces the missing part by a function learned from the
# data. A *neural ODE* learns the whole right-hand side; a *universal
# differential equation* keeps the known mechanism and learns only the
# unknown remainder. Both are ODE models with very many parameters, so
# fitting them is the optimisation of @sec-fitting with the gradients of
# @sec-local-sensitivities, under the overfitting risk of
# @sec-model-selection. The chapter first defines both model types and
# shows on a small example why the mechanistic part matters. It then
# covers training through the solver, regularisation, and how a learned
# term can point to the missing mechanism, and closes with MxlPy's two
# implementations.
#
# ## Neural ODEs {#sec-node}
#
# A *neural ODE* models the right-hand side of @eq-ode entirely by a
# neural network [@chen2018],
#
# $$
# \dot x = \mathrm{NN}_\Theta(x),
# $$ {#eq-node}
#
# where $\Theta$ collects the network's $n_\Theta$ weights and biases. The
# networks used here are *multilayer perceptrons*: alternating affine maps
# and elementwise nonlinear *activation functions*. With one hidden layer
# of width $H$,
#
# $$
# \mathrm{NN}_\Theta(x) = W^{(2)} \tanh\bigl(W^{(1)} x + b^{(1)}\bigr) + b^{(2)},
# $$ {#eq-mlp}
#
# with $W^{(1)} \in \mathbb{R}^{H \times n}$, $b^{(1)} \in \mathbb{R}^H$,
# $W^{(2)} \in \mathbb{R}^{n \times H}$ and $b^{(2)} \in \mathbb{R}^n$, so
# $n_\Theta = 2nH + H + n$. Deeper networks repeat the inner map. A
# network with one hidden layer can approximate any continuous function on
# a bounded set arbitrarily well if $H$ is large enough
# [@hornik1989], which is what makes @eq-node a general model of
# autonomous dynamics. The test model of @sec-cost had exactly this form.
#
# Two limitations follow from the definition. First, the approximation
# guarantee holds on a bounded set, and the data constrain the network
# only near the states they visit. Outside, the network returns whatever
# its weights happen to produce, so a neural ODE extrapolates poorly to
# new initial conditions, new inputs and long times. Second, @eq-node is an
# autonomous ODE on the measured variables: one trajectory passes through
# each state, and trajectories can't cross. If the measured species are
# not all the state there is, for example because an unmeasured
# intermediate or a slow process carries memory, no vector field on the
# measured variables reproduces the data. Adding latent dimensions,
# *augmented* neural ODEs [@dupont2019], lifts this restriction; that is
# the subject of the next chapter.
#
# ## Universal differential equations {#sec-ude}
#
# Usually much of a model is known: the stoichiometry, most reactions,
# perhaps their rate laws. A *universal differential equation* (UDE) keeps
# that part and lets a network fill in the rest [@rackauckas2020]; the idea
# is older and also known as *hybrid* or *grey-box* modelling
# [@psichogios1992]. The general form is
#
# $$
# \dot x = f_\mathrm{mech}(x, p) \oplus \mathrm{NN}_\Theta(x),
# $$ {#eq-ude}
#
# where $f_\mathrm{mech}$ is the known mechanistic part and $\oplus$
# combines the two. Where the network enters is a modelling decision, and
# it matters more than the network's size:
#
# - **Additive on a variable**, $\dot x_i = f_{\mathrm{mech},i} +
#   \mathrm{NN}_{\Theta, i}(x)$: the network adds an unknown production or
#   consumption of $x_i$.
# - **On a reaction rate**, $\dot x = N v$ with one or more entries of $v$
#   learned: the network replaces an unknown rate law, and the
#   stoichiometry stays mechanistic. Every conservation law of $N$
#   (@sec-conservation) holds exactly, whatever the network does, because
#   $\ell N v = 0$ for any $v$. An additive correction on variables
#   preserves conservation laws only by accident.
# - **Multiplicative**, $v_j = v_{\mathrm{mech}, j} \, (1 +
#   \mathrm{NN}_\Theta(x))$: the network modulates a known rate, which
#   suits unknown regulation. The correction vanishes with the rate, so a
#   reaction without substrate stays inactive.
#
# Restricting the network's inputs to the species that can plausibly
# matter, and its output to the right sign (a removal rate passed through
# a softplus can't become a production), shrinks the set of functions it
# can represent to the plausible ones. Every such restriction is prior
# knowledge, and the less the data constrain the network, the more it
# shapes the result.
#
# ## A missing degradation {#sec-ude-example}
#
# The running example is the two-step chain $x \to y \to \varnothing$ of
# earlier chapters, with the conversion $v_1 = k_1 x$ known and the
# removal of $y$ unknown. The data come from a saturable removal,
#
# $$
# \dot x = -k_1 x, \qquad
# \dot y = k_1 x - v_\mathrm{miss}(y), \qquad
# v_\mathrm{miss}(y) = \frac{V_\mathrm{max} \, y}{K_m + y},
# $$ {#eq-ude-truth}
#
# with $k_1 = 0.8$, $V_\mathrm{max} = 0.5$, $K_m = 0.3$, started from
# $x_0 = 2$, $y_0 = 0$. Both species are measured 20 times between $t =
# 0.5$ and $10$ with Gaussian noise of standard deviation $\sigma = 0.02$.
#
# We compare two models. The neural ODE knows nothing; its network has
# two inputs, two hidden layers of width 16 and two outputs, $n_\Theta =
# 338$, and its output is scaled by $0.1$ so that the untrained network
# starts with slow dynamics. The UDE knows the conversion and learns
# $v_\mathrm{miss}$ from $y$ alone, with one hidden layer of width 8
# ($n_\Theta = 25$), and fits $k_1$ jointly with the weights.
#
# The networks are deliberately tiny and the training runs short, so that
# the book builds quickly on a CPU. We write everything in plain JAX: the
# network of @eq-mlp, a classical fourth-order Runge–Kutta method with a
# fixed step of $0.05$ (@sec-one-step) and a loop over its steps, which JAX
# compiles once. JAX differentiates the whole simulation in reverse mode,
# exactly the "discretise, then optimise" gradient of @sec-tape.

# %%
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # no GPU needed, and no warning

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd
from scipy.integrate import solve_ivp

K1, VMAX, KM, SIGMA = 0.8, 0.5, 0.3, 0.02
T = np.linspace(0.5, 10, 20)
Z0 = np.array([2.0, 0.0])
DT, N_SUB = 0.05, 10  # RK4 step and steps between two data points


def truth_rhs(t: float, z: np.ndarray) -> list[float]:
    x, y = z
    return [-K1 * x, K1 * x - VMAX * y / (KM + y)]


def truth(z0: np.ndarray, t_eval: np.ndarray = T) -> np.ndarray:
    sol = solve_ivp(truth_rhs, (0, t_eval[-1]), z0, t_eval=t_eval, rtol=1e-10)
    return sol.y.T


rng = np.random.default_rng(0)
data = truth(Z0) + SIGMA * rng.standard_normal((T.size, 2))


def init_mlp(key: jax.Array, sizes: list[int]) -> list:
    """Weights and biases of an MLP with the given layer sizes."""
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        key, sub = jax.random.split(key)
        w = jax.random.normal(sub, (n_out, n_in)) / jnp.sqrt(n_in)
        layers.append((w, jnp.zeros(n_out)))
    return layers


def mlp(layers: list, u: jax.Array) -> jax.Array:
    for w, b in layers[:-1]:
        u = jnp.tanh(w @ u + b)
    w, b = layers[-1]
    return w @ u + b


def simulate(rhs, theta, z0: jax.Array, n_out: int = T.size) -> jax.Array:
    """RK4 with step DT, state every N_SUB steps (at t = 0.5, 1, ...)."""

    def step(z, _):
        k_1 = rhs(z, theta)
        k_2 = rhs(z + DT / 2 * k_1, theta)
        k_3 = rhs(z + DT / 2 * k_2, theta)
        k_4 = rhs(z + DT * k_3, theta)
        return z + DT / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4), None

    def interval(z, _):
        z, _ = jax.lax.scan(step, z, None, length=N_SUB)
        return z, z

    return jax.lax.scan(interval, z0, None, length=n_out)[1]


def node_rhs(z: jax.Array, theta: list) -> jax.Array:
    return 0.1 * mlp(theta, z)


def ude_rhs(z: jax.Array, theta: dict) -> jax.Array:
    x, y = z
    k1 = jnp.exp(theta["log_k1"])
    v_miss = mlp(theta["nn"], y[None])[0]
    return jnp.stack([-k1 * x, k1 * x - v_miss])


# %% [markdown]
# Both models are trained by minimising $\chi^2 / n_y = 2\mathcal{L} /
# n_y$ (@sec-gaussian-ml), which is about 1 for a fit at the noise level.
# The optimiser is Adam [@kingma2015], a first-order method that scales
# each component of the gradient by a running estimate of its typical
# size, so that weights with small and large gradients move at similar
# rates. It needs no residual Jacobian, which with hundreds of weights
# would be expensive, and it tolerates the noisy, badly scaled gradients
# of network weights; the price is many more iterations than the
# Gauss–Newton methods of @sec-gradient-based. We run 3000 steps with step
# length $s_k = 0.01$.


# %%
def train_jax(rhs, theta, n_steps: int = 3000, lr: float = 1e-2):
    """Adam on chi^2 / n_y; returns the trained parameters and loss history."""
    target = jnp.asarray(data)

    def loss(theta):
        return jnp.mean(((simulate(rhs, theta, jnp.asarray(Z0)) - target) / SIGMA) ** 2)

    optim = optax.adam(lr)

    @jax.jit
    def update(theta, state):
        value, grad = jax.value_and_grad(loss)(theta)
        updates, state = optim.update(grad, state)
        return optax.apply_updates(theta, updates), state, value

    state, history = optim.init(theta), []
    for _ in range(n_steps):
        theta, state, value = update(theta, state)
        history.append(float(value))
    return theta, np.array(history)


key_node, key_ude = jax.random.split(jax.random.PRNGKey(0))
node, node_loss = train_jax(node_rhs, init_mlp(key_node, [2, 16, 16, 2]))
ude, ude_loss = train_jax(
    ude_rhs, {"log_k1": jnp.log(0.5), "nn": init_mlp(key_ude, [1, 8, 1])}
)
print(f"chi2/n_y: neural ODE {node_loss[-1]:.2f}, UDE {ude_loss[-1]:.2f}")
print(f"UDE estimate of k1: {float(jnp.exp(ude['log_k1'])):.3f} (true {K1})")

# %%
# | label: fig-node-ude-fit
# | fig-cap: "Left: data of the chain with a saturable removal of $y$ (dots), and the trajectories of the trained neural ODE (solid) and UDE (dashed). Both fit the data at the noise level. Right: training loss $\\chi^2 / n_y$ over the Adam iterations; the dotted line marks the noise level."
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for i, name in enumerate(["x", "y"]):
    ax1.plot(T, data[:, i], "o", color=f"C{i}", ms=4, label=name)
ax1.plot([], [], "k-", label="neural ODE")
ax1.plot([], [], "k--", label="UDE")
for rhs, theta, ls in [(node_rhs, node, "-"), (ude_rhs, ude, "--")]:
    traj = np.asarray(simulate(rhs, theta, jnp.asarray(Z0)))
    for i in range(2):
        ax1.plot(T, traj[:, i], ls, color=f"C{i}")
ax1.set(xlabel="time $t$", ylabel="concentration")
ax1.legend()
ax2.semilogy(node_loss, label="neural ODE")
ax2.semilogy(ude_loss, label="UDE")
ax2.axhline(1, color="k", ls=":")
ax2.set(xlabel="Adam iteration", ylabel=r"$\chi^2 / n_y$")
ax2.legend()
plt.show()

# %% [markdown]
# On the training data the two models are indistinguishable
# (@fig-node-ude-fit), and the UDE recovers $k_1$. The neural ODE even
# ends below the noise level: with 338 weights for 40 data points, it has
# begun to fit the noise (@sec-overfitting). The spikes in the UDE's loss
# are Adam steps that overshoot, from which it recovers. The difference shows
# when the models are asked about experiments they haven't seen. We start
# both from two new initial states: a smaller dose, $x_0 = 0.5$, whose
# trajectory stays within the range of $y$ of the training data, and a
# larger one, $x_0 = 4$, which drives $y$ above it.

# %%
# | label: fig-node-ude-generalise
# | fig-cap: "Predictions for initial states that were not part of the training data. Solid: truth; dotted: neural ODE; dashed: UDE. For $x_0 = 0.5$ (left), the UDE predicts both species correctly; the neural ODE gets even the decay of $x$ wrong, because it never learned that $\\dot x$ is proportional to $x$. For $x_0 = 4$ (right), $y$ rises above the highest value in the training data (grey band). There, the UDE's learned removal rate is an extrapolation, and both models get $y$ wrong; the UDE still predicts $x$ exactly."
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained", sharey=False)
y_max = data[:, 1].max()
for ax, x0 in zip(axs, [0.5, 4.0], strict=True):
    z0 = np.array([x0, 0.0])
    ref = truth(z0)
    for i, name in enumerate(["x", "y"]):
        ax.plot(T, ref[:, i], "-", color=f"C{i}", label=name)
        ax.plot(T, simulate(node_rhs, node, jnp.asarray(z0))[:, i], ":", color=f"C{i}")
        ax.plot(T, simulate(ude_rhs, ude, jnp.asarray(z0))[:, i], "--", color=f"C{i}")
    if ref[:, 1].max() > y_max:
        ax.axhspan(y_max, ref[:, 1].max() + 0.05, color="0.9", zorder=0)
    ax.set(xlabel="time $t$", ylabel="concentration", title=f"$x_0 = {x0}$")
axs[0].legend()
plt.show()

errors = pd.DataFrame(
    {
        f"x0 = {x0}": {
            name: np.abs(
                np.asarray(simulate(rhs, theta, jnp.array([x0, 0.0])))
                - truth(np.array([x0, 0.0]))
            ).max()
            for name, rhs, theta in [
                ("neural ODE", node_rhs, node),
                ("UDE", ude_rhs, ude),
            ]
        }
        for x0 in [0.5, 2.0, 4.0]
    }
)
errors.round(3)

# %% [markdown]
# The table gives the largest deviation from the noise-free truth. At the
# training condition, $x_0 = 2$, both models are within about the noise
# level. For the smaller dose, the UDE stays there, while the neural ODE
# is off by an order of magnitude more, although it fitted the training
# data as well as the UDE. The data contain one trajectory, a
# curve in the $(x, y)$ plane, and the network had to learn a vector field
# in the whole plane from it. The UDE only had to learn a function of one
# variable, $v_\mathrm{miss}(y)$, and the data sample that function over
# the whole range of $y$ they visit. The mechanism carries the rest:
# $\dot x = -k_1 x$ holds for any $x_0$. For the larger dose, $y$ leaves
# the range the data covered, and the UDE's learned rate is no longer
# constrained by anything; it fails for $y$, though not for $x$.
#
# This is the main argument for UDEs. The known mechanism is a strong
# prior that removes most of the function space a network would otherwise
# have to search, and the data needed to pin down the remainder are
# correspondingly fewer. It also makes the learned part interpretable, as
# @sec-ude-recovery shows.
#
# ## Training through the solver {#sec-ude-training}
#
# Training a neural ODE or UDE is a fit in the sense of @sec-fitting, with
# three differences in emphasis.
#
# **Gradients.** With hundreds or thousands of weights, forward
# sensitivities and finite differences cost too much, and gradients come
# from reverse mode (@sec-cost). There are the two routes of
# @sec-local-sensitivities: differentiating the solver's own operations
# ("discretise, then optimise", @sec-tape), which gives the exact gradient
# of the computed loss but needs the forward pass in memory, or solving
# the continuous adjoint ODE backwards ("optimise, then discretise",
# @sec-continuous), which needs little memory but gives a gradient that is
# only accurate to the solver tolerance. The original neural-ODE paper
# used the continuous adjoint and even reconstructed the forward state
# backwards in time [@chen2018]; that reconstruction is unstable for
# dissipative dynamics, and current practice prefers discretise-then-
# optimise with checkpointing (@sec-checkpoint) [@kidger2022]. Our example
# differentiates through the fixed-step RK4 loop directly.
#
# **Optimisers.** First-order methods such as Adam dominate because a
# Gauss–Newton approximation needs the residual Jacobian, $n_y \times
# n_\Theta$, and because the loss surfaces of networks are full of
# saddles and flat directions in which second-order methods take
# little advantage of their curvature models. A common pattern is to train
# with Adam and polish the result with L-BFGS-B (@sec-gradient-based) once
# the weights are near a minimum.
#
# **Local minima and failed solves.** The loss of an ODE model has local
# minima (@sec-multistart), and a network adds many. The worst trap is
# early in training: fitted against the whole time series at once, a
# network often settles on a trajectory that averages the data, such as a
# monotone curve through an oscillation. Two remedies are common.
# *Curriculum training* fits a short initial part of the time series first
# and extends it in stages, so that each stage starts from a model that
# already gets the beginning right. *Multiple shooting* cuts the time
# series into segments, each started from a fitted state, and penalises
# the mismatch between the end of one segment and the start of the next;
# the segments are short enough for the loss to be well behaved. A second
# problem is the solver. During training, the network can make the
# dynamics stiff or let them diverge, and an explicit solver then takes
# ever smaller steps (@sec-stiffness) or fails. Training loops have to
# catch such failures, discard the step and continue, and starting from a
# network whose output is scaled down, as we did, keeps the early
# dynamics tame.
#
# **Scaling.** Network weights are trained best when inputs and outputs
# are of order one. States are divided by a typical value before they
# enter the network, and the network's output is multiplied by a typical
# rate. This is the counterpart of fitting $\log p$ for rate constants
# (@sec-fit-transform), and it matters as much.
#
# ## Regularisation {#sec-ude-regularisation}
#
# A network has far more parameters than a mechanistic model, and the
# optimism of the fit (@sec-overfitting) grows with them. Several
# regularisers keep it in check.
#
# - **Small networks and structure.** The most effective regulariser is
#   the one of @sec-ude: give the network as few inputs and outputs as the
#   biology allows, and put it where the uncertainty is. Our UDE learned a
#   function of one variable with 25 weights.
# - **Weight decay.** A penalty $\lambda_\mathrm{wd} \sum \Theta_i^2$
#   added to the loss pulls weights towards zero and smooths the learned
#   function. It is the negative log of a Gaussian prior on the weights
#   (@sec-priors), and the minimiser is the MAP estimate.
# - **Correction penalty.** A penalty $\lambda_\mathrm{c} \sum_i
#   \mathrm{NN}_\Theta(x(t_i))^2$ on the size of the learned term along
#   the trajectory makes the mechanism explain as much as it can, and
#   leaves the network only what the mechanism can't explain. Without it,
#   a network that sees the right inputs can take over a known reaction,
#   and the mechanistic parameters become non-identifiable
#   (@sec-identifiability): in our example, a network for $\dot y$ that
#   also saw $x$ could add any multiple of $x$, and only the data of $x$
#   would keep $k_1$ determined. Had $x$ not been measured, $k_1$ and the
#   network would trade off freely.
# - **Early stopping and validation.** The loss on the training data says
#   little about a model with many parameters (@sec-overfitting). Holding
#   out a condition, a replicate or the end of a time series, and stopping
#   or selecting the network size by the held-out loss, is
#   cross-validation (@sec-cross-validation). Which data are held out
#   decides which kind of prediction the check assesses: a held-out end
#   of the series tests extrapolation in time, a held-out initial
#   condition tests generalisation across experiments, as in
#   @fig-node-ude-generalise.
#
# None of these makes the learned term identifiable where the data don't
# constrain it. Outside the visited states, the network is determined by
# its architecture, its initialisation and the regulariser, not by the
# data, and any prediction that relies on it there needs the caution of
# @sec-prediction-uncertainty.
#
# ## Recovering the missing mechanism {#sec-ude-recovery}
#
# A trained UDE is a model in its own right, but the network inside it is
# also a measurement: an estimate of the missing function, along the
# states the data visited. Plotting it against its inputs often shows its
# shape well enough to guess a mechanism, which can then be written down
# with a few parameters and tested like any other candidate.

# %%
# | label: fig-ude-recovered
# | fig-cap: "The removal rate the UDE learned (black), against $y$, with the true Michaelis–Menten rate law (dashed). Within the range of $y$ in the data (white) the two agree; beyond it (grey), the network extrapolates. Coloured: candidate rate laws fitted to the network's output inside the data range."
from scipy.optimize import curve_fit

LAWS = {
    "linear": (lambda y, k: k * y, [0.5]),
    "Michaelis-Menten": (lambda y, v, km: v * y / (km + y), [0.5, 0.5]),
    "Hill": (lambda y, v, km, h: v * y**h / (km**h + y**h), [0.5, 0.5, 1.0]),
}


def learned_rate(y: np.ndarray) -> np.ndarray:
    return np.asarray(jax.vmap(lambda u: mlp(ude["nn"], u[None])[0])(jnp.asarray(y)))


y_seen = np.linspace(0, y_max, 50)
from_network = {
    name: curve_fit(law, y_seen, learned_rate(y_seen), p0=p0, bounds=(0, 10))[0]
    for name, (law, p0) in LAWS.items()
}

y_plot = np.linspace(0, 2.5, 200)
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.axvspan(y_max, y_plot[-1], color="0.9")
ax.plot(y_plot, learned_rate(y_plot), "k", lw=2, label="network")
ax.plot(y_plot, VMAX * y_plot / (KM + y_plot), "k--", label="truth")
for i, (name, (law, _)) in enumerate(LAWS.items()):
    ax.plot(y_plot, law(y_plot, *from_network[name]), color=f"C{i + 2}", label=name)
ax.set(xlabel="$y$", ylabel=r"$v_\mathrm{miss}(y)$", ylim=(-0.05, 0.8))
ax.legend()
plt.show()

# %% [markdown]
# The learned rate rises steeply and saturates (@fig-ude-recovered), the
# signature of an enzyme-catalysed removal. A linear rate law can't follow
# it, Michaelis–Menten and Hill kinetics can. Beyond the data, the network
# keeps rising instead of saturating, a property of its weights and
# $\tanh$ units, not of the system. It removes $y$ too fast, which is why
# the UDE's prediction of $y$ for $x_0 = 4$ in @fig-node-ude-generalise
# fell too low.
#
# The curve fits to the network's output are only a screen. The network
# is an estimate with an error of its own, and a fit to it ignores how
# well the data determined it. The candidates are therefore refitted to
# the data, as complete mechanistic models with $k_1$, starting from the
# values the screen found, and compared with the criteria of
# @sec-information-criteria.

# %%
from scipy.optimize import least_squares


def candidate_rhs(law):
    def rhs(t, z, k1, *q):
        x, y = z
        return [-k1 * x, k1 * x - law(max(y, 0.0), *q)]  # solver may undershoot 0

    return rhs


rows = {}
for name, (law, _) in LAWS.items():
    rhs = candidate_rhs(law)

    def residuals(u, rhs=rhs):
        sol = solve_ivp(rhs, (0, T[-1]), Z0, t_eval=T, args=tuple(u), rtol=1e-8)
        if not sol.success:
            return np.full(data.size, 1e3)
        return ((sol.y.T - data) / SIGMA).ravel()

    u0 = [float(jnp.exp(ude["log_k1"])), *from_network[name]]
    res = least_squares(residuals, u0, bounds=(1e-6, 100))
    m_a, chi2 = len(u0), float(np.sum(res.fun**2))
    n_y = data.size
    rows[name] = {
        "m": m_a,
        "estimates": np.round(res.x, 3),
        "2L": chi2,
        "AICc": chi2 + 2 * m_a + 2 * m_a * (m_a + 1) / (n_y - m_a - 1),
    }
refits = pd.DataFrame.from_dict(rows, orient="index")
refits["delta AICc"] = refits["AICc"] - refits["AICc"].min()
refits.round(2)

# %% [markdown]
# The linear rate law is rejected by a wide margin. Michaelis–Menten
# kinetics wins, with estimates close to the true $V_\mathrm{max} = 0.5$
# and $K_m = 0.3$. The Hill rate law fits about as well, with an exponent
# below one that trades off against much larger $V_\mathrm{max}$ and
# $K_m$, and pays for its extra parameter. The UDE has turned "something removes $y$" into a
# testable, two-parameter hypothesis.
#
# With several inputs, the shape of the learned function is harder to
# read from plots. *Sparse regression* then does the screening
# systematically: the network's output along the trajectory is regressed
# on a library of candidate terms (monomials, saturating terms,
# inhibition factors), with a penalty that keeps only a few. This is the
# idea of SINDy [@brunton2016], applied to the learned term rather than to
# numerical derivatives of the data, which are noisy; symbolic regression
# searches a space of expressions instead of a fixed library. Either way,
# the result is a set of hypotheses found on the same data that will be
# used to judge them, so their criteria are optimistic, as for the model
# searches of @sec-model-spaces. New experiments that separate the
# candidates settle the question.
#
# ## Neural ODEs and UDEs in MxlPy {#sec-ude-mxlpy}
#
# MxlPy offers two implementations. The `mxlpy.jax` module translates a
# model to JAX and trains neural ODEs and UDEs with Diffrax solvers and
# Optax optimisers, the approach of the sections above. Alternatively,
# a network can be added to an ordinary MxlPy model as a *hidden-state
# block* and trained with the fitting machinery of @sec-fitting-mxlpy.
#
# **JAX models.** `Ode.from_mxlpy` generates a JAX right-hand side from a
# model; `parameters_to_fit` become trainable, all other parameters are
# compiled in as constants. `Node` is a neural ODE, an MLP with softplus
# activations and an output scale of 0.1 by default, and `Ude` combines an
# `Ode` and a `Node` on the same variables. Its `op` is `"+"`, `"*"`,
# `"rel"` (a relative correction, `ode * (1 + nn)`) and a few more, or any
# function of the two right-hand sides. We use a function that adds the
# network's output to $\dot y$ only, so that the known equation for $x$
# stays untouched. MxlPy's networks see all variables, so this network
# also sees $x$; the data of $x$ keep $k_1$ determined
# (@sec-ude-regularisation). `FluxOde`, `FluxNode` and `FluxUde` are the
# counterparts that combine reaction rates before the stoichiometry, which
# preserves conservation laws (@sec-ude).
#
# `train` minimises a normalised mean squared error by an Optax optimiser
# (AdaBelief by default, an Adam variant), with gradients through the
# Diffrax solve in reverse mode with recursive checkpointing. Its
# `training_steps` is the curriculum of @sec-ude-training: a list of
# stages, each a number of steps and the fraction of the time series to
# fit. It clips gradients, skips non-finite updates, and recovers from
# failed solves by perturbing the weights. The initial state of the
# simulation is the first row of the data, so we prepend the known
# initial state at $t = 0$. `freeze` holds parts of the model fixed: an
# `Ode` multiplies its right-hand side by a trainable `out_scale`, which
# would trade off with $k_1$, so we freeze it.

# %%
import contextlib
import io

import diffrax
from mxlpy import Model, Simulator, fit, fns, plot
from mxlpy.jax.models import Node, Ode, Ude
from mxlpy.jax.train import IntegrationSettings, train


def known() -> Model:
    """The known part of the chain: only the conversion x -> y."""
    return (
        Model()
        .add_parameters({"k1": 0.5})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
    )


ode = Ode.from_mxlpy(known(), parameters_to_fit=["k1"])
only_y = jnp.array([0.0, 1.0])
jax_ude, jax_losses, _ = train(
    Ude(
        ode=ode,
        nn=Node(ode.variable_names, width=8, depth=1, key=jax.random.PRNGKey(0)),
        op=lambda mech, nn: mech + only_y * nn,
    ),
    ts=jnp.concatenate([jnp.zeros(1), jnp.asarray(T)]),
    ys=jnp.concatenate([jnp.asarray(Z0)[None], jnp.asarray(data)]),
    training_steps=[(2000, 1.0)],
    optim=optax.adabelief(learning_rate=3e-2),
    integration_settings=IntegrationSettings(method=diffrax.Tsit5),
    freeze=lambda m: m.ode.out_scale,
    target_loss=0.0,
    avg_every=100,
    disable_tqdm=True,
)
print(f"k1 = {float(jax_ude.ode.pars[0]):.3f}")

# %% [markdown]
# The estimate of $k_1$ agrees with the hand-built UDE. The trained model
# is an Equinox module: `jax_ude.integrate` and `simulate_time_course`
# simulate it, and its parts can be evaluated separately, `jax_ude.nn` for
# the learned term, as in @fig-ude-mxlpy below. `Anode` and `AugUde` add
# hidden dimensions, the subject of the next chapter.
#
# **Hidden-state blocks.** `add_hidden_states` adds a small network to a
# regular MxlPy model. With `n_hidden=0` the block has no states of its
# own, and its outputs correct its `targets` directly, which makes it the
# network term of a UDE. The `mechanism` sets how: `"additive"` adds the
# term to a variable's derivative or a reaction's rate, `"relative"`
# multiplies it by one plus the term, and a function `(base, term) ->
# value` does anything else. `inputs` restricts what the network sees, so
# here it can learn a function of $y$ alone, as our hand-built UDE did.
# The network is lowered into named symbolic equations, so every
# integrator, sensitivity method and fitting routine of MxlPy works with
# it, and the weights are addressable by name like parameters.
#
# `fit.augmented_time_course` trains the block in stages: it scales the
# network's inputs and outputs along the mechanistic trajectory (the
# scaling of @sec-ude-training), fits the weights alone with Gaussian
# priors (weight decay) and a correction penalty
# (@sec-ude-regularisation), so that the mechanism keeps explaining what
# it can, and finally refines weights and mechanistic parameters jointly.
# The minimiser is L-BFGS-B, with gradients from the model's
# sensitivities. Fitting from the mechanistic optimum would be the usual
# start; our known model can't fit $y$ without some removal, so we simply
# start from $k_1 = 0.5$.

# %%
blocked = known().add_hidden_states(
    "miss", n_hidden=0, targets=["y"], inputs=["y"], layers=(8,), mechanism="additive"
)
with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bars
    aug = fit.augmented_time_course(
        blocked,
        data=pd.DataFrame(data, index=T, columns=["x", "y"]),
        p0={"k1": 0.5},
        noise=SIGMA,
    ).unwrap_or_err()
print(f"{len(blocked.get_weight_names())} weights, k1 = {aug.best_pars['k1']:.3f}")

# %% [markdown]
# `aug.correction` holds the block's contribution to each target over
# time, and `plot.correction` draws it (@fig-ude-correction). Plotted
# against $y$ (@fig-ude-mxlpy), the corrections of both implementations
# follow the Michaelis–Menten shape of @fig-ude-recovered, with
# deviations that show what each network was free to do. The JAX network
# sees $x$ as well, and during the first half time unit, before the
# first data point, where $x$ is large and $y$ small, nothing constrains
# it; it starts with a removal rate well above zero. The hidden-state
# block is a function of $y$ alone, but an additive correction need not
# vanish at $y = 0$: late in the time course the block keeps removing $y$
# at a small rate and drives it slightly negative. Putting the network on
# a removal reaction with a `"relative"` mechanism, or constraining the
# sign of its output (@sec-ude), would rule out both.

# %%
# | label: fig-ude-correction
# | fig-cap: "The correction of $\\dot y$ learned by the hidden-state block over time, from `plot.correction`: the negative of the missing removal rate, largest when $y$ peaks."
fig, axs = plot.correction(aug, relative=False, n_cols=1)
plt.show()

# %%
# | label: fig-ude-mxlpy
# | fig-cap: "The removal rate learned by the JAX UDE (along its trajectory) and by the hidden-state block (at the data times), against $y$, with the true rate law (dashed)."
t_fine = np.linspace(0, T[-1], 101)
traj = np.asarray(
    jax_ude.integrate(jnp.asarray(t_fine), jnp.asarray(Z0), max_steps=4096)
)
jax_rate = -np.asarray(
    jax.vmap(jax_ude.nn, in_axes=(0, 0, None))(
        jnp.asarray(t_fine), jnp.asarray(traj), jnp.zeros(0)
    )
)[:, 1]
block_rate = -aug.correction["miss_y"].to_numpy()
block_y = (
    Simulator(aug.model)
    .simulate_time_course(aug.correction.index.get_level_values("time").to_numpy())
    .get_result()
    .unwrap_or_err()
    .variables["y"]
    .to_numpy()
)
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.plot(traj[:, 1], jax_rate, "C0", label="JAX UDE")
ax.plot(block_y, block_rate, "C1o", ms=4, label="hidden-state block")
ax.plot(y_seen, VMAX * y_seen / (KM + y_seen), "k--", label="truth")
ax.set(xlabel="$y$", ylabel=r"$v_\mathrm{miss}(y)$")
ax.legend()
plt.show()

# %% [markdown]
# **Coming in a later release.** The current development version of
# MxlPy extends this beyond 0.77, the version this book is built with.
# `select.adequacy` asks whether a fitted model misses structure at all:
# it fits a library of hidden-state corrections and scores each by
# cross-validation and a likelihood-ratio test against the mechanistic
# model. `select.propose_mechanisms` then does the recovery of
# @sec-ude-recovery automatically: a sparse regression of a learned
# correction on a library of rate laws (mass action, Michaelis–Menten,
# Hill, inhibition and activation factors), followed by a refit and a
# ranking of the resulting ordinary MxlPy models with `select.compare`.
#
# ## Summary
#
# - A neural ODE learns the whole right-hand side, a UDE only the part the
#   mechanism doesn't cover. Both are ODE models with many parameters.
# - Where the network enters is the main modelling decision. On reaction
#   rates, it keeps the stoichiometry and the conservation laws;
#   restricted inputs and output signs encode further prior knowledge.
# - A neural ODE fitted to one experiment can match it perfectly and
#   still fail at the next. The mechanism of a UDE carries over to new
#   conditions, and the network only needs data over the range of its own
#   inputs. Outside that range, every network extrapolates by its
#   architecture, not by the data.
# - Training differentiates through the solver in reverse mode, usually
#   discretise-then-optimise with checkpointing, and uses first-order
#   optimisers such as Adam. Curricula or multiple shooting avoid poor
#   early minima; scaled inputs and outputs and small initial outputs
#   keep training stable.
# - Small, well-placed networks, weight decay, a penalty on the size of
#   the correction, and validation on held-out conditions keep the
#   network from overfitting or taking over the mechanism.
# - The learned term is an estimate of the missing function. Fitting
#   candidate rate laws to it, by hand or by sparse regression, and
#   refitting them to the data turns it into testable mechanisms.
# - In MxlPy, `mxlpy.jax` (`Ode.from_mxlpy`, `Node`, `Ude`, `FluxUde`,
#   `train`) trains networks with Diffrax and Optax; hidden-state blocks
#   with `n_hidden=0` and `fit.augmented_time_course` add network terms to
#   ordinary models and train them with the regular fitting machinery.
#
# **In the MxlPy documentation:** *Universal differential equations*
# (`Ude`, `Node`, augmented and flux-based variants, training with
# `train`) and *Augmented ODEs* (terms and hidden-state blocks, trained
# with `fit.augmented_time_course`).
