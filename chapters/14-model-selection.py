# %% [markdown]
# # Model selection and discrimination {#sec-model-selection}
#
# The previous chapters took the model as given and asked what the data
# say about its parameters and predictions. In practice, the model is
# itself uncertain. Is a metabolite degraded, or only converted? Is an
# enzyme saturated, inhibited by its product, regulated by a downstream
# species? Each answer is a different set of equations, and the data have
# to decide between them.
#
# Comparing fits is not enough for that. Adding a reaction or a regulation
# to a model can only improve its best fit, because the smaller model is a
# special case of the larger one, and even models that aren't nested
# usually fit better the more parameters they have. A larger model that
# fits slightly better may describe the mechanism better, or it may only
# describe the noise better. Telling the two apart requires a notion of
# how much improvement an extra parameter has to buy. This chapter
# develops three, which answer slightly different questions: information
# criteria and cross-validation estimate how well a model will predict
# new data, likelihood-ratio tests ask whether a simpler model can be
# rejected, and Bayes factors compare how well each model predicted the
# data before it was fitted. It then turns to searching larger spaces of
# candidate models, to what happens when the data can't decide, and to
# MxlPy's `select` module.
#
# ## Candidate models {#sec-ms-candidates}
#
# A model selection problem consists of a set of candidate models
# $\mathcal{M}_a$, each with its own parameters $p_a$, $m_a$ of which are
# estimated. Fitting each by maximum likelihood (@sec-likelihoods) gives
# the estimates $\hat p_a$ and the minimised negative log-likelihoods
# $\hat{\mathcal{L}}_a = \mathcal{L}_a(\hat p_a)$, all on the same data
# $y$. Two candidates are *nested* if one is a special case of the other,
# for example the larger one with an extra rate constant fixed at zero.
# Then the larger model fits at least as well,
# $\hat{\mathcal{L}}_\mathrm{large} \le \hat{\mathcal{L}}_\mathrm{small}$,
# as long as its optimiser finds the optimum.
#
# The running example is the two-step chain $x \to y \to \varnothing$ of
# earlier chapters, with rate constants $k_1$ and $k_2$, started from
# $x_0 = 1$, $y_0 = 0$. Both species are measured 20 times between $t =
# 0.5$ and $10$ with Gaussian noise of standard deviation $\sigma = 0.02$,
# so $n_y = 40$. We are unsure about three further reactions: a
# degradation of $x$ (rate constant $k_x$), a back reaction $y \to x$
# ($k_r$) and a constant influx into $y$ ($b$). Each can be on or off,
# which gives $2^3 = 8$ candidates with two to five parameters, all
# nested in the largest one. The data come from the chain with a weak
# degradation of $x$, $k_x = 0.1$, and $k_1 = 0.5$, $k_2 = 1$.
#
# The candidates are linear ODEs, $\dot z = A z$ for $z = (x, y, 1)$, with
# the constant third state carrying the influx. On an equidistant time
# grid, the matrix exponential of one step, $e^{A \Delta t}$, advances the
# solution exactly, which makes a simulation cost a few microseconds and
# allows the repeated experiments below. Rate constants are fitted on a
# linear scale with a lower bound of 0, so that switching a reaction off
# is the same as fitting its rate constant to zero.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import expm
from scipy.optimize import least_squares

DT, SIGMA = 0.5, 0.02
T = DT * np.arange(1, 21)
P_TRUE = {"k1": 0.5, "k2": 1.0, "kx": 0.1}
SWITCHES = {"deg_x": "kx", "back": "kr", "influx": "b"}
CANDIDATES = [
    frozenset(on) for r in range(4) for on in itertools.combinations(SWITCHES, r)
]


def chain(p: dict[str, float]) -> np.ndarray:
    """(x, y) at the times T; missing rate constants are zero."""
    k1, k2, kx, kr, b = (p.get(k, 0.0) for k in ("k1", "k2", "kx", "kr", "b"))
    a = np.array([[-(k1 + kx), kr, 0.0], [k1, -(k2 + kr), b], [0.0, 0.0, 0.0]])
    step, z = expm(a * DT), np.array([1.0, 0.0, 1.0])
    out = np.empty((T.size, 2))
    for i in range(T.size):
        z = step @ z
        out[i] = z[:2]
    return out


def free(on: frozenset[str]) -> list[str]:
    return ["k1", "k2", *(SWITCHES[s] for s in SWITCHES if s in on)]


def label(on: frozenset[str]) -> str:
    return "+".join(s for s in SWITCHES if s in on) or "base"


def fit_chain(
    on: frozenset[str], y: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Maximum-likelihood fit of a candidate, to the points in mask only."""
    names, mask = free(on), np.ones(y.shape, bool) if mask is None else mask

    def res(u: np.ndarray) -> np.ndarray:
        return ((chain(dict(zip(names, u, strict=True))) - y) / SIGMA)[mask]

    u0 = [0.6, 0.8] + [0.02] * (len(names) - 2)
    return dict(zip(names, least_squares(res, u0, bounds=(0, 20)).x, strict=True))


def chi2(p: dict[str, float], y: np.ndarray, mask: np.ndarray | None = None) -> float:
    """2 L(p): the weighted sum of squares, without the constant."""
    chi = (chain(p) - y) / SIGMA
    return float(np.sum(chi[mask] ** 2 if mask is not None else chi**2))


rng = np.random.default_rng(1)
truth = chain(P_TRUE)
data = truth + SIGMA * rng.standard_normal(truth.shape)
fits = {label(on): fit_chain(on, data) for on in CANDIDATES}
single = pd.DataFrame(
    {
        "m": [len(p) for p in fits.values()],
        "2L": [chi2(p, data) for p in fits.values()],
    },
    index=pd.Index(fits, name="model"),
)
single.round(2)

# %% [markdown]
# The table shows $2 \hat{\mathcal{L}}_a$, which for Gaussian noise with
# known $\sigma$ is the weighted sum of squares $\chi^2$ of @sec-gaussian-ml
# (we drop the constant, which is the same for all candidates). Every
# reaction that is added lowers it or leaves it unchanged. Adding the
# degradation of $x$ lowers it by about 3.6. The back reaction and the
# influx don't change it at all: their fits end on the bound at zero, so
# those candidates reproduce the fit of a smaller one. Whether 3.6 is a
# lot is the question of this chapter.
#
# ## Overfitting and the optimism of the fit {#sec-overfitting}
#
# What we want from a model is that it describes the process that
# generated the data, so that it also describes *new* data from that
# process. Let $\tilde y$ be an independent replicate of the data, the
# same experiment repeated with new noise. The fitted model's loss on the
# replicate, $\mathcal{L}(\hat p; \tilde y)$, measures how well it
# predicts, and its expectation over both data sets is the quantity a
# selection criterion should estimate. The loss on the data used for
# fitting, $\mathcal{L}(\hat p; y)$, is a biased estimate of it, because
# $\hat p$ was chosen to make exactly that loss small: the fit adapts to
# the noise of $y$, which doesn't recur in $\tilde y$.
#
# For a model that is linear in its parameters, with Gaussian noise of
# known variance, the bias can be computed exactly. The fitted values are
# the orthogonal projection of $y$ onto an $m$-dimensional subspace. If the
# model contains the truth, the residuals are the noise projected onto the
# $n_y - m$ remaining dimensions, and the prediction error is the noise
# projected onto the $m$ fitted ones. In expectation,
#
# $$
# \operatorname{E}\bigl[2 \mathcal{L}(\hat p; y)\bigr] = n_y - m ,
# \qquad
# \operatorname{E}\bigl[2 \mathcal{L}(\hat p; \tilde y)\bigr] = n_y + m ,
# $$ {#eq-optimism}
#
# so the fit is optimistic by $2m$ in units of $2\mathcal{L}$, one unit of
# $\chi^2$ per estimated parameter on each side [@hastie2009]. The first
# expectation is the $\chi^2$ test of @sec-residuals. For nonlinear models
# the same holds asymptotically, when the data determine the parameters
# well enough for the model to be linear over their uncertainty. If the
# model doesn't contain the truth, both losses grow by the same
# systematic misfit.
#
# We check @eq-optimism for the chain by repeating the experiment 200
# times. Each repetition draws a data set and a replicate, fits all eight
# candidates to the data, and evaluates them on both. We also store each
# fit's parameters for later use.

# %%
N_REP = 200
train, test, estimates = [], [], []
for _ in range(N_REP):
    y = truth + SIGMA * rng.standard_normal(truth.shape)
    y_new = truth + SIGMA * rng.standard_normal(truth.shape)
    ps = {label(on): fit_chain(on, y) for on in CANDIDATES}
    train.append({k: chi2(p, y) for k, p in ps.items()})
    test.append({k: chi2(p, y_new) for k, p in ps.items()})
    estimates.append(ps)
train, test = pd.DataFrame(train), pd.DataFrame(test)
optimism = pd.DataFrame(
    {
        "m": single["m"],
        "contains truth": ["deg_x" in k for k in single.index],
        "E[2L], data": train.mean(),
        "E[2L], replicate": test.mean(),
    }
)
optimism.round(1)

# %%
# | label: fig-optimism
# | fig-cap: "Mean of $2\\mathcal{L}$ over 200 repeated experiments, on the data used for fitting (circles) and on an independent replicate (squares), for the eight candidates. Filled markers: candidates that contain the degradation of $x$ and hence the truth. Lines: $n_y \\mp m$ from @eq-optimism. The fit improves with every parameter, the prediction of new data gets worse once the truth is reached."
fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
m_line = np.array([2, 5])
ax.plot(m_line, 40 - m_line, color="C0", lw=0.8)
ax.plot(m_line, 40 + m_line, color="C1", lw=0.8)
for column, marker, color in [
    ("E[2L], data", "o", "C0"),
    ("E[2L], replicate", "s", "C1"),
]:
    for contains, fill in [(True, color), (False, "none")]:
        rows = optimism[optimism["contains truth"] == contains]
        jitter = 0.08 if contains else -0.08
        ax.plot(
            rows["m"] + jitter, rows[column], marker, color=color, mfc=fill, ms=6, ls=""
        )
ax.set(xlabel="estimated parameters $m$", ylabel=r"mean of $2\mathcal{L}$")
ax.set_xticks([2, 3, 4, 5])
plt.show()

# %% [markdown]
# The candidates that contain the degradation of $x$ follow @eq-optimism
# closely: their loss on the data falls by about one per parameter, their
# loss on new data rises by about one. The base model and the other
# models without it fit worse on both, by the systematic misfit of the
# missing reaction. On the replicate, the true model has the lowest loss
# on average. Extra parameters cost the back reaction and the influx a bit
# less than one unit each, not one, because their true value, zero, lies
# on the bound: in about half of the experiments the fit puts them at
# zero, where they cost nothing (@sec-lrt).
#
# This is *overfitting* in its simplest form. Each extra parameter makes
# the fit follow the noise a little more, which shows up as a better fit
# and a worse prediction. With a few parameters and plenty of data, the
# effect is small. With many parameters, such as the neural-network terms
# of later chapters, it dominates, and the loss on the training data
# says almost nothing about the quality of a model.
#
# ## Information criteria {#sec-information-criteria}
#
# @eq-optimism suggests correcting the fit by its expected optimism. The
# *Akaike information criterion* does exactly that [@akaike1974]:
#
# $$
# \mathrm{AIC}_a = 2 \hat{\mathcal{L}}_a + 2 m_a .
# $$ {#eq-aic}
#
# Akaike derived it as an estimate of the expected Kullback–Leibler
# divergence between the true distribution of the data and the fitted
# model, which up to a constant is the expected loss on new data. Its
# derivation assumes that the model is close to the truth and that the
# data are many compared with the parameters; when they aren't, the
# optimism is larger than $2m$. The *corrected* criterion
#
# $$
# \mathrm{AICc}_a = \mathrm{AIC}_a + \frac{2 m_a (m_a + 1)}{n_y - m_a - 1}
# $$ {#eq-aicc}
#
# is exact for linear regression with Gaussian noise of unknown variance
# [@hurvich1989]. For models of the kind in this book it is a heuristic
# small-sample correction, which converges to AIC for large $n_y$ and is
# commonly recommended once $n_y / m$ is below about 40
# [@burnham2002].
#
# The *Bayesian information criterion* has a different origin. It
# approximates the evidence $\operatorname{pr}(y \mid \mathcal{M}_a)$ of
# @eq-bayes, the probability of the data under the model with its
# parameters integrated over the prior. A Laplace approximation of that
# integral, as in @eq-laplace-marginal but over all parameters, gives
#
# $$
# -\log \operatorname{pr}(y \mid \mathcal{M}_a) \approx \hat{\mathcal{L}}_a
# - \log \operatorname{pr}(\hat p_a) - \frac{m_a}{2} \log 2\pi
# + \frac12 \log \det \mathcal{I}_a .
# $$ {#eq-laplace-evidence}
#
# The Fisher information $\mathcal{I}_a$ grows in proportion to the number
# of data points, so $\log \det \mathcal{I}_a = m_a \log n_y + O(1)$.
# Keeping only the terms that grow with $n_y$ gives [@schwarz1978]
#
# $$
# \mathrm{BIC}_a = 2 \hat{\mathcal{L}}_a + m_a \log n_y .
# $$ {#eq-bic}
#
# For all three criteria, lower is better, and only differences
# $\Delta_a = \mathrm{IC}_a - \min_b \mathrm{IC}_b$ to the best candidate
# matter; constants of the likelihood cancel in them, as long as all
# candidates are fitted to the same data with the same noise model. The
# differences convert to *Akaike weights* (or BIC weights),
#
# $$
# W_a = \frac{e^{-\Delta_a / 2}}{\sum_b e^{-\Delta_b / 2}} ,
# $$ {#eq-akaike-weights}
#
# the relative support of each candidate among those compared
# [@burnham2002]. For BIC, $W_a$ approximates the posterior probability of
# the model under equal prior probabilities. A common rule of thumb reads
# $\Delta_a < 2$ as substantial support, $4$ to $7$ as considerably less,
# and $\Delta_a > 10$ as essentially none.
#
# The penalties differ in size: per parameter, AIC charges 2, AICc a bit
# more, and BIC $\log n_y \approx 3.7$ for our 40 data points. The
# difference reflects different goals. AIC aims at the best predictions:
# it is *efficient*, selecting asymptotically the candidate with the
# smallest prediction error, even if none of them is true. BIC aims at the
# true model: it is *consistent*, selecting it with probability
# approaching one as $n_y$ grows, if it is among the candidates. AIC is
# not consistent; it keeps a fixed probability of adding superfluous
# parameters however much data there is. BIC, in turn, chooses models that
# are too small for longer than AIC does when an effect is weak. No
# criterion has both properties [@yang2005]. We compare them on the
# repeated experiments.

# %%
m_of = single["m"]
criteria = {
    "AIC": train + 2 * m_of,
    "AICc": train + 2 * m_of + 2 * m_of * (m_of + 1) / (40 - m_of - 1),
    "BIC": train + m_of * np.log(40),
}
pd.DataFrame(
    {name: ic.idxmin(axis=1).value_counts() / N_REP for name, ic in criteria.items()}
).reindex(single.index, fill_value=0.0).fillna(0.0).round(3)

# %% [markdown]
# AIC and AICc select the true model, `deg_x`, in about 60 % of the
# experiments and the base model in about 30 %. BIC selects the base
# model more often than the true one. The degradation of $x$ is a weak
# effect, which raises $2\hat{\mathcal{L}}$ by only about four on
# average when it is left out (@fig-optimism), not much more than the
# extra penalty of one parameter, so in many experiments the noise hides
# it. With 40 data points, BIC's larger penalty is not yet outweighed by
# its consistency. AIC, in turn, adds a superfluous reaction in about 10 %
# of the experiments, BIC rarely. Neither is wrong for its purpose:
# the base model, missing a weak reaction, predicts new data nearly as
# well as the true model, whose extra parameter has to be estimated from
# the same noisy data.
#
# For our single data set, the criteria and weights are:

# %%
table = single.assign(
    AIC=lambda d: d["2L"] + 2 * d["m"],
    AICc=lambda d: d["AIC"] + 2 * d["m"] * (d["m"] + 1) / (40 - d["m"] - 1),
    BIC=lambda d: d["2L"] + d["m"] * np.log(40),
)
for name in ("AIC", "BIC"):
    delta = table[name] - table[name].min()
    table[f"W ({name})"] = np.exp(-delta / 2) / np.exp(-delta / 2).sum()
table.sort_values("AICc").round(3)

# %% [markdown]
# AIC and AICc put the true model first, by about 1.5 units ahead of the
# base model. BIC puts the two almost level, with the base model
# marginally ahead. The weights spread the support over several
# candidates, and no candidate gets more than about 40 %. Such weights are
# typical, and a reminder that "selected" doesn't mean "established". When
# several candidates share the support and the quantity of interest
# differs between them, *model averaging* weights each candidate's
# prediction by its $W_a$ instead of trusting only the best one
# [@burnham2002].
#
# ## Cross-validation {#sec-cross-validation}
#
# The optimism of @eq-optimism can also be measured instead of corrected
# for. *Cross-validation* splits the data into $n_\mathrm{fold}$ parts,
# fits the model to all but one, evaluates the loss on the part left out,
# and sums over the parts. Every point is predicted by a fit that didn't
# see it, so the sum estimates the loss on new data directly, without the
# assumptions behind the penalties: it works for any loss, for penalised
# fits whose effective number of parameters is unclear, and for models far
# from the truth. Leave-one-out cross-validation is asymptotically
# equivalent to AIC [@stone1977]. The price is $n_\mathrm{fold}$ fits per
# candidate, and a noisy estimate, because one data set is split only one
# way [@arlot2010].
#
# What "new data" means depends on how the data are split. Leaving out
# random points of a time course estimates the error at times that were
# measured, in the same experiment, and assumes independent noise. If the
# model is meant to predict other conditions, initial values or
# perturbations, whole conditions should be left out: the error of a model
# at predicting an experiment it hasn't seen is the relevant one, and it is
# usually larger. For our single time course, we use $n_\mathrm{fold} = 5$
# folds of random points.

# %%
N_FOLD = 5
folds = rng.permutation(np.arange(data.size) % N_FOLD).reshape(data.shape)
cv = {
    label(on): sum(
        chi2(fit_chain(on, data, mask=folds != f), data, mask=folds == f)
        for f in range(N_FOLD)
    )
    for on in CANDIDATES
}
table.assign(CV=pd.Series(cv)).sort_values("AICc")[["m", "2L", "AIC", "CV"]].round(2)

# %% [markdown]
# Cross-validation puts the true model first, too (tied with the
# candidate whose back reaction is fitted to zero), and its scores exceed
# $2\hat{\mathcal{L}}$ by an amount similar to AIC's penalty, plus noise
# from the split. On one data set of 40 points, the ranking of the near-tied
# candidates can change with the folds, which is why cross-validation is
# most useful with many data points or many conditions to leave out.
#
# ## Likelihood-ratio tests {#sec-lrt}
#
# For two nested models, a classical test asks whether the smaller one,
# the *null* model $\mathcal{M}_0$, can be rejected in favour of the
# larger one, $\mathcal{M}_1$. Its statistic is twice the difference of
# the minimised losses,
#
# $$
# D_\mathrm{LR} = 2 \bigl( \hat{\mathcal{L}}_0 - \hat{\mathcal{L}}_1 \bigr)
# \ge 0 ,
# $$ {#eq-lrt}
#
# and if the null model is true, $D_\mathrm{LR}$ is asymptotically
# $\chi^2$-distributed with $m_1 - m_0$ degrees of freedom [@wilks1938].
# The null model is rejected at level $\alpha$ if $D_\mathrm{LR}$ exceeds
# the $1 - \alpha$ quantile, $3.84$ for one extra parameter at 5 %. This
# is the test behind the profile-likelihood intervals of
# @sec-profile-ident: a value $p_j$ lies in the 95 % interval exactly if
# the model with $p_j$ fixed at that value is not rejected against the
# model with $p_j$ free. In the same terms, AIC prefers the larger of two
# nested models if $D_\mathrm{LR} > 2 (m_1 - m_0)$, which for one extra
# parameter is a test at level $\alpha \approx 0.157$; BIC's threshold,
# $\log n_y$ per parameter, corresponds to a level that shrinks as the
# data grow. A test and a criterion differ less in their arithmetic than
# in their logic: the test protects the null model and only gives it up
# when the evidence against it is strong, while the criteria treat all
# candidates alike.
#
# Wilks' theorem has conditions, and one of them is often violated in
# kinetic models. The null value has to lie in the interior of the
# parameter space. A rate constant that is switched off by setting it to
# zero, with the constraint that rate constants are non-negative, sits on
# the boundary. If the noise pushes the unconstrained optimum below zero,
# which happens half the time when the true value is zero, the constrained
# fit stays at zero and $D_\mathrm{LR} = 0$. The statistic then follows a
# 50:50 mixture of a point mass at zero and $\chi^2_1$ [@self1987]. The
# 95 % quantile of that mixture is $2.71$, the 90 % quantile of
# $\chi^2_1$, so the naive test is conservative. The repeated experiments
# show this for the back reaction, which is absent in the truth: we
# compare the true model with and without it.

# %%
d_lr = train["deg_x"] - train["deg_x+back"]
print(f"fraction of D_LR < 1e-6: {np.mean(d_lr < 1e-6):.2f}")
for name, q in [
    ("chi2_1", stats.chi2.ppf(0.95, 1)),
    ("mixture", stats.chi2.ppf(0.9, 1)),
]:
    print(f"rejected at 5 % with the {name} quantile {q:.2f}: {np.mean(d_lr > q):.3f}")

# %%
# | label: fig-lrt-boundary
# | fig-cap: "Distribution of the likelihood-ratio statistic for adding the back reaction to the true model, over 200 repeated experiments: the empirical distribution function (steps) against $\\chi^2_1$ (dashed) and the 50:50 mixture of a point mass at zero and $\\chi^2_1$ (solid). About half the fits put $k_r$ on its bound at zero."
fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
grid = np.linspace(0, 6, 301)
ax.step(np.sort(d_lr), np.arange(1, N_REP + 1) / N_REP, where="post", color="0.2")
ax.plot(grid, stats.chi2.cdf(grid, 1), "C0--", label=r"$\chi^2_1$")
ax.plot(grid, 0.5 + 0.5 * stats.chi2.cdf(grid, 1), "C1", label="mixture")
ax.set(xlabel=r"$D_\mathrm{LR}$", ylabel="cumulative probability", xlim=(-0.1, 6))
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# About half the statistics are exactly zero, and the rest follow the
# $\chi^2_1$ tail, as the mixture predicts. With the naive quantile, the
# test rejects the true model in fewer than the nominal 5 % of the
# experiments. The same boundary effect acts on the criteria: an extra
# parameter that the fit puts on its bound adds nothing to the fit and
# its full penalty to the criterion, which is why the criteria rarely
# chose the candidates with the back reaction or the influx above.
#
# Likelihood-ratio tests need nested models. For non-nested candidates,
# such as two alternative rate laws, $D_\mathrm{LR}$ has no $\chi^2$
# distribution, and tests exist only under further assumptions
# [@vuong1989]; information criteria and Bayes factors don't need nesting.
# A further caution concerns repeated testing. A search that tests many
# extensions, each at 5 %, accepts a superfluous one far more often than
# 5 % of the time.
#
# ## Bayes factors and the Occam factor {#sec-bayes-factors}
#
# The Bayesian answer to model selection applies Bayes' theorem one level
# up. With prior probabilities $\operatorname{pr}(\mathcal{M}_a)$ of the
# candidates, the posterior probability of a model is proportional to
# $\operatorname{pr}(y \mid \mathcal{M}_a) \operatorname{pr}(\mathcal{M}_a)$,
# and two models compare by the *Bayes factor*
#
# $$
# B_{ab} = \frac{\operatorname{pr}(y \mid \mathcal{M}_a)}
# {\operatorname{pr}(y \mid \mathcal{M}_b)}, \qquad
# \operatorname{pr}(y \mid \mathcal{M}_a) = \int \operatorname{pr}(y \mid
# p_a, \mathcal{M}_a) \operatorname{pr}(p_a \mid \mathcal{M}_a) \,
# \mathrm{d}p_a ,
# $$ {#eq-bayes-factor}
#
# the ratio of the evidences of @eq-bayes [@kass1995]. The evidence is the
# likelihood averaged over the prior, so it measures how well the model
# predicted the data before seeing them. There is no explicit penalty for
# parameters, but there is an implicit one. In @eq-laplace-evidence, the
# terms beyond $\hat{\mathcal{L}}_a$ are, for a Gaussian approximation, the
# logarithm of the *Occam factor*: roughly the ratio of the posterior
# volume to the prior volume of the parameters [@mackay2003]. A parameter
# that the data determine to a small part of its prior range costs the
# logarithm of that ratio. A flexible model spreads its prior predictions
# over many possible data sets and therefore assigns less probability to
# each, including the one observed.
#
# The evidence depends on the prior of each model's parameters, not only
# on their likelihood. For a parameter that the data determine, widening
# its prior by a factor of ten lowers the evidence by $\log 10$, however
# much data there is. With wide enough priors the evidence favours the
# smaller of two nested models whatever the data say, which is *Lindley's
# paradox* [@lindley1957]. Bayes factors therefore need priors that are
# actually meant, not the convenient wide priors that hardly affect a
# posterior. BIC avoids the question by dropping the prior terms of
# @eq-laplace-evidence, which corresponds to a prior with about the
# information of a single data point.
#
# We return to the enzyme assay of @sec-prediction-uncertainty: substrate
# consumed by Michaelis–Menten kinetics with $V_\mathrm{max} = 1$, $K_m =
# 5$, measured 20 times from $s_0 = 0.5$ with $\sigma = 0.01$. Its
# competitor is a first-order (linear) consumption, $\dot s = -k s$, with
# $s(t) = s_0 e^{-k t}$. We write the Michaelis–Menten rate as $k s / (1 +
# s / K_m)$ with $k = V_\mathrm{max} / K_m$, so that both models share
# $k$, with the same log-normal prior of median 1 and standard deviation
# 2, and the linear model is the limit $K_m \to \infty$. We compare the
# original design with an extended one that adds a second time course
# from $s_0 = 20$, with $\sigma = 0.2$. With one and two parameters, the
# evidences are integrals that a grid evaluates accurately; we use a
# log-normal prior of median 1 for $K_m$ and vary its standard deviation
# $\sigma_\mathrm{prior}$ in $\log K_m$.

# %%
from scipy.special import logsumexp, wrightomega

T_ASSAY = np.linspace(0.5, 10.0, 20)
K_TRUE, KM_TRUE = 0.2, 5.0
DESIGNS = {"low": [(0.5, 0.01)], "low + high": [(0.5, 0.01), (20.0, 0.2)]}


def mm_substrate(k, km, s0: float, t: np.ndarray = T_ASSAY) -> np.ndarray:
    """Integrated Michaelis-Menten (@eq-mm-integrated) with V_max = k K_m."""
    with np.errstate(all="ignore"):
        z = np.log(s0 / km) + (s0 - k * km * t) / km
        return km * wrightomega(z).real


def linear_substrate(k, s0: float, t: np.ndarray = T_ASSAY) -> np.ndarray:
    return s0 * np.exp(-k * t)


def assay_nll(prediction, assays) -> np.ndarray:
    """Negative log-likelihood (without constants) of predicted time courses."""
    total = sum(
        0.5 * np.sum(((prediction(s0) - y) / sd) ** 2, axis=-1)
        for (s0, sd), y in assays
    )
    return np.nan_to_num(total, nan=np.inf)


assay_data = {
    name: [
        ((s0, sd), mm_substrate(K_TRUE, KM_TRUE, s0) + sd * rng.standard_normal(20))
        for s0, sd in design
    ]
    for name, design in DESIGNS.items()
}

# grids in log k (both models) and log K_m (Michaelis-Menten only)
log_k = np.log(K_TRUE) + np.linspace(-0.6, 0.6, 601)
log_km = np.linspace(-6.0, 20.0, 1300)
LK, LKM = np.meshgrid(log_k, log_km, indexing="ij")
d_area = (log_k[1] - log_k[0]) * (log_km[1] - log_km[0])


def log_normal_prior(u: np.ndarray, sd: float) -> np.ndarray:
    return -0.5 * (u / sd) ** 2 - 0.5 * np.log(2 * np.pi * sd**2)


rows = {}
for name, assays in assay_data.items():
    nll_lin = assay_nll(lambda s0: linear_substrate(np.exp(log_k)[:, None], s0), assays)
    nll_mm = assay_nll(
        lambda s0: mm_substrate(np.exp(LK)[..., None], np.exp(LKM)[..., None], s0),
        assays,
    )
    n_data = 20 * len(assays)
    row = {
        "2L linear": 2 * nll_lin.min(),
        "2L MM": 2 * nll_mm.min(),
        "dAIC (MM - lin)": 2 * (nll_mm.min() - nll_lin.min()) + 2,
        "dBIC (MM - lin)": 2 * (nll_mm.min() - nll_lin.min()) + np.log(n_data),
    }
    log_z_lin = logsumexp(-nll_lin + log_normal_prior(log_k, 2.0)) + np.log(
        log_k[1] - log_k[0]
    )
    for sd in (1.0, 2.0, 4.0, 8.0):
        log_z_mm = logsumexp(
            -nll_mm + log_normal_prior(LK, 2.0) + log_normal_prior(LKM, sd)
        ) + np.log(d_area)
        row[f"log B (MM : lin), sd {sd:g}"] = log_z_mm - log_z_lin
    rows[name] = row
pd.DataFrame(rows).round(2)

# %% [markdown]
# With the extended design, every method decides overwhelmingly for
# Michaelis–Menten: the linear model can't describe the slow consumption
# at saturating substrate, and its $2\hat{\mathcal{L}}$ is in the
# thousands. With the original design, nothing decides. The linear model
# fits within the noise, Michaelis–Menten fits slightly better at the cost
# of one parameter, the criteria differ by about one unit, and the log
# Bayes factor stays within half a unit of zero, a ratio of evidences
# below 2, whatever the prior of $K_m$. That is the identifiability
# problem of @sec-posterior-profile seen from the side of the models:
# $K_m$ is bounded below but not above, and a Michaelis–Menten model with
# large $K_m$ *is* the linear model.
#
# The table also shows why Lindley's paradox is mild here. The extra
# parameter of the larger model doesn't nest the smaller one at a single
# point, but in a limit, and part of every log-normal prior on $K_m$ lies
# in the region where the two models coincide. Widening the prior moves
# mass to $K_m$ values that the data exclude (small) and to values that
# behave linearly (large), so the evidence changes only slowly. For a
# parameter that the data determine, the evidence would drop by $\log 2$
# for every doubling of the prior's width.
#
# In practice, evidences are rarely available on a grid. Sequential Monte
# Carlo (@sec-smc) estimates them as a by-product (@eq-smc-evidence),
# thermodynamic integration and nested sampling are alternatives, and
# @eq-laplace-evidence is the cheap approximation for well-determined
# parameters. For practically non-identifiable models like the one above,
# the Laplace approximation fails, for the same reasons as the Fisher
# information in @sec-fim.
#
# ## Discrimination: when the data can't decide {#sec-discrimination}
#
# The original assay is an instance of a common situation: several
# candidates fit the data equally well, and every selection method
# reports this honestly, through similar weights, a non-significant test
# or a Bayes factor near one. More careful analysis of the same data
# doesn't help. What helps is new data, from an experiment in which the
# candidates disagree. Model *discrimination* designs such experiments.
# The classical idea compares the predictions of the fitted candidates
# over the possible experiments and measures where they differ most
# relative to the measurement noise and their own prediction uncertainty
# [@box1967]. For the assay, the candidates agree at low substrate and
# disagree at high substrate, where the enzyme saturates.

# %%
# | label: fig-discrimination
# | fig-cap: "Fraction of substrate left after $t = 10$, against the initial substrate $s_0$, for the linear and the Michaelis–Menten model fitted to the original design (measured at $s_0 = 0.5$, dotted line), and the truth. The fits agree where the data were measured and diverge where the enzyme saturates, which is where an experiment discriminates between them."
((_, y_low),) = assay_data["low"]
fit_lin = least_squares(
    lambda u: (linear_substrate(np.exp(u[0]), 0.5) - y_low) / 0.01, [0.0]
).x
fit_mm = least_squares(
    lambda u: (mm_substrate(np.exp(u[0]), np.exp(u[1]), 0.5) - y_low) / 0.01,
    [np.log(K_TRUE), 0.0],
    bounds=(-10, 10),
).x
s0_range = np.geomspace(0.05, 100, 200)
t10 = np.array([10.0])
fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
for curve, kwargs in [
    (
        [linear_substrate(np.exp(fit_lin[0]), s, t10)[0] / s for s in s0_range],
        {"label": "linear fit"},
    ),
    (
        [mm_substrate(*np.exp(fit_mm), s, t10)[0] / s for s in s0_range],
        {"label": "Michaelis–Menten fit"},
    ),
    (
        [mm_substrate(K_TRUE, KM_TRUE, s, t10)[0] / s for s in s0_range],
        {"label": "truth", "color": "k", "ls": ":"},
    ),
]:
    ax.plot(s0_range, curve, **kwargs)
ax.axvline(0.5, color="0.5", ls=":", lw=1)
ax.set(xscale="log", xlabel="$s_0$", ylabel="$s(10) / s_0$")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# Two caveats temper this picture. The fitted Michaelis–Menten curve is
# one of many that fit, and @sec-prediction-uncertainty showed how widely
# its high-substrate predictions scatter; a discriminating design has to
# take that uncertainty into account, or it may choose an experiment in
# which the candidates only appear to differ. And the experiment that
# discriminates best between two candidates is not necessarily the one
# that estimates their parameters best. Both points are the subject of
# optimal experimental design, to which the last part of the book is
# devoted.
#
# ## Searching model spaces {#sec-model-spaces}
#
# With $n_\mathrm{sw}$ optional features that can be combined freely,
# there are $2^{n_\mathrm{sw}}$ candidates. For three features, fitting
# all of them is cheap; for twenty, a million fits are not. Searches then
# move through the space one feature at a time, in the manner of stepwise
# regression:
#
# - **Forward selection** starts from the smallest model and adds the
#   feature that improves the criterion most, as long as one does.
# - **Backward elimination** starts from the largest model and removes
#   features as long as that improves the criterion. It sees every
#   feature in the context of all others, but its starting model may be
#   too large to fit reliably.
# - **Stepwise and adaptive searches** alternate the two, and add moves
#   that swap one feature for another, which escapes some of the local
#   optima of the purely greedy searches. FAMoS [@gabel2019] is an
#   example designed for ODE models.
#
# None of these searches is guaranteed to find the best candidate, since
# the effect of a feature can depend on which others are present. A
# search also introduces a *selection bias*. The criterion of the chosen
# model is the minimum over many noisy values, so it is optimistic, and
# so are the confidence intervals and tests computed afterwards as if the
# model had been fixed in advance [@burnham2002]. The more candidates
# compete, the larger the bias; a model found by a large search is a
# hypothesis to be checked on new data, not a result. A model space should
# therefore contain candidates that are mechanistically plausible, not all
# combinations that can be written down [@kirk2013].
#
# Each candidate's criterion is only as good as its fit. If the optimiser
# misses the optimum of a larger model, the larger model loses unfairly,
# and a nested model can even appear to fit better than the model that
# contains it. Every candidate therefore needs the multistart of
# @sec-multistart. In a search, the optimum of the current model is a good
# additional start for each neighbour: with the new feature switched off
# at its null value, it reproduces the current fit exactly, so the larger
# model can only improve on it.
#
# ## Model selection in MxlPy {#sec-select-mxlpy}
#
# MxlPy's `select` module implements the criteria, tests and searches of
# this chapter:
#
# | Function | Purpose |
# |---|---|
# | `select.ModelSpace`, `select.Switch`, `select.free_parameter` | a base model and switchable features (@sec-model-spaces) |
# | `select.run` | forward, backward, adaptive or brute-force search over a space |
# | `select.compare` | fit and rank explicitly given models, nested or not |
# | `Selection.table`, `Selection.lrt` | criteria, weights, convergence of the starts; likelihood-ratio tests |
# | `select.aic`, `select.aicc`, `select.bic`, `select.model_weights`, `select.lrt` | the formulas on their own |
# | `select.condition_specific` | which parameters differ between conditions (@sec-fit-conditions) |
#
# The criteria need a likelihood loss, here `fit.GaussianNll` with the
# known noise. We build the chain with all four mass-action reactions and
# define the model space: `select.free_parameter` estimates a rate
# constant when its switch is on and fixes it at the given value
# otherwise, which keeps the candidates nested. A plain function is a
# switch that changes the model when on, here by adding the influx.

# %%
# | warning: false
import contextlib
import io

from mxlpy import Model, fit, fns, plot, select
from mxlpy.distributions import LogUniform


def chain_model() -> Model:
    return (
        Model()
        .add_parameters({"k1": 0.5, "k2": 1.0, "kx": 0.1, "kr": 0.1})
        .add_variables({"x": 1.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
        .add_reaction(
            "vx", fns.mass_action_1s, args=["x", "kx"], stoichiometry={"x": -1}
        )
        .add_reaction(
            "vr", fns.mass_action_1s, args=["y", "kr"], stoichiometry={"x": 1, "y": -1}
        )
    )


def add_influx(m: Model) -> None:
    m.add_parameter("b", 0.01)
    m.add_reaction("vb", fns.constant, args=["b"], stoichiometry={"y": 1})


space = select.ModelSpace(
    base=chain_model(),
    switches={
        "deg_x": select.free_parameter("kx", fixed_value=0.0),
        "back": select.free_parameter("kr", fixed_value=0.0),
        "influx": add_influx,
    },
)
data_df = pd.DataFrame(data, index=T, columns=["x", "y"])
starts = {
    "k1": LogUniform(0.05, 5.0),
    "k2": LogUniform(0.05, 5.0),
    **{k: LogUniform(1e-3, 1.0) for k in ("kx", "kr", "b")},
}
bounds = {k: (0.0, 20.0) for k in ("k1", "k2", "kx", "kr", "b")}

# %% [markdown]
# `select.run` fits every candidate from a warm start and `n_starts`
# random starts, drawn from the given distributions, and compares them
# with the chosen criterion (AICc by default). `method="brute_force"` fits
# all eight; `forward`, `backward` and `adaptive` (forward, backward and
# swap moves in turn, like FAMoS) search the space, fitting all neighbours
# of the current model in parallel and warm-starting each from the current
# optimum as described in @sec-model-spaces.

# %%
# | warning: false
with contextlib.redirect_stderr(io.StringIO()):  # silence the progress bar
    selection = select.run(
        space,
        data_df,
        starts,
        loss_fn=fit.GaussianNll(SIGMA),
        method="brute_force",
        n_starts=3,
        bounds=bounds,
    )
selection.table[
    ["k", "log_likelihood", "aic", "aicc", "bic", "delta", "weight", "converged"]
].round(3)

# %% [markdown]
# The ranking and the criteria agree with the hand-built table: MxlPy's
# `log_likelihood` is $-\hat{\mathcal{L}}_a$ without the Gaussian
# constant, as in our table, so even the values agree. `delta` and
# `weight` are $\Delta_a$ and $W_a$ of the selection criterion, and
# `converged` is the fraction of starts that reached the best objective,
# the check of @sec-multistart. `plot.model_selection` shows the
# differences.

# %%
# | label: fig-mxlpy-selection
# | fig-cap: "AICc differences of the eight chain candidates from `select.run`, with their Akaike weights. The dotted lines mark differences of 2 and 10."
plot.model_selection(selection)
plt.show()

# %% [markdown]
# `Selection.lrt` tests two nested candidates. For the back reaction, the
# fit puts $k_r$ on its bound, and the statistic is zero; `lrt` uses the
# $\chi^2$ distribution of Wilks' theorem, which, as @sec-lrt showed, is
# conservative for such boundary cases. With `criterion="lrt"`, the search
# itself uses these tests: a forward move needs a significant
# improvement, a backward move must not make the fit significantly worse.
# `reuse` continues from an earlier selection without refitting its
# candidates.
#
# For our data set, the test of the degradation of $x$ is borderline:
# $D_\mathrm{LR} \approx 3.6$ just misses the 5 % level, so a search with
# tests keeps the base model, where AIC added the reaction. This is the
# difference between the logics of @sec-lrt: the test needs strong
# evidence to give up the null model, the criteria don't.

# %%
# | warning: false
print("deg_x vs base:", selection.lrt("base", "deg_x"))
print("back vs deg_x:", selection.lrt("deg_x", "deg_x+back"))
lrt_selection = select.run(
    space,
    data_df,
    starts,
    loss_fn=fit.GaussianNll(SIGMA),
    criterion="lrt",
    method="forward",
    reuse=selection,
    bounds=bounds,
)
print("forward search with tests:", lrt_selection.path)

# %% [markdown]
# **Non-nested models.** `select.compare` fits and ranks models that are
# given explicitly, for example alternative rate laws. We compare the two
# models of the original assay design. Each model estimates the entries
# of the starting values it has.


# %%
# | warning: false
def consumption(rate_law: str) -> Model:
    m = Model().add_variables({"s": 0.5})
    if rate_law == "linear":
        m.add_parameters({"k": 0.2})
        m.add_reaction(
            "v", fns.mass_action_1s, args=["s", "k"], stoichiometry={"s": -1}
        )
    else:
        m.add_parameters({"vmax": 1.0, "km": 5.0})
        m.add_reaction(
            "v",
            fns.michaelis_menten_1s,
            args=["s", "vmax", "km"],
            stoichiometry={"s": -1},
        )
    return m


with contextlib.redirect_stderr(io.StringIO()):
    assay_selection = select.compare(
        {"linear": consumption("linear"), "Michaelis-Menten": consumption("mm")},
        pd.DataFrame({"s": y_low}, index=T_ASSAY),
        {
            "k": LogUniform(0.01, 10.0),
            "vmax": LogUniform(0.01, 100.0),
            "km": LogUniform(0.01, 100.0),
        },
        loss_fn=fit.GaussianNll(0.01),
        transform="log",
        bounds={"k": (1e-3, 1e3), "vmax": (1e-3, 1e4), "km": (1e-3, 1e4)},
        n_starts=5,
    )
assay_selection.table[["k", "log_likelihood", "aicc", "bic", "delta", "weight"]].round(
    3
)

# %% [markdown]
# As in @sec-bayes-factors, the weights split the support between the
# two models; the data can't decide.
#
# **Comparing model outputs.** The `compare` module compares two given
# models numerically rather than statistically: `compare.steady_states`,
# `compare.time_courses` and `compare.protocol_time_courses` simulate
# both and report the differences of all variables and fluxes, which is
# a quick way to see where two candidates disagree (@sec-discrimination).
# `compare.trajectory_similarity` finds species whose trajectories are
# scaled copies of each other, candidates for lumping in a reduced model
# (@sec-timescales).
#
# **Coming in a later release.** The current development version of
# MxlPy extends the module beyond 0.77, the version this book is built
# with. `select.log_bayes_factor` and `select.posterior_probabilities`
# compute Bayes factors and posterior model probabilities
# (@eq-bayes-factor) from the evidence estimates of sequential Monte
# Carlo fits (@sec-smc). `select.adequacy` checks whether a model misses
# structure by fitting a learned correction, and `select.propose_mechanisms`
# turns such a correction into readable candidate terms by sparse
# regression, which are then ranked with `select.compare`; both belong to
# the mechanistic-learning part of the book. A `design` module selects
# experiments, including ones that discriminate between candidates.
#
# ## Summary
#
# - A larger model always fits at least as well. On data it was fitted
#   to, a model looks better by about one unit of $\chi^2$ per estimated
#   parameter; on new data, it is worse by about as much. Selecting by the
#   fit alone chooses the largest model.
# - AIC corrects the fit by its expected optimism, $2m$, and estimates
#   the prediction error; AICc adds a small-sample correction. BIC
#   approximates the evidence and charges $\log n_y$ per parameter. AIC
#   predicts well, BIC finds the true model with enough data if it is
#   among the candidates; Akaike weights express the relative support.
# - Cross-validation measures the prediction error directly. Which data
#   are left out determines which kind of prediction it assesses.
# - Likelihood-ratio tests compare nested models with $\chi^2$ quantiles.
#   A null value on a parameter bound, such as a rate constant of zero,
#   makes the statistic a 50:50 mixture with a point mass at zero.
# - Bayes factors compare evidences, which penalise flexibility through
#   the Occam factor and depend on the parameter priors.
# - When candidates fit equally well, every method says so. Only new data
#   from an experiment in which the candidates disagree can decide.
# - Searches over model spaces need good fits of every candidate,
#   warm-started from their neighbours, and their results are optimistic
#   hypotheses rather than established models.
# - In MxlPy, `select.ModelSpace` and `select.run` search spaces of
#   switchable features, `select.compare` ranks given models, and
#   `Selection.table` and `Selection.lrt` report criteria, weights and
#   tests.
#
# **In the MxlPy documentation:** *Model selection* (model spaces,
# structure searches, likelihood-ratio tests and explicit comparisons) and
# *Comparisons* (numerical comparison of the steady states and time
# courses of two models).
