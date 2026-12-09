# Roadmap

Chapters are listed in dependency order. Every chapter starts with status `planned`, then becomes `drafted` and finally `reviewed`.

Notebook names refer to `MxlPy/docs/*.ipynb`; module paths are relative to `MxlPy/src/mxlpy/`.

Priorities for topics beyond the original scope: **must** / **should** / **nice**.

## Prerequisite graph

```
1 Models as ODEs ──► 4 Steady states & stability ──► 5 Scans
                                                 ├─► 6 MCA
                                                 └─► 7 Local sensitivities ──► 8 Global SA
2 Integration (before 7's adjoint section)
3 Timescale separation (after 1)

7 ──► 9 Likelihoods ──► 10 Fitting ──► 11 Bayesian inference ─┐
                                   └─► 12 Identifiability ─────┴─► 13 Prediction uncertainty
13 ──► 14 Model selection ──► 15 NODE/UDE, 16 Augmented systems, 17 Surrogates & SBI ──► 18 OED
```

---

## Part I: Foundations

### 1. Models as ODEs — must · drafted
- **Goal:** set up the shared notation: dx/dt = N·v(x, p).
- **Concepts:** stoichiometric matrix, rate laws (mass action, Michaelis–Menten, Hill), derived quantities, conservation laws and moieties, null spaces of N, why conserved pools make the Jacobian singular.
- **Prerequisites:** none.
- **MxlPy:** `basics`, `composition`; `qa.py` (counts conserved pools).

### 2. Numerical integration essentials — should · drafted
- **Goal:** explain enough about solvers that the later choices make sense.
- **Concepts:** explicit vs implicit methods, stiffness, error control and tolerances, events and discontinuities. Covers what each backend offers: scipy, Assimulo, Native (Radau5, LSODA, CVODE), JAX.
- **Prerequisites:** 1.
- **MxlPy:** `integrators`. This chapter overlaps with practical-ode-integration on purpose.

### 3. Timescale separation and quasi-steady state — should · drafted
- **Goal:** model reduction, and how it relates to stiffness.
- **Concepts:** fast and slow variables, QSSA and its validity conditions, rapid-equilibrium assumptions, QSS surrogates.
- **Prerequisites:** 1 (and 2 for the stiffness link).
- **MxlPy:** `surrogates/_qss.py`.

## Part II: Local behaviour

### 4. Jacobian, steady states, stability · drafted
- **Goal:** find steady states and classify them.
- **Concepts:** linearisation, Jacobian, root finding vs simulating to steady state, handling conserved pools (reduced systems), eigenvalues, Lyapunov stability, oscillations.
- **Prerequisites:** 1.
- **MxlPy:** `stability`, `steady-state-model-builder`.

### 5. Parameter scans and bifurcations — nice · drafted
- **Goal:** show how steady states move as parameters change.
- **Concepts:** steady-state and time-course scans, saddle-node and Hopf bifurcations (conceptual only, since MxlPy has no continuation code).
- **Prerequisites:** 4.
- **MxlPy:** `scans`.

### 6. Metabolic control analysis · drafted
- **Goal:** apportion control of fluxes and concentrations among the reactions.
- **Concepts:** elasticities, flux and concentration control coefficients, summation and connectivity theorems, response coefficients, how MCA relates to steady-state sensitivities.
- **Prerequisites:** 4.
- **MxlPy:** `mca`.

### 7. Local sensitivities · drafted
- **Goal:** compute derivatives of trajectories and objectives with respect to parameters.
- **Concepts:**
  - finite differences: step choice, truncation vs round-off error;
  - forward (tangent-linear) sensitivities;
  - continuous vs discrete adjoint, checkpointing;
  - cost as the number of parameters grows vs the number of outputs;
  - which MxlPy backend uses which method.
- **Prerequisites:** 4 (and 2 for the adjoint section).
- **MxlPy:** `forward-sensitivities`, `adjoint-sensitivities`.

### 8. Global sensitivity analysis — should · drafted
- **Goal:** sensitivity across the whole parameter space, not only near one point.
- **Concepts:** Morris screening, Sobol indices, sampling design, when local analysis is enough.
- **Prerequisites:** 7.
- **MxlPy:** `sensitivity`.

## Part III: Inference

### 9. Likelihoods and noise models — must · drafted
- **Goal:** state which statistical model each objective function assumes.
- **Concepts:** least squares as the Gaussian maximum-likelihood estimate, heteroscedastic and relative noise, robust losses, weighting, analysing residuals.
- **Prerequisites:** 1.
- **MxlPy:** `fit/losses.py`, `fuzzy_fitting`.

### 10. Optimisation for fitting · drafted
- **Goal:** how parameters are actually estimated.
- **Concepts:**
  - gradient-free vs gradient-based methods; Gauss–Newton and Levenberg–Marquardt;
  - multistart and local minima;
  - where each backend gets its gradients and Jacobians (scipy, Native LM, JAX);
  - parameter transforms such as log scale;
  - time-dependent inputs;
  - condition-specific and mixed-effects fitting (should).
- **Prerequisites:** 7, 9.
- **MxlPy:** `fitting`, `fitting-lab`, `condition-specific-parameters`, `time-dependent-inputs`, `fit/_joint_mixed.py`, `minimizers/`.

### 11. Bayesian inference — must · drafted
- **Goal:** turn point estimates into posterior distributions.
- **Concepts:** priors, MCMC, SMC, convergence diagnostics, how the posterior relates to profile likelihood.
- **Prerequisites:** 9, 10.
- **MxlPy:** `bayesian-inference`, `fit/_mcmc.py`, `fit/_smc.py`.

### 12. Identifiability · drafted
- **Goal:** decide which parameters the data can actually determine.
- **Concepts:** structural (a-priori, symbolic) vs practical identifiability, Fisher information matrix (FIM), profile likelihood, sloppiness.
- **Prerequisites:** 7, 10.
- **MxlPy:** `parameter_identifiability`, `symbolic/strikepy.py`.

### 13. Uncertainty propagation and prediction uncertainty — must · drafted
- **Goal:** carry parameter uncertainty through to model predictions.
- **Concepts:** Monte Carlo propagation, linearised (delta-method) bands, prediction profile likelihood.
- **Prerequisites:** 11, 12.
- **MxlPy:** `prediction-uncertainty`, `monte-carlo`, `mc.py`, `identify/_prediction.py`.

### 14. Model selection and discrimination — must · drafted
- **Goal:** choose between competing mechanisms.
- **Concepts:** AIC/AICc/BIC, likelihood-ratio tests, model spaces, overfitting, cross-validation.
- **Prerequisites:** 9, 10.
- **MxlPy:** `model-selection`, `comparisons`, `select/`.

## Part IV: Mechanistic learning

### 15. Neural ODEs and universal differential equations · drafted
- **Goal:** combine mechanistic models with learned terms.
- **Concepts:** NODEs vs UDEs, embedding neural networks in RHS terms, training through the solver (links to 7), regularisation, recovering missing mechanisms.
- **Prerequisites:** 7, 10.
- **MxlPy:** `mxl-ude`.

### 16. Augmented systems and the "Markov" requirement · drafted
- **Goal:** know when the measured variables are enough to make the dynamics closed.
- **Concepts:** state sufficiency (Markov property), hidden and unmeasured states, augmented ODEs, delay/memory effects, model-adequacy checks.
- **Prerequisites:** 15.
- **MxlPy:** `augmented-ode`; roadmap `select/_adequacy.py`.

### 17. Surrogates and simulation-based inference — should · drafted
- **Goal:** replace expensive simulations with learned approximations, and do inference without a likelihood.
- **Concepts:** learned surrogates, neural posterior estimation, amortised inference.
- **Prerequisites:** 11, 15.
- **MxlPy:** `mxl-surrogates`, `mxl-npe`, `surrogates/`, `npe/`.

## Part V: Designing experiments

### 18. Optimal experimental design · drafted
- **Goal:** choose experiments that are as informative as possible.
- **Concepts:** FIM criteria (D, A, E), robust and Bayesian OED, design for prediction, design for model discrimination, sequential design.
- **Prerequisites:** 12, 13, 14 (and 11 for Bayesian OED).
- **MxlPy:** `optimal-experimental-design`, `design/`; OED roadmap in 0-admin `TODO.md`.

## Appendices — nice

- **A. Isotope label models · drafted:** isotopomer expansion, labels as extra observables. MxlPy: `label-models`, `label_map.py`, `linear_label_map.py`.
- **B. Compartments and units · drafted:** volumes, amounts vs concentrations, unit inference. MxlPy: `compartmentalisation`, `units.py`.
- **C. Notation and linear-algebra refresher · drafted:** conventions (layout, transposes, norms, logarithms; symbols stay in the notation table of the preface), rank and null spaces, linear solves, eigenvalues and the matrix exponential, positive-definite matrices and Cholesky, determinant and trace, SVD and condition numbers, least squares and the pseudo-inverse.
