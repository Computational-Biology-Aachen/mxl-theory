# %% [markdown]
# # Notation and linear algebra {#sec-linear-algebra}
#
# Almost every chapter of this book ends in a matrix computation. A
# conservation law is a null vector of the stoichiometric matrix, a
# steady state is stable when the eigenvalues of its Jacobian have
# negative real parts, a parameter is identifiable when a sensitivity
# matrix has full rank, a confidence region is the ellipsoid of a
# positive-definite matrix, and an experimental design maximises its
# determinant. This appendix collects those tools in one place. The
# first section fixes the conventions the book writes them in; the
# symbols themselves are listed in the
# [notation table of the preface](../index.qmd#sec-notation), which stays the single reference for what each letter
# means. The remaining sections are a refresher of the linear algebra
# the book relies on, each with its intuition, a short NumPy/SciPy
# example where computing it shows something the formula doesn't, and
# pointers to where the book uses it. @strang2016 is a gentle
# introduction to all of it, @horn2013 the reference for the theory,
# and @golub2013 and @trefethen1997 for the numerical algorithms.
#
# ## Conventions {#sec-la-conventions}
#
# **Typography.** Scalars, vectors and matrices are all set in italics,
# without bold face; their role follows from the notation table and
# from the context. As a rule, lowercase letters are scalars or vectors
# ($x$, $p$, $v$, $\chi$) and uppercase letters are matrices ($N$, $J$,
# $S$, $\Sigma$). Calligraphic letters mark objects with a special role,
# such as the loss $\mathcal{L}$ and the Fisher information
# $\mathcal{I}$. Entries carry subscripts: $x_i$ is entry $i$ of $x$,
# $N_{ij}$ the entry of $N$ in row $i$ and column $j$. Subscripts that
# are not indices are set upright ($V_\mathrm{max}$, $f_\mathrm{mech}$).
# A few objects have their own index positions: $x^*$ is a steady state,
# $p^{(k)}$ the $k$-th iterate of an optimiser, $p^{[i]}$ the $i$-th
# sample of a distribution, and $x_k$ the numerical solution at time
# $t_k$, which context separates from the entry $x_i$.
#
# **Vectors and matrices.** Vectors are columns, so $x \in
# \mathbb{R}^n$ is an $n \times 1$ matrix. Row vectors are written as
# such, $\ell \in \mathbb{R}^{1 \times n}$, or as transposes. The
# transpose of $A$ is $A^\top$, its inverse $A^{-1}$ and its
# pseudo-inverse $A^+$ (@sec-la-least-squares). $I$ is the identity
# matrix, $\mathbf{1}$ the vector of ones, and $e_j$ the $j$-th unit
# vector, with the size implied by the context. $\operatorname{diag}(a)$
# is the diagonal matrix with the entries of the vector $a$ on its
# diagonal (the scaling matrices $D_v$, $D_x$, $D_j$ of @sec-mca are of
# this form), and $a \odot b$ the elementwise product of two vectors,
# $a \odot b = \operatorname{diag}(a) \, b$. The null space, rank, trace
# and determinant are written $\ker A$, $\operatorname{rank} A$,
# $\operatorname{tr} A$ and $\det A$.
#
# **Norms.** $\lVert a \rVert$ without subscript is the Euclidean norm,
# $\lVert a \rVert^2 = a^\top a = \sum_i a_i^2$; for a matrix it is the
# induced norm, the largest singular value (@sec-la-svd). Other norms
# are named explicitly, such as the weighted root-mean-square norm of
# the error estimate in @sec-tolerances.
#
# **Logarithms.** $\log$ is the natural logarithm, so $\theta = \log p$
# measures parameters in units of $e$-fold changes. Where the book
# writes $\ln$, mostly for scaled derivatives such as $\partial \ln v /
# \partial \ln x$ in @sec-mca, it means the same function. Logarithms to
# base 10 are always written $\log_{10}$; MxlPy reports log parameters
# in decades, which differ from natural-log units by the factor $\ln
# 10 \approx 2.3$.
#
# **Indices.** Mathematical indices count from 1: species $x_1, \dots,
# x_n$, parameters $p_1, \dots, p_m$, reactions $v_1, \dots, v_r$. Code
# counts from 0, so `x[0]` is $x_1$.
#
# ### Derivatives {#sec-la-derivatives}
#
# Derivatives of vector-valued functions follow the *numerator layout*:
# the derivative of $f \in \mathbb{R}^n$ with respect to $x \in
# \mathbb{R}^k$ is the $n \times k$ matrix
#
# $$
# \frac{\partial f}{\partial x} =
# \begin{pmatrix}
# \partial f_1 / \partial x_1 & \cdots & \partial f_1 / \partial x_k \\
# \vdots & & \vdots \\
# \partial f_n / \partial x_1 & \cdots & \partial f_n / \partial x_k
# \end{pmatrix} ,
# $$ {#eq-numerator-layout}
#
# one row per output and one column per input. The Jacobian $J =
# \partial f / \partial x$ (@eq-jacobian) is $n \times n$, the
# elasticities $E = \partial v / \partial x$ are $r \times n$, and the
# sensitivities $S = \partial x / \partial p$ (@eq-sens) are $n \times
# m$, one column per parameter. With this layout the chain rule is
# matrix multiplication in the natural order, $\partial f(v(x)) /
# \partial x = (\partial f / \partial v)(\partial v / \partial x)$,
# which is how @eq-jacobian factors into $N E$.
#
# The derivative of a *scalar* with respect to a vector is then a row.
# Its transpose, the *gradient*, is a column: $\nabla \mathcal{L} =
# (\partial \mathcal{L} / \partial p)^\top \in \mathbb{R}^m$. The
# Hessian $\nabla^2 \mathcal{L}$ is the symmetric $m \times m$ matrix of
# second derivatives. For the least-squares loss $\mathcal{L} = \tfrac12
# \chi^\top \chi$, the chain rule gives $\nabla \mathcal{L} =
# S_\chi^\top \chi$ (@eq-ls-derivatives), and for a prediction the
# gradient $\nabla \hat y_\star$ enters the delta method as $\nabla \hat
# y_\star^\top \Sigma \nabla \hat y_\star$ (@eq-delta-method).
#
# Three identities of matrix calculus [@magnus2019] appear repeatedly.
# For an invertible matrix $A$ that depends on a parameter, and a
# symmetric $A$ in the last one,
#
# $$
# \mathrm{d}(A^{-1}) = -A^{-1} \, (\mathrm{d}A) \, A^{-1} , \qquad
# \mathrm{d} \log \det A = \operatorname{tr}\bigl(A^{-1} \,
# \mathrm{d}A\bigr) , \qquad
# \nabla_a \bigl(\tfrac12 a^\top A a\bigr) = A a .
# $$ {#eq-matrix-calculus}
#
# The first is the derivative of a linear solve, the root of the
# implicit-function formula @eq-ift and of the control coefficients in
# @eq-control-matrices. The second is the derivative of the D-optimality
# criterion of @sec-oed-criteria and of the Laplace correction in
# @eq-laplace-marginal. The third says that a quadratic form has the
# matrix as its Hessian, which is why the Gauss–Newton step solves a
# linear system with $S_\chi^\top S_\chi$ (@eq-gauss-newton).
#
# ## Rank and null spaces {#sec-la-rank}
#
# A matrix $A \in \mathbb{R}^{k \times l}$ maps $\mathbb{R}^l$ to
# $\mathbb{R}^k$. Its *rank* is the number of linearly independent
# columns, which equals the number of independent rows. Its *null
# space* (or *kernel*) $\ker A$ contains all vectors that $A$ maps to
# zero, $A a = 0$, and its *left null space* all rows with $\ell A =
# 0$, the null space of $A^\top$. The rank–nullity theorem counts them:
#
# $$
# \dim \ker A = l - \operatorname{rank} A , \qquad
# \dim \ker A^\top = k - \operatorname{rank} A .
# $$ {#eq-rank-nullity}
#
# Every direction in which $A$ "loses information" shows up in a null
# space, and the book reads it there again and again:
#
# - The left null space of $N$ holds the conservation laws, $L N = 0$,
#   and there are $n - \operatorname{rank} N$ of them
#   (@sec-conservation). The right null space holds every steady-state
#   flux distribution, $v^* = K \alpha$ (@eq-kernel).
# - Conservation laws are left null vectors of $J$ too, which makes the
#   Jacobian singular (@eq-rank). The link matrix $\Lambda$ and the
#   reduced Jacobian of @sec-control-coefficients remove exactly this
#   null space.
# - The unit tangent of a continuation branch spans the null space of
#   the $n \times (n + 1)$ matrix $(f_x, f_p)$ (@sec-arclength).
# - A parameter combination in the null space of the
#   observability–identifiability matrix $\mathcal{O}$ or of the
#   residual Jacobian $S_\chi$ changes no output, so it is
#   non-identifiable (@sec-lie-derivatives, @sec-fim).
# - Unit inference solves a linear system for the dimension exponents
#   of all quantities; when it is rank deficient, its null space holds
#   the units that its explicit anchors leave undetermined
#   (@sec-unit-inference).
#
# In exact arithmetic, rank is a matter of counting. In floating point
# it is a matter of judgement: a matrix that is singular in theory is
# almost never singular after rounding, and a matrix that is
# nonsingular in theory can be singular to working precision. The
# reliable way to decide is the singular value decomposition of
# @sec-la-svd: the rank is the number of singular values above a
# tolerance [@golub2013]. The stoichiometric matrix of @sec-models, with
# rows $\mathrm{S}$, $\mathrm{P}$, $\mathrm{ATP}$, $\mathrm{ADP}$ and
# four reactions, shows both an exact basis from SymPy and an
# orthonormal one from SciPy, and what a perturbation of size
# $10^{-10}$, a typical rounding error of measured or computed
# coefficients, does to the rank.

# %%
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import sympy
from scipy.integrate import solve_ivp
from scipy.stats import chi2

#                inflow  S+ATP->P+ADP  P out  ADP->ATP
N = np.array(
    [
        [1, -1, 0, 0],  # S
        [0, 1, -1, 0],  # P
        [0, -1, 0, 1],  # ATP
        [0, 1, 0, -1],  # ADP
    ]
)

print("rank N =", np.linalg.matrix_rank(N))
print("left null space, exact:     ", [list(b) for b in sympy.Matrix(N).T.nullspace()])
print("left null space, orthonormal:", scipy.linalg.null_space(N.T).T.round(3))
print("right null space, exact:    ", [list(b) for b in sympy.Matrix(N).nullspace()])

rng = np.random.default_rng(1)
N_perturbed = N + 1e-10 * rng.standard_normal(N.shape)
print("singular values, perturbed:", np.linalg.svd(N_perturbed, compute_uv=False))
print("rank, default tolerance:", np.linalg.matrix_rank(N_perturbed))
print("rank, rtol = 1e-8:      ", np.linalg.matrix_rank(N_perturbed, rtol=1e-8))

# %% [markdown]
# The exact basis is the readable one, ATP + ADP. The orthonormal one
# spans the same space, scaled to unit length; for larger networks the
# two differ by more than a factor, because any invertible combination
# of basis vectors is again a basis. After the perturbation, the
# smallest singular value is of the order of the perturbation instead
# of zero, and NumPy's
# default tolerance, a few multiples of machine precision, calls the
# matrix nonsingular. A tolerance that reflects how accurate the entries
# actually are restores the conservation law. MxlPy makes the same
# decision with a relative tolerance on the singular values, for $N$ in
# its quality report (`mxlpy.qa`) and for $S_\chi$ in
# `identify.fisher_information` (@sec-ident-mxlpy).
#
# ## Solving linear systems {#sec-la-solve}
#
# The most frequent linear-algebra operation in this book is solving $A
# a = b$ for a square, nonsingular $A$: every Newton step for a steady
# state (@sec-newton), every Newton iteration inside an implicit
# integrator with the matrix $I - h \gamma J$ (@eq-newton-matrix), the
# steady-state sensitivities $J \, \partial x^* / \partial p = -\partial
# f / \partial p$ (@eq-ift) and the control coefficients
# (@eq-control-matrices).
#
# Such systems are solved, not inverted. Gaussian elimination with
# partial pivoting factors $A = P_\mathrm{LU} L_\mathrm{LU} U_\mathrm{LU}$
# into a permutation and a lower and an upper triangular matrix, at a
# cost of $O(k^3)$ for a $k \times k$ matrix; each right-hand side then
# costs only two triangular solves, $O(k^2)$ [@golub2013]. Forming
# $A^{-1}$ costs about three times as much as one factorisation and is
# less accurate [@higham2002]. Two consequences shape how solvers work.
# The factorisation can be reused for many right-hand sides, which is
# why @eq-ift costs one factorisation for all $m$ parameters, and why
# stiff integrators keep the factorised Newton matrix over many steps
# until the step size or the Jacobian changes much. And when the book
# writes $A^{-1} b$, as in $C^x = -\Lambda M^{-1} N_R$, it means the
# solution of a linear system, which is how the code computes it
# (`np.linalg.solve`, `scipy.linalg.lu_factor` and `lu_solve`).
#
# How accurate the solution is depends on the condition number of $A$,
# which @sec-la-svd introduces.
#
# ## Eigenvalues and eigenvectors {#sec-la-eigen}
#
# An *eigenvector* $u$ of a square matrix $A$ is a direction that $A$
# only stretches, $A u = \lambda u$, by the *eigenvalue* $\lambda$. The
# eigenvalues are the roots of the characteristic polynomial $\det(A -
# \lambda I)$, so a real $n \times n$ matrix has $n$ of them, counted
# with multiplicity, and complex ones come in conjugate pairs $\sigma
# \pm i \omega$. If $A$ has $n$ independent eigenvectors, collect them
# as the columns of a matrix $U$; then
#
# $$
# A = U \operatorname{diag}(\lambda) \, U^{-1} ,
# \qquad
# \operatorname{tr} A = \sum_i \lambda_i ,
# \qquad
# \det A = \prod_i \lambda_i .
# $$ {#eq-eigendecomposition}
#
# In the coordinates $c = U^{-1} a$ of the eigenbasis, $A$ acts on each
# coordinate separately, as multiplication by $\lambda_i$. This is what
# makes eigenvalues the language of linear dynamics: @eq-modes
# decomposes the linearised dynamics around a steady state into modes
# $e^{\lambda_i t} u_i$, the spectral abscissa $\alpha(J)$ decides
# stability (@sec-linearisation), the trace and determinant classify all
# two-dimensional steady states (@eq-trace-det), and a pair of
# eigenvalues crossing the imaginary axis is a Hopf bifurcation
# (@sec-hopf). For numerical integration, the eigenvalues of $J$ set the
# stability limit of explicit methods (@sec-stiffness), and their spread
# measures the separation of timescales (@sec-qss-stiffness).
#
# Two caveats. A matrix without a full set of eigenvectors (a *defective*
# matrix, such as a chain of equal rate constants) has no decomposition
# @eq-eigendecomposition; its modes pick up polynomial factors $t^k
# e^{\lambda t}$ (the Jordan form [@horn2013]). And when the
# eigenvectors are far from orthogonal, as for $J$ of a long pathway,
# $U$ is ill-conditioned, the eigenvalues are sensitive to small changes
# of $A$, and perturbations can grow transiently by large factors
# before the eigenvalues make them decay [@trefethen2005]. The
# eigenvalues describe the long run, not every transient.
#
# ### Symmetric matrices {#sec-la-symmetric}
#
# For a *symmetric* matrix, $A = A^\top$, the picture is as simple as it
# gets. The spectral theorem says that all eigenvalues are real and the
# eigenvectors can be chosen orthonormal, $U^{-1} = U^\top$:
#
# $$
# A = U \operatorname{diag}(\lambda) \, U^\top
# = \sum_i \lambda_i \, u_i u_i^\top .
# $$ {#eq-spectral}
#
# The Hessian $\nabla^2 \mathcal{L}$, the Fisher information
# $\mathcal{I}$, every covariance matrix $\Sigma$ and $S_\chi^\top
# S_\chi$ are symmetric, so the decomposition of @eq-fim-eigen is of
# this form. Symmetric eigenproblems have their own, faster and more
# accurate solver, `np.linalg.eigh`, which returns the eigenvalues in
# ascending order.
#
# ### The matrix exponential {#sec-la-expm}
#
# The linear ODE $\dot a = A a$ with $a(0) = a_0$ has the solution
#
# $$
# a(t) = e^{A t} a_0 , \qquad
# e^{A t} = \sum_{k=0}^{\infty} \frac{(A t)^k}{k!}
# = U \operatorname{diag}\bigl(e^{\lambda t}\bigr) \, U^{-1} ,
# $$ {#eq-matrix-exponential}
#
# the last form for a diagonalisable $A$. @eq-modes is this formula
# written out. For a linear model, one matrix exponential replaces a
# numerical integration: it advances the state over a fixed time step
# exactly (@sec-ms-candidates), gives the trajectories of the linear
# chain in @sec-sloppiness, and solves the positional enrichment
# equations of @sec-linear-labels in closed form. Forward sensitivities
# (@eq-forward-sens) and the linearised dynamics around a steady state
# are linear ODEs too, but with time-dependent or approximate
# coefficients.
#
# Neither the series nor the eigendecomposition is a good way to compute
# $e^{A t}$; the first suffers from cancellation, and the second fails
# for defective or nearly defective $A$. @moler2003 review "nineteen
# dubious ways" to do it. SciPy's `expm` uses the method that survived,
# scaling and squaring with a Padé approximant [@higham2005]: compute
# $e^{A t / 2^s}$ for an $s$ that makes the argument small, then square
# $s$ times. For a damped rotation, the three routes agree:

# %%
A = np.array([[-0.5, -2.0], [1.0, -0.3]])  # a damped rotation
a0 = np.array([1.0, 0.0])
t = np.linspace(0.0, 10.0, 101)

lam, U = np.linalg.eig(A)
print("eigenvalues:", lam.round(4))
print(f"trace {np.trace(A):.2f} = sum {lam.sum().real:.2f}")
print(f"det   {np.linalg.det(A):.2f} = product {lam.prod().real:.2f}")

a_expm = np.array([scipy.linalg.expm(A * ti) @ a0 for ti in t])
c = np.linalg.solve(U, a0)  # coordinates of a0 in the eigenbasis
a_modes = (U @ (c[:, None] * np.exp(lam[:, None] * t))).real.T
a_ode = solve_ivp(lambda _, a: A @ a, (0, 10), a0, t_eval=t, rtol=1e-10, atol=1e-12).y.T

print(f"max |expm - modes| = {np.abs(a_expm - a_modes).max():.1e}")
print(f"max |expm - ODE|   = {np.abs(a_expm - a_ode).max():.1e}")

# %% [markdown]
# The eigenvalues $-0.4 \pm 1.41 i$ predict oscillations with angular
# frequency $\omega \approx 1.41$ that decay as $e^{-0.4 t}$, and the
# trace and determinant are the sum and product of the eigenvalues, as
# @eq-eigendecomposition says.
#
# ## Positive-definite matrices {#sec-la-spd}
#
# A symmetric matrix $A$ is *positive definite* if $a^\top A a > 0$ for
# every $a \ne 0$, and *positive semi-definite* if $a^\top A a \ge 0$.
# By @eq-spectral, $a^\top A a = \sum_i \lambda_i (u_i^\top a)^2$, so
# positive definite means that all eigenvalues are positive. Three
# kinds of positive-definite matrices run through the book:
#
# - **Gram matrices** $B^\top B$ are always positive semi-definite,
#   since $a^\top B^\top B a = \lVert B a \rVert^2$, and positive
#   definite exactly when $B$ has full column rank. The Fisher
#   information $\mathcal{I} = S_\chi^\top S_\chi$ (@eq-fisher) and the
#   Gauss–Newton matrix are of this kind, and they are singular exactly
#   when a parameter combination is non-identifiable (@sec-fim).
# - **Hessians at a minimum** are positive semi-definite. A Newton step
#   with an indefinite Hessian need not go downhill, which is why
#   quasi-Newton methods keep their approximation $H^{(k)}$ positive
#   definite and Levenberg–Marquardt adds a positive diagonal
#   (@sec-gradient-based).
# - **Covariance matrices** are positive semi-definite, since
#   $a^\top \Sigma a$ is the variance of $a^\top$ times the random
#   vector. A linear map $B$ transforms a covariance as
#   $\operatorname{Cov}(B a) = B \Sigma B^\top$. With $B = \nabla \hat
#   y_\star^\top$ this is the delta method (@eq-delta-method), and with
#   $B = \operatorname{diag}(p)^{-1}$ it is the change to log
#   coordinates (@sec-fim).
#
# The quadratic form of a positive-definite matrix describes an
# ellipsoid. The set $\{a : a^\top A^{-1} a \le c\}$ has its axes along
# the eigenvectors $u_i$ of $A$ and half-lengths $\sqrt{c \lambda_i}$.
# For a Gaussian with covariance $\Sigma$, the quadratic form $a^\top
# \Sigma^{-1} a$ follows a $\chi^2$ distribution with as many degrees of
# freedom as $a$ has entries, so with $c$ its $95\,\%$ quantile the
# ellipsoid is the $95\,\%$ confidence region of @sec-fim and
# @sec-oed-criteria. Its volume is proportional to $\sqrt{\det \Sigma}$.
#
# ### Cholesky factorisation {#sec-la-cholesky}
#
# Every positive-definite matrix has a unique factorisation
#
# $$
# A = G G^\top ,
# $$ {#eq-cholesky}
#
# with $G$ lower triangular with a positive diagonal, its *Cholesky
# factor* [@golub2013]. It costs half an LU factorisation, and it fails
# exactly when $A$ is not positive definite, which makes it the
# standard test. The factor is a square root of $A$, and that is what
# the book uses it for:
#
# - **Sampling.** If $\xi$ is a vector of independent standard normal
#   variables, $\hat p + G \xi$ has mean $\hat p$ and covariance $G
#   G^\top = \Sigma$. The Metropolis proposals of @sec-mcmc and
#   @sec-smc and the Monte Carlo samples of @sec-oed-bayesian are drawn
#   this way; NumPy's `multivariate_normal`, used in
#   @sec-mc-propagation, does the same with a square root from the
#   SVD.
# - **Ellipses.** $\hat p + \sqrt{c} \, G (\cos \phi, \sin \phi)^\top$
#   traces the boundary of the confidence ellipse, as in the figures of
#   @sec-fim and @sec-oed-criteria.
# - **Determinants.** $\log \det A = 2 \sum_i \log G_{ii}$, without
#   overflow for large matrices (@sec-la-det).
# - **Parametrising covariances.** Any lower triangular matrix with a
#   positive diagonal defines a valid covariance. Neural posterior
#   estimation lets a network output $G$, with the diagonal through an
#   exponential, rather than $\Sigma$ itself (@sec-npe).
#
# The example draws samples from a Gaussian with strongly correlated
# parameters, the typical shape of a sloppy fit, and checks the
# ellipse, the fraction of samples inside it, and the determinant.

# %%
Sigma = np.array([[0.25, 0.27], [0.27, 0.36]])  # correlation 0.9
G = np.linalg.cholesky(Sigma)
xi = rng.standard_normal((2, 2000))
samples = G @ xi

c95 = chi2.ppf(0.95, df=2)
phi = np.linspace(0, 2 * np.pi, 200)
ellipse = np.sqrt(c95) * G @ np.array([np.cos(phi), np.sin(phi)])
quad_form = np.sum(scipy.linalg.solve_triangular(G, samples, lower=True) ** 2, axis=0)
eigval, eigvec = np.linalg.eigh(Sigma)

print("sample covariance:\n", np.cov(samples).round(3))
print(f"fraction inside the 95 % ellipse: {np.mean(quad_form <= c95):.3f}")
print(
    f"log det: Cholesky {2 * np.log(np.diag(G)).sum():.4f}, slogdet {np.linalg.slogdet(Sigma)[1]:.4f}"
)
try:
    np.linalg.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
except np.linalg.LinAlgError as err:
    print("indefinite matrix:", err)

# %%
# | label: fig-la-ellipse
# | fig-cap: "Samples $G \\xi$ of a Gaussian with covariance $\\Sigma$ (dots), the 95 % ellipse $\\sqrt{c} \\, G (\\cos\\phi, \\sin\\phi)^\\top$ (line), and its half-axes $\\sqrt{c \\lambda_i} \\, u_i$ along the eigenvectors of $\\Sigma$ (arrows). The long axis is the poorly determined combination, the short one the well-determined combination."
fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
ax.scatter(*samples, s=3, alpha=0.3, color="C0")
ax.plot(*ellipse, color="C1")
for value, vector in zip(eigval, eigvec.T, strict=True):
    ax.annotate(
        "",
        xy=np.sqrt(c95 * value) * vector,
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": "C3"},
    )
ax.set(xlabel="$a_1$", ylabel="$a_2$", aspect="equal")
plt.show()

# %% [markdown]
# About $95\,\%$ of the samples fall inside the ellipse, and the sample
# covariance reproduces $\Sigma$ up to Monte Carlo error. The
# eigenvalues of $\Sigma$ differ by a factor of about 20: one
# combination of the two parameters is known much better than either
# parameter alone.
#
# ## Determinant and trace {#sec-la-det}
#
# The determinant of a matrix is the factor by which it scales volumes,
# and by @eq-eigendecomposition the product of its eigenvalues; the
# trace is their sum. Both appear as scalar summaries of a matrix where
# one number has to stand for all of it.
#
# - **Stability in two dimensions.** $\operatorname{tr} J$ and $\det J$
#   determine both eigenvalues of a $2 \times 2$ Jacobian
#   (@eq-trace-det); a saddle-node bifurcation is where $\det J$ passes
#   through zero, a Hopf bifurcation where $\operatorname{tr} J$ does
#   while $\det J > 0$ (@sec-hopf).
# - **Design criteria.** D-optimality maximises $\log \det
#   \mathcal{I}$, which shrinks the volume of the confidence ellipsoid,
#   and A-optimality minimises $\operatorname{tr} \mathcal{I}^{-1}$, the
#   sum of the variances (@eq-oed-criteria).
# - **Evidence and model selection.** The Laplace approximation of an
#   integral over parameters contributes $-\tfrac12 \log \det$ of the
#   curvature (@eq-laplace-marginal, @sec-information-criteria), and
#   the effective number of parameters of a penalised fit is a trace
#   (@sec-adequacy).
#
# Two rules explain several statements of those chapters. Scaling a
# $k \times k$ matrix scales its determinant by a power, $\det(c A) =
# c^k \det A$, and $\det(B A C) = \det B \det A \det C$. So $n_y$
# repetitions of an experiment multiply $\det \mathcal{I}$ by $n_y^m$,
# which is the $m \log n_y$ term of the BIC (@sec-information-criteria),
# and a change of parameter units, $\mathcal{I} \to D \mathcal{I} D$
# with a diagonal $D$, changes $\log \det \mathcal{I}$ by a constant
# and leaves the D-optimal design unchanged (@sec-oed-criteria).
#
# Determinants of large matrices overflow or underflow easily, since a
# product of a hundred eigenvalues of size $10^{-5}$ is $10^{-500}$.
# Code therefore works with $\log \det$, from a Cholesky or LU
# factorisation (`np.linalg.slogdet`), never with $\det$ itself. As a
# test for singularity the determinant is useless: $\det(10^{-1} I)$ is
# $10^{-100}$ for a $100 \times 100$ matrix that is perfectly
# conditioned. Singularity is a question for the singular values.
#
# ## Singular value decomposition {#sec-la-svd}
#
# Every matrix $B \in \mathbb{R}^{k \times l}$, square or not, has a
# *singular value decomposition* (SVD)
#
# $$
# B = \sum_{i=1}^{\min(k, l)} \varsigma_i \, \phi_i \psi_i^\top ,
# \qquad \varsigma_1 \ge \varsigma_2 \ge \dots \ge 0 ,
# $$ {#eq-svd}
#
# with orthonormal left singular vectors $\phi_i \in \mathbb{R}^k$ and
# right singular vectors $\psi_i \in \mathbb{R}^l$ [@golub2013]. It
# says that every linear map is a rotation, a stretch of each axis by
# $\varsigma_i$, and another rotation: $B \psi_i = \varsigma_i \phi_i$.
# The right singular vectors of $B$ are the eigenvectors of the Gram
# matrix $B^\top B$, with eigenvalues $\varsigma_i^2$; for $B = S_\chi$
# this is the eigendecomposition of the Fisher information,
# @eq-fim-eigen. The SVD answers most questions about a matrix
# reliably:
#
# - **Rank and null space.** The rank is the number of nonzero singular
#   values, and the $\psi_i$ of the zero ones span $\ker B$; numerically,
#   "zero" means below a tolerance (@sec-la-rank). This is how
#   `scipy.linalg.null_space` and `np.linalg.matrix_rank` work.
# - **Norm and condition.** $\lVert B \rVert = \varsigma_1$, and the
#   *condition number* of a matrix of full column rank is
#   $\operatorname{cond}(B) = \varsigma_1 / \varsigma_l$, the ratio of
#   the largest to the smallest stretch. It bounds how much relative
#   errors in the data are amplified in the solution of a linear system
#   or least-squares problem: with machine precision $\varepsilon
#   \approx 10^{-16}$, a stable solver loses about $\log_{10}
#   \operatorname{cond}(B)$ of its 16 digits [@higham2002].
# - **Best low-rank approximation.** Truncating @eq-svd after $q$ terms
#   gives the matrix of rank $q$ closest to $B$, in the Euclidean and
#   the Frobenius norm [@eckart1936].
#
# In the book, a spread of singular values is the signature of
# sloppiness (@sec-sloppiness): the stiff and sloppy parameter
# combinations are the right singular vectors $\psi_i$ of $S_\chi$
# with large and small $\varsigma_i$, and the condition number of the
# Hessian slows gradient descent (@sec-gradient-based) and changes
# drastically with the parametrisation (@sec-fit-transform). The
# modified E-criterion of @sec-oed-criteria minimises
# $\operatorname{cond}(\mathcal{I})$ directly.
#
# The residual Jacobian of a sum of eight exponentials, $\hat y(t) =
# \sum_i e^{-p_i t}$ with rates between $0.5$ and $2$, in log
# parameters, is a small sloppy model in this sense:

# %%
rates = np.geomspace(0.5, 2.0, 8)
t_obs = np.linspace(0.1, 10.0, 50)
S_chi = -rates * t_obs[:, None] * np.exp(-rates * t_obs[:, None])  # d y / d log p

sing = np.linalg.svd(S_chi, compute_uv=False)
print("singular values:", np.array2string(sing, precision=1, separator=", "))
print(f"cond(S_chi)           = {np.linalg.cond(S_chi):.1e}")
print(f"cond(S_chi^T S_chi)   = {np.linalg.cond(S_chi.T @ S_chi):.1e}")

# %% [markdown]
# The singular values fall by a factor of three to ten from one to the
# next, over five orders of magnitude, the pattern that
# @gutenkunst2007 found in published models. The condition number of
# the Gram matrix is the square of that of $S_\chi$, a fact that
# matters for the next section.
#
# ## Least squares and the pseudo-inverse {#sec-la-least-squares}
#
# An overdetermined system $B a \approx b$, with more equations than
# unknowns, has no exact solution in general. Its *least-squares*
# solution minimises $\lVert B a - b \rVert^2$; setting the gradient
# $B^\top (B a - b)$ to zero gives the *normal equations*
#
# $$
# B^\top B \, a = B^\top b .
# $$ {#eq-normal-equations}
#
# Each Gauss–Newton step solves such a problem with $B = S_\chi$ and $b
# = -\chi$ (@eq-gauss-newton), Levenberg–Marquardt adds a diagonal to
# $B^\top B$ (@eq-levenberg-marquardt), and a linear model fitted with
# known noise is exactly @eq-normal-equations with rows weighted by
# $1 / \sigma_i$ (@sec-gaussian-ml).
#
# @eq-normal-equations is the right way to *think* about least squares
# but the wrong way to *compute* it, because $\operatorname{cond}(B^\top
# B) = \operatorname{cond}(B)^2$. Forming $B^\top B$ discards the
# information in the singular values below $\sqrt{\varepsilon} \,
# \varsigma_1$ before any solver sees the matrix. Solvers instead
# factor $B$ itself, by a QR factorisation or the SVD, and lose only
# $\operatorname{cond}(B)$ [@golub2013; @higham2002]. With the
# exponential model of the previous section and exact data:

# %%
a_true = np.ones(rates.size)
b = S_chi @ a_true
a_normal = np.linalg.solve(S_chi.T @ S_chi, S_chi.T @ b)
a_lstsq = np.linalg.lstsq(S_chi, b, rcond=None)[0]
for name, a_hat in {"normal equations": a_normal, "lstsq (SVD)": a_lstsq}.items():
    err = np.linalg.norm(a_hat - a_true) / np.linalg.norm(a_true)
    print(f"{name:17s} relative error {err:.0e}")

# %% [markdown]
# The normal equations lose about twice as many digits as the SVD-based
# solver, as predicted. This is why SciPy's `least_squares`, and with it
# MxlPy's `LeastSquaresMinimizer` (@sec-fitting-mxlpy), work on the
# residual Jacobian rather than on $S_\chi^\top S_\chi$.
#
# When $B$ does not have full column rank, the least-squares solution
# is not unique: any null vector can be added. The *Moore–Penrose
# pseudo-inverse* [@penrose1955] picks the one of smallest norm,
#
# $$
# a = B^+ b , \qquad
# B^+ = \sum_{\varsigma_i > 0} \frac{1}{\varsigma_i} \, \psi_i
# \phi_i^\top ,
# $$ {#eq-pseudo-inverse}
#
# which inverts $B$ on the directions it can see and sets the
# null-space component to zero. In floating point, "$\varsigma_i > 0$"
# again needs a tolerance, the `rcond` or `rtol` argument of `lstsq` and
# `pinv`. Truncating small singular values this way is the simplest
# form of regularisation: it trades a little bias for not amplifying
# noise by $1 / \varsigma_i$. The pseudo-inverse of a singular Fisher
# information gives finite variances for the identifiable combinations
# and none for the non-identifiable ones; the coverage study of
# @sec-prediction-profile computes $\Sigma$ with `np.linalg.pinv` so
# that a refit near a rank-deficient $S_\chi$ doesn't break it.
# @eq-delta-eigen is the same idea written for one prediction.
#
# ## Summary
#
# - The book writes vectors as columns, uses no bold face, differentiates
#   in numerator layout (one row per output) with gradients as columns,
#   means the natural logarithm by $\log$, and lists all symbols in the
#   [notation table](../index.qmd#sec-notation) of the preface.
# - Null spaces carry structure: conservation laws, steady-state fluxes,
#   branch tangents, non-identifiable parameter combinations.
#   Numerically, rank is decided by singular values with a tolerance.
# - Linear systems are solved by factorisation, never by forming an
#   inverse; one factorisation serves many right-hand sides.
# - Eigenvalues decide stability and stiffness, and the matrix
#   exponential (computed by scaling and squaring) solves linear ODEs.
#   Symmetric matrices have real eigenvalues and orthonormal
#   eigenvectors.
# - Positive-definite matrices (Fisher information, Hessians at a
#   minimum, covariances) describe ellipsoids. Their Cholesky factor
#   samples, draws and parametrises them and gives stable log
#   determinants.
# - Determinant and trace summarise a matrix in one number, for
#   stability, design criteria and evidence; compute $\log \det$, not
#   $\det$.
# - The SVD gives rank, null space, norm and condition number. Least
#   squares should be solved from the matrix itself (QR or SVD), not
#   from the normal equations, whose condition number is squared; the
#   pseudo-inverse handles rank deficiency.
#
# **Further reading:** @strang2016 for a first course, @trefethen1997
# for numerical linear algebra, @golub2013 for the algorithms,
# @higham2002 for their accuracy, and @magnus2019 for matrix calculus.
