# mxl-theory

An online companion book on the theory behind [MxlPy](https://github.com/Computational-Biology-Aachen/MxlPy). The MxlPy docs show *how* to use each feature. This book explains *why* the methods work, what they assume, and how MxlPy's backends (scipy, Assimulo, Native, JAX) implement them.

**Status:** all chapters (1 to 18) and appendices (A to C) drafted. See [ROADMAP.md](ROADMAP.md) for the chapter plan.

**Tooling:** a [Quarto](https://quarto.org) book project.
- Chapters are percent-format `.py` files (`# %%` / `# %% [markdown]`), the same format mxl-blog uses.
- All code executes at build time (jax, torch, native solvers included), and readers see static results. `freeze: auto` re-executes only chapters whose source changed. `_freeze/` is not committed; CI keeps it in `actions/cache`, keyed by `uv.lock`, so a dependency bump re-runs every chapter.
- Output is HTML on GitHub Pages plus a PDF.
- In-browser cells (Pyodide / marimo islands) are optional, and only for numpy/scipy/sympy demos.
- Notation: the table in `index.qmd` (*Notation*) is the single source of truth. Every chapter must add the symbols it introduces to it, and reuse its symbols rather than inventing new ones.
- Fallback toolchain: Jupyter Book 2 (MyST). Ruled out: marimo (no book, citation or equation-numbering support) and MkDocs-Material (in maintenance mode, no book features).

Overlap with [practical-ode-integration](https://github.com/marvinvanaalst/practical-ode-integration) (integration methods, sensitivities) is deliberate: each book stands on its own.

## Building locally

```bash
export UV_PROJECT_ENVIRONMENT=$PWD/.venv   # keep this env separate from the shared 0-admin venv
uv sync
QUARTO_PYTHON=$PWD/.venv/bin/python quarto preview   # or: quarto render  (HTML + PDF into _book/)
```

Chapters live in `chapters/` as percent-format `.py` files. Quarto cell options use `#|` lines.

CI (`.github/workflows/book.yml`) runs on every PR and push. It checks formatting and lint with ruff, then renders the whole book (HTML + PDF), executing every chapter that changed since the cached `_freeze/` (all of them after a `uv.lock` change), so a failing cell fails the build. Pushes to `main` also deploy to GitHub Pages.
