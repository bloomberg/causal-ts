# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv-nbrun
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bloomberg/causal-ts/blob/main/examples/plotting_data.ipynb)

# %% [markdown]
# # Exploratory Data Plots
#
# Plots of the raw data before any discovery run: `corrplot` and `compute_association_matrix` (correlation and association matrices), `corr_table` (APA-style table) and `pairs_panel` (scatterplot matrix).
#
# Other visualization notebooks: [graph plotting](plotting.ipynb) · [interactive graphs](plotting_interactive.ipynb) · [evaluation & diagnostics](plotting_evaluation.ipynb) · [lags & lead-lag](plotting_lags.ipynb) · [exploratory data plots](plotting_data.ipynb).

# %% [markdown]
# ## `corrplot` — Correlation & Association Matrix
#
# Matrix visualization inspired by R's `corrplot` package. Supports 7 glyph methods, arbitrary pairwise metrics (Pearson, Spearman, dcor, custom callables), significance overlays, confidence intervals, hierarchical ordering, and upper/lower triangle splits.
#
# Two public functions:
# - **`corrplot(data, ...)`** — the main visualization, returns `(fig, ax, matrix)`
# - **`compute_association_matrix(data, metric)`** — computes pairwise associations separately
#

# %% active="ipynb"
# # Running in Google Colab? Install causal-ts from GitHub (about a minute); elsewhere this does nothing.
# import sys
# if "google.colab" in sys.modules:
#     %pip install -q "causalts @ https://github.com/bloomberg/causal-ts/archive/refs/heads/main.zip"

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from causalts.plotting import corrplot, compute_association_matrix

# Self-contained example data: a few correlated variables
rng = np.random.default_rng(0)
n = 300
z = rng.standard_normal(n)
df1 = pd.DataFrame({
    "A": z + 0.2 * rng.standard_normal(n),
    "B": 0.85 * z + 0.5 * rng.standard_normal(n),
    "C": -0.6 * z + 0.7 * rng.standard_normal(n),
    "D": rng.standard_normal(n),
    "E": rng.standard_normal(n),
})
df1["F"] = 0.7 * df1["D"] + 0.5 * rng.standard_normal(n)
corr = df1.corr()
corr.round(2)


# %% [markdown]
# ### All 7 Glyph Methods

# %%
methods = ['circle', 'square', 'ellipse', 'number', 'color', 'shade', 'pie']
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, method in zip(axes.flat, methods):
    corrplot(df1, metric='pearson', method=method, fig_ax=(fig, ax), colorbar=False, tl_cex=0.8)
    ax.set_title(method)
axes.flat[-1].set_visible(False)  # hide unused subplot
fig.suptitle('All 7 Glyph Methods', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Coefficient numbers: automatic size and colour
#
# Coefficient numbers (`method='number'` and the `add_coef` overlay) follow the look of `pairs_panel` (last section) by default:
#
# - the font size scales with |r|, so strong correlations stand out and weak ones shrink;
# - numbers on white are coloured by sign (blue positive, vermilion negative) in regular weight;
# - with `add_coef=True`, numbers centred on a glyph are black (white on a dark one); on circles, squares or pies, a number that would not fit inside a small glyph goes just below it, in its sign colour;
# - the `diag='hist'` histograms get black bar outlines.
#
# The default figure size for plots that show numbers is also about an inch per cell.

# %%
# Six variables with strong, weak, positive and negative correlations
rng = np.random.default_rng(1)
n = 300
z = rng.standard_normal((n, 2))
df_num = pd.DataFrame({
    "X1": z[:, 0] + 0.3 * rng.standard_normal(n),
    "X2": 0.8 * z[:, 0] + 0.6 * rng.standard_normal(n),
    "X3": -0.7 * z[:, 0] + 0.8 * rng.standard_normal(n),
    "X4": z[:, 1] + 0.5 * rng.standard_normal(n),
    "X5": -0.4 * z[:, 1] + rng.standard_normal(n),
    "X6": 0.15 * z[:, 0] + rng.standard_normal(n),
})

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
corrplot(df_num, method='number', fig_ax=(fig, axes[0]), colorbar=False,
         title="method='number'")
corrplot(df_num, method='circle', add_coef=True, fig_ax=(fig, axes[1]),
         colorbar=False, title="method='circle', add_coef=True")
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
# Old look: fixed 10 pt / 8 pt bold numbers, black overlays, no histogram outlines
corrplot(df_num, method='number', scale_numbers=False, fig_ax=(fig, axes[0]),
         colorbar=False, title='scale_numbers=False')
corrplot(df_num, method='circle', add_coef=True, scale_numbers=False,
         fig_ax=(fig, axes[1]), colorbar=False,
         title='add_coef=True, scale_numbers=False')
# Keep the scaled sizes but fix the overlay colour
corrplot(df_num, method='circle', add_coef=True, add_coef_col='black',
         fig_ax=(fig, axes[2]), colorbar=False,
         title="add_coef=True, add_coef_col='black'")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Upper / Lower Triangle Split
#
# Different glyph methods per triangle — the signature feature of R's corrplot.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='pearson', upper='ellipse', lower='number', fig_ax=(fig, axes[0]),
         tl_cex=0.8, title='ellipse / number')
corrplot(df1, metric='pearson', upper='circle', lower='shade', fig_ax=(fig, axes[1]),
         tl_cex=0.8, title='circle / shade')
corrplot(df1, metric='pearson', upper='pie', lower='color', fig_ax=(fig, axes[2]),
         tl_cex=0.8, title='pie / color')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Triangle Type & Hierarchical Ordering

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='pearson', type='full', fig_ax=(fig, axes[0]), tl_cex=0.8, title='type=full')
corrplot(df1, metric='pearson', type='upper', fig_ax=(fig, axes[1]), tl_cex=0.8, title='type=upper')
corrplot(df1, metric='pearson', type='lower', fig_ax=(fig, axes[2]), tl_cex=0.8, title='type=lower')
plt.tight_layout()
plt.show()


# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, ord_method in zip(axes, ['original', 'hclust', 'AOE', 'FPC']):
    kw = {'addrect': 2, 'rect_col': 'red'} if ord_method == 'hclust' else {}
    corrplot(corr, order=ord_method, method='ellipse',
             fig_ax=(fig, ax), colorbar=False, tl_cex=0.8, **kw)
    ax.set_title(f'order={ord_method}')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Significance Overlays
#
# Mark insignificant cells given a p-value matrix.

# %%
from scipy import stats

n_vars = len(df1.columns)
pval_matrix = np.zeros((n_vars, n_vars))
for i in range(n_vars):
    for j in range(n_vars):
        if i != j:
            _, p = stats.pearsonr(df1.iloc[:, i], df1.iloc[:, j])
            pval_matrix[i, j] = p

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='pch', pch='X', pch_cex=2,
         fig_ax=(fig, axes[0]), tl_cex=0.8, title="insig='pch' (X marks)")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='blank', method='number', tl_pos='lb', tl_srt=0,
         fig_ax=(fig, axes[1]), tl_cex=0.8, title="insig='blank', number")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='p-value', method='color', number_fmt='.2f',
         fig_ax=(fig, axes[2]), tl_cex=0.8, title="insig='p-value'")
corrplot(df1, metric='pearson', pvalues=pval_matrix,
         insig='label_sig', sig_level=[0.001, 0.01, 0.05],
         method='color', pch_cex=2.5,
         fig_ax=(fig, axes[3]), tl_cex=0.8, title="multi-level stars")
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Coefficients & Diagonal Options

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
corrplot(corr, method='color', add_coef=True, add_coef_col='white',
         number_cex=0.9, fig_ax=(fig, axes[0]), tl_cex=0.8, title='add_coef on color')
corrplot(corr, diag='names', fig_ax=(fig, axes[1]), tl_cex=0.8, title="diag='names'")
corrplot(corr, diag='values', fig_ax=(fig, axes[2]), tl_cex=0.8, title="diag='values'")
corrplot(df1, metric='pearson', diag='hist', fig_ax=(fig, axes[3]), tl_cex=0.8, title="diag='hist'")
plt.tight_layout()
plt.show()


# %% [markdown]
# ### Different Association Metrics

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
corrplot(df1, metric='spearman', fig_ax=(fig, axes[0]), tl_cex=0.8, title='Spearman')
corrplot(df1, metric='dcor', fig_ax=(fig, axes[1]), tl_cex=0.8, title='dcor (sequential)')
corrplot(df1, metric=lambda x, y: np.abs(np.corrcoef(x, y)[0, 1]),
         is_corr=False, fig_ax=(fig, axes[2]), tl_cex=0.8, title='|Pearson| (custom)')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### `compute_association_matrix` — Reusable Metric Computation
#
# Pre-compute once, plot many times with different visual settings.

# %%
dcor_mat = compute_association_matrix(df1, metric='dcor')
print(f'dcor matrix shape: {dcor_mat.shape}')
print(dcor_mat.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
corrplot(dcor_mat, is_corr=False, method='circle',
         fig_ax=(fig, axes[0]), tl_cex=0.8, title='dcor — circles')
corrplot(dcor_mat, is_corr=False, method='number',
         fig_ax=(fig, axes[1]), tl_cex=0.8, title='dcor — numbers')
plt.tight_layout()
plt.show()


# %% [markdown]
# ## `corr_table` — APA-Style Correlation Table
#
# Inspired by R's `apaTables::apa.cor.table`. Returns a `CorrTableResult` that
# prints nicely in a notebook (`_repr_html_`) or a terminal (`__repr__`):
# lower-triangle r values with significance stars, Mean/SD columns, and a
# footnote — each toggleable (`full_matrix=`, `show_n=`, `sig_stars=`, `show_ci=`).

# %%
from causalts.plotting import corr_table

corr_table(df1)

# %% [markdown]
# ## `pairs_panel` — Scatterplot Matrix
#
# Inspired by R's `psych::pairs.panels`. Diagonal shows a histogram (with a
# Gaussian KDE overlay) per variable, the lower triangle shows scatterplots
# with a linear fit line, and the upper triangle shows the pairwise
# correlation as text, sized/colored by `|r|` (colorblind-safe palette).

# %%
from causalts.plotting import pairs_panel

fig, axes, matrix = pairs_panel(df1)
plt.show()
