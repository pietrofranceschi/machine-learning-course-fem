# ML Course Demos — Design Spec

**Date:** 2026-06-11  
**Project:** machine_learning_course_fem  
**Audience:** Applied scientists with limited statistics background  

---

## Overview

A set of 13 standalone Quarto (`.qmd`) documents demonstrating introductory machine learning concepts through interactive plotly visualizations. The course is structured around fitting polynomial models to a noisy 1D sinusoidal dataset, building from a simple linear fit on Day 1 to cross-validation and transfer learning intuition on Day 2.

Each file is a self-contained HTML document — no server required, shareable as a single file.

---

## File Structure

```
machine_learning_course_fem/
├── R/
│   └── course_utils.R
├── 01_data_and_problem.qmd
├── 02_linear_fit.qmd
├── 03_cost_function.qmd
├── 04_grid_search.qmd
├── 05_gradient.qmd
├── 06_gradient_descent.qmd
├── 07_model_vs_reality.qmd
├── 08_polynomial_complexity.qmd
├── 09_cross_validation.qmd
├── 10_double_cv.qmd
├── 11_loss_functions.qmd
├── 12_small_samples.qmd
└── 13_zero_shot.qmd
```

Files are numbered so they sort in teaching order. Each `.qmd` opens with `source("R/course_utils.R")`.

---

## Shared Utilities: `R/course_utils.R`

Four responsibilities:

**1. Data generation**
```r
set.seed(42)
n <- 50
course_data <- tibble(
  x = runif(n, 0, 2 * pi),
  y = sin(x) + rnorm(n, 0, 0.3)
)
```

**2. Ground truth function**
```r
true_signal <- function(x) sin(x)
```

**3. Shared ggplot theme**
```r
theme_course <- function() {
  theme_minimal(base_size = 14) + theme(...)
}
```

**4. Colour constants**
```r
COL_DATA  <- "#2C3E50"   # data points
COL_FIT   <- "#E74C3C"   # model fit
COL_TRUTH <- "#27AE60"   # true signal
COL_ERROR <- "#F39C12"   # residuals / errors
```

No modeling functions go in this file — each demo owns its own fitting logic so the code in each `.qmd` is the narrative of that concept.

---

## Quarto Configuration

Every `.qmd` uses this YAML header:

```yaml
---
title: "Demo title"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---
```

- `embed-resources: true` — single portable HTML, no external dependencies
- `code-fold: true` — prose readable during lecture; code accessible to curious students
- No `toc` — each demo is short enough not to need one

---

## Plotly Approach

- Use `ggplotly()` for all standard 2D plots (converts ggplot objects directly, minimal API surface)
- Use raw `plot_ly()` only where needed: 3D surfaces (demo 03/04) and animations (demo 06)
- Animations in demo 06 use pre-computed plotly animation frames — no Shiny server, runs fully client-side

---

## Day 1 Demos

### 01 — Data and the Problem
**Concept:** Introduce the dataset and the challenge.  
**Visual:** Scatter of 50 noisy points with the true sinusoid overlaid.  
**Interactivity:** Hover to see exact x/y values; toggle true signal trace on/off.

### 02 — Linear Fit
**Concept:** The best straight line through noisy data (OLS).  
**Visual:** Fitted line with residuals shown as vertical segments.  
**Interactivity:** Toggle residuals trace on/off via plotly legend.

### 03 — Cost Function
**Concept:** MSE as a surface over the parameter space (slope × intercept).  
**Visual:** Rotatable 3D surface (`plot_ly` type="surface") with the minimum marked.  
**Interactivity:** Full 3D rotation; hover to read parameter values and MSE.

### 04 — Grid Search
**Concept:** Finding the minimum by evaluating a grid of candidate parameters.  
**Visual:** MSE surface as a heatmap with the evaluated grid points and the path to the minimum overlaid.  
**Interactivity:** Hover grid points to see slope, intercept, and cost value.

### 05 — Gradient
**Concept:** What a gradient is and what it tells you about a surface.  
**Visual:** MSE surface as a heatmap with gradient arrows drawn at a fixed set of pre-computed points covering different regions (steep, flat, near minimum).  
**Interactivity:** Hover arrows to read the gradient magnitude and direction at that point. Arrows are pre-computed — no Shiny needed.

### 06 — Gradient Descent
**Concept:** Using the gradient iteratively to reach the minimum; stochastic variant.  
**Visual:** Animated descent trace on the MSE surface + corresponding evolving line fit on the data.  
**Interactivity:** Play/pause animation; side-by-side GD vs SGD comparison panel.  
**Implementation note:** Animation frames are pre-computed as a list of intermediate (slope, intercept) values passed to plotly's `frame` aesthetic.

### 07 — Model vs Reality
**Concept:** The true process is never exactly recovered; extrapolation is dangerous.  
**Visual:** Best linear fit vs true sinusoid, with two pre-computed traces: one clipped to `[0, 2π]` and one extended to `[-π, 3π]`. Plotly buttons switch between views.  
**Interactivity:** "Training range only" / "Extrapolated" toggle buttons — both traces are pre-computed, no Shiny needed.

---

## Day 2 Demos

### 08 — Polynomial Complexity
**Concept:** Increasing model complexity to better fit the sinusoidal shape.  
**Visual:** Polynomial fits for degree 1, 3, 5, 9, 15 pre-computed on the same data.  
**Interactivity:** Plotly buttons (one per degree) show/hide the corresponding fit trace — all fits pre-computed, no Shiny needed.

### 09 — Cross-Validation and Overfitting
**Concept:** Train/validation split; the bias-variance tradeoff curve.  
**Visual:** Degree vs. train error and validation error on the same axes (the classic U-shaped val curve).  
**Interactivity:** Hover the error curve to see the fitted polynomial at each degree.

### 10 — Double Cross-Validation
**Concept:** Why a single CV round gives an optimistic performance estimate.  
**Visual:** Outer/inner CV loop schematic + side-by-side comparison of single-CV vs double-CV error estimates across multiple splits.  
**Interactivity:** Toggle between single and double CV estimates to see the optimism gap.

### 11 — Loss Functions
**Concept:** Different objectives require different cost functions.  
**Visual:** Three panels — MSE (regression), log-loss (binary classification), cross-entropy (multiclass) — each with a small synthetic 1D example.  
**Interactivity:** Hover individual points to see their contribution to the total loss.

### 12 — Small Samples
**Concept:** Model variance increases dramatically with fewer observations.  
**Visual:** Polynomial fits for n = 5, 10, 20, 50 pre-computed (each a subsample of `course_data` or a fresh draw with the same seed offset).  
**Interactivity:** Plotly animation slider steps through the four sample sizes — pre-computed frames, no Shiny needed.

### 13 — Zero-Shot Models
**Concept:** Pretrained models as an alternative when labeled data is scarce.  
**Visual:** Conceptual annotated diagram — pretrained model as a black box, zero-shot vs fine-tuning paths.  
**Interactivity:** Static plotly diagram with annotated arrows and hover labels; no fitting code.

---

## R Package Dependencies

| Package | Purpose |
|---------|---------|
| `tidyverse` | Data manipulation and ggplot2 |
| `plotly` | Interactive plots and 3D surfaces |
| `quarto` | Document rendering |

Polynomial fitting uses base R `lm()` with `poly()`. No ML framework needed for the core demos. Demo 13 is conceptual only — no model inference code.

---

## Out of Scope

- A Quarto book or website wrapper (individual files only)
- Shiny interactivity (plotly client-side only)
- Mathematical derivations or LaTeX equations
- Model deployment or production code
