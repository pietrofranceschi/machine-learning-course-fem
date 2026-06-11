# ML Course Demos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build 13 standalone interactive Quarto demos for a 2-day introductory ML course centered on polynomial fitting to noisy sinusoidal data.

**Architecture:** A shared `R/course_utils.R` provides the fixed dataset, ground truth function, ggplot theme, and colour palette. Each numbered `.qmd` sources this file and is otherwise self-contained. All interactivity uses plotly client-side (no Shiny); animations use pre-computed frames via ggplotly's `frame` aesthetic or plotly buttons.

**Tech Stack:** R, Quarto, tidyverse (ggplot2, dplyr, purrr, tibble), plotly, testthat

---

## File Map

| File | Responsibility |
|------|---------------|
| `R/course_utils.R` | Shared dataset, true_signal(), theme_course(), COL_* constants |
| `tests/testthat/test-course_utils.R` | testthat tests for course_utils.R |
| `tests/testthat.R` | Test runner |
| `.gitignore` | Ignore R/Quarto build artefacts |
| `01_data_and_problem.qmd` | Scatter + true sinusoid |
| `02_linear_fit.qmd` | OLS line + residuals |
| `03_cost_function.qmd` | 3D MSE surface |
| `04_grid_search.qmd` | MSE heatmap + grid points |
| `05_gradient.qmd` | Heatmap + pre-computed gradient arrows |
| `06_gradient_descent.qmd` | Animated GD + SGD |
| `07_model_vs_reality.qmd` | Extrapolation toggle |
| `08_polynomial_complexity.qmd` | Degree buttons |
| `09_cross_validation.qmd` | Bias-variance error curve |
| `10_double_cv.qmd` | Single vs double CV comparison |
| `11_loss_functions.qmd` | Three-panel loss tour |
| `12_small_samples.qmd` | Sample-size animation |
| `13_zero_shot.qmd` | Conceptual annotated diagram |

---

## Task 0: Project setup

**Files:**
- Create: `.gitignore`
- Create: `tests/testthat.R`

- [ ] **Step 1: Create `.gitignore`**

```
.Rhistory
.RData
.Rproj.user/
*_files/
*_cache/
.quarto/
```

- [ ] **Step 2: Create the test runner**

Create `tests/testthat.R`:

```r
library(testthat)
test_file("tests/testthat/test-course_utils.R")
```

- [ ] **Step 3: Create the test directory**

```bash
mkdir -p tests/testthat
```

- [ ] **Step 4: Commit**

```bash
git add .gitignore tests/testthat.R tests/testthat/
git commit -m "chore: project scaffold and test runner"
```

---

## Task 1: Shared utilities

**Files:**
- Create: `R/course_utils.R`
- Create: `tests/testthat/test-course_utils.R`

- [ ] **Step 1: Write the failing tests**

Create `tests/testthat/test-course_utils.R`:

```r
library(testthat)
library(tibble)

source("R/course_utils.R")

test_that("course_data has 50 rows with x and y columns", {
  expect_equal(nrow(course_data), 50)
  expect_named(course_data, c("x", "y"))
})

test_that("x values are within [0, 2*pi]", {
  expect_true(all(course_data$x >= 0))
  expect_true(all(course_data$x <= 2 * pi))
})

test_that("course_data is reproducible across source() calls", {
  y_first <- course_data$y
  rm(course_data)
  source("R/course_utils.R")
  expect_equal(course_data$y, y_first)
})

test_that("true_signal returns sin(x)", {
  expect_equal(true_signal(0), 0, tolerance = 1e-10)
  expect_equal(true_signal(pi / 2), 1, tolerance = 1e-10)
  expect_equal(true_signal(pi), 0, tolerance = 1e-10)
})

test_that("COL_* constants are valid hex colours", {
  for (col in c(COL_DATA, COL_FIT, COL_TRUTH, COL_ERROR)) {
    expect_match(col, "^#[0-9A-Fa-f]{6}$")
  }
})

test_that("theme_course() returns a ggplot theme object", {
  library(ggplot2)
  expect_s3_class(theme_course(), "theme")
})
```

- [ ] **Step 2: Run tests — expect failure (source target does not exist yet)**

```bash
Rscript tests/testthat.R
```

Expected: errors about `R/course_utils.R` not found.

- [ ] **Step 3: Create `R/course_utils.R`**

```r
library(tidyverse)
library(plotly)

set.seed(42)
n <- 50
course_data <- tibble(
  x = runif(n, 0, 2 * pi),
  y = sin(x) + rnorm(n, 0, 0.3)
)

true_signal <- function(x) sin(x)

theme_course <- function() {
  theme_minimal(base_size = 14) +
    theme(
      panel.grid.minor  = element_blank(),
      plot.title        = element_text(face = "bold", size = 15),
      legend.position   = "bottom",
      legend.title      = element_blank()
    )
}

COL_DATA  <- "#2C3E50"
COL_FIT   <- "#E74C3C"
COL_TRUTH <- "#27AE60"
COL_ERROR <- "#F39C12"
```

- [ ] **Step 4: Run tests — expect all pass**

```bash
Rscript tests/testthat.R
```

Expected: `[ FAIL 0 | WARN 0 | SKIP 0 | PASS 6 ]`

- [ ] **Step 5: Commit**

```bash
git add R/course_utils.R tests/testthat/test-course_utils.R tests/testthat.R
git commit -m "feat: shared course utilities with tests"
```

---

## Task 2: Demo 01 — Data and the Problem

**Files:**
- Create: `01_data_and_problem.qmd`

- [ ] **Step 1: Create scaffold and verify it renders**

Create `01_data_and_problem.qmd`:

```qmd
---
title: "01 — The Data and the Challenge"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```
```

```bash
quarto render 01_data_and_problem.qmd --quiet && echo "OK"
```

Expected: `OK` and an HTML file created.

- [ ] **Step 2: Add content**

Replace the file with:

```qmd
---
title: "01 — The Data and the Challenge"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

We observe 50 measurements from an unknown process. Each observation carries noise.
Our goal: find a model that captures the underlying pattern — without knowing what that pattern is.

The green curve is the **true signal** (what generated the data). In a real problem, we never see this.

```{r}
truth_df <- tibble(
  x = seq(0, 2 * pi, length.out = 300),
  y = true_signal(x)
)

p <- ggplot() +
  geom_line(
    data = truth_df,
    aes(x = x, y = y, colour = "True signal"),
    linewidth = 1
  ) +
  geom_point(
    data = course_data,
    aes(x = x, y = y, colour = "Observations"),
    size = 2
  ) +
  scale_colour_manual(
    values = c("True signal" = COL_TRUTH, "Observations" = COL_DATA)
  ) +
  theme_course() +
  labs(x = "x", y = "y", title = "50 noisy observations from a sinusoidal process")

ggplotly(p)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 01_data_and_problem.qmd --quiet && echo "OK"
```

Expected: `OK`. Open the HTML and confirm scatter + green line + hover labels.

- [ ] **Step 4: Commit**

```bash
git add 01_data_and_problem.qmd
git commit -m "feat: demo 01 - data and the problem"
```

---

## Task 3: Demo 02 — Linear Fit

**Files:**
- Create: `02_linear_fit.qmd`

- [ ] **Step 1: Create and render scaffold (same YAML as Task 2, title updated)**

```bash
quarto render 02_linear_fit.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "02 — The Best Straight Line"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

The simplest model: a straight line. We find the line that **minimises the sum of squared residuals** — the vertical distances between the line and each observation.

Toggle the **Residuals** trace in the legend to show or hide the error segments.

```{r}
fit    <- lm(y ~ x, data = course_data)
fit_df <- course_data |>
  mutate(y_hat = predict(fit))

p <- ggplot(fit_df, aes(x = x)) +
  geom_segment(
    aes(xend = x, y = y, yend = y_hat, colour = "Residuals"),
    alpha = 0.6, linewidth = 0.5
  ) +
  geom_line(
    aes(y = y_hat, colour = "Fitted line"),
    linewidth = 1
  ) +
  geom_point(
    aes(y = y, colour = "Observations"),
    size = 2
  ) +
  scale_colour_manual(values = c(
    "Observations" = COL_DATA,
    "Fitted line"  = COL_FIT,
    "Residuals"    = COL_ERROR
  )) +
  theme_course() +
  labs(x = "x", y = "y", title = "Ordinary least squares linear fit")

ggplotly(p)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 02_linear_fit.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm residual segments are toggleable via legend.

- [ ] **Step 4: Commit**

```bash
git add 02_linear_fit.qmd
git commit -m "feat: demo 02 - OLS linear fit with residuals"
```

---

## Task 4: Demo 03 — Cost Function

**Files:**
- Create: `03_cost_function.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 03_cost_function.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "03 — The Cost Function"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

For a line `y = a + b·x`, the **mean squared error (MSE)** measures how badly any (a, b) pair fits the data.
Visualising MSE over all possible values of a (intercept) and b (slope) creates a **cost surface**.
The minimum of this surface is the best linear fit. Rotate the plot to see the bowl shape.

```{r}
mse_at <- function(intercept, slope) {
  y_hat <- intercept + slope * course_data$x
  mean((course_data$y - y_hat)^2)
}

n_grid   <- 60
slopes     <- seq(-1.5,  1.5, length.out = n_grid)
intercepts <- seq(-0.5,  2.5, length.out = n_grid)

# z[i, j] = MSE at intercepts[i], slopes[j]  (plotly: rows=y, cols=x)
z_mat <- outer(intercepts, slopes, Vectorize(mse_at))

plot_ly(
  x = ~slopes,
  y = ~intercepts,
  z = ~z_mat,
  type = "surface",
  colorscale = "Viridis",
  showscale = TRUE
) |>
  layout(
    title = "MSE surface over slope × intercept",
    scene = list(
      xaxis = list(title = "Slope (b)"),
      yaxis = list(title = "Intercept (a)"),
      zaxis = list(title = "MSE")
    )
  )
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 03_cost_function.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm 3D rotatable bowl surface.

- [ ] **Step 4: Commit**

```bash
git add 03_cost_function.qmd
git commit -m "feat: demo 03 - MSE cost function 3D surface"
```

---

## Task 5: Demo 04 — Grid Search

**Files:**
- Create: `04_grid_search.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 04_grid_search.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "04 — Grid Search"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

**Grid search** evaluates the cost function on a regular grid of parameter values.
Each dot is one candidate (a, b) pair. Hover over a dot to see its MSE.
The red star marks the grid point with the lowest MSE.

```{r}
mse_at <- function(intercept, slope) {
  y_hat <- intercept + slope * course_data$x
  mean((course_data$y - y_hat)^2)
}

n_grid     <- 25
slopes     <- seq(-1.5,  1.5, length.out = n_grid)
intercepts <- seq(-0.5,  2.5, length.out = n_grid)

grid_df <- expand.grid(intercept = intercepts, slope = slopes) |>
  as_tibble() |>
  mutate(mse = map2_dbl(intercept, slope, mse_at))

best <- grid_df |> slice_min(mse, n = 1)

# MSE heatmap as background
z_mat <- matrix(grid_df$mse, nrow = n_grid, ncol = n_grid)

p_heat <- plot_ly(
  x = ~slopes, y = ~intercepts, z = ~z_mat,
  type = "heatmap", colorscale = "Viridis",
  showscale = TRUE, name = "MSE"
)

# Grid evaluation points
p_grid <- p_heat |>
  add_trace(
    data = grid_df,
    x = ~slope, y = ~intercept,
    type = "scatter", mode = "markers",
    marker = list(color = "white", size = 4, opacity = 0.6),
    text  = ~paste0("a=", round(intercept, 2),
                    " b=", round(slope, 2),
                    " MSE=", round(mse, 3)),
    hoverinfo = "text",
    name = "Grid points"
  ) |>
  add_trace(
    data = best,
    x = ~slope, y = ~intercept,
    type = "scatter", mode = "markers",
    marker = list(color = "red", size = 12, symbol = "star"),
    text  = ~paste0("Best: a=", round(intercept, 2),
                    " b=", round(slope, 2),
                    " MSE=", round(mse, 3)),
    hoverinfo = "text",
    name = "Best grid point"
  ) |>
  layout(
    title  = "Grid search on the MSE landscape",
    xaxis  = list(title = "Slope (b)"),
    yaxis  = list(title = "Intercept (a)")
  )

p_grid
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 04_grid_search.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm heatmap with white grid dots and red star minimum.

- [ ] **Step 4: Commit**

```bash
git add 04_grid_search.qmd
git commit -m "feat: demo 04 - grid search on MSE landscape"
```

---

## Task 6: Demo 05 — Gradient

**Files:**
- Create: `05_gradient.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 05_gradient.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

The gradient of MSE at (a, b):
- ∂MSE/∂a = 2 · mean(a + b·x − y)
- ∂MSE/∂b = 2 · mean(x · (a + b·x − y))

```qmd
---
title: "05 — The Gradient"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

The **gradient** at any point on the cost surface is an arrow pointing in the direction of steepest ascent.
To minimise the cost, we move in the **opposite** direction.

The arrows below are drawn at a fixed set of pre-computed points covering flat, steep, and near-minimum regions.
Hover an arrow to read the gradient magnitude.

```{r}
mse_at <- function(intercept, slope) {
  y_hat <- intercept + slope * course_data$x
  mean((course_data$y - y_hat)^2)
}

grad_at <- function(intercept, slope) {
  residuals <- intercept + slope * course_data$x - course_data$y
  list(
    da  = 2 * mean(residuals),
    db  = 2 * mean(course_data$x * residuals)
  )
}

# MSE heatmap background
n_grid     <- 60
slopes     <- seq(-1.5,  1.5, length.out = n_grid)
intercepts <- seq(-0.5,  2.5, length.out = n_grid)
z_mat      <- outer(intercepts, slopes, Vectorize(mse_at))

# Sample points spread across the surface
arrow_pts <- expand.grid(
  intercept = seq(0, 2, by = 0.5),
  slope     = seq(-1, 1, by = 0.5)
) |> as_tibble()

scale <- 0.08   # visual arrow length scaling

arrow_pts <- arrow_pts |>
  mutate(
    g      = map2(intercept, slope, grad_at),
    da     = map_dbl(g, "da"),
    db     = map_dbl(g, "db"),
    mag    = sqrt(da^2 + db^2),
    a_end  = intercept - scale * da,
    b_end  = slope     - scale * db
  )

# Build heatmap
fig <- plot_ly(
  x = ~slopes, y = ~intercepts, z = ~z_mat,
  type = "heatmap", colorscale = "Viridis", showscale = TRUE, name = "MSE"
)

# Add one arrow per row as a line segment
for (i in seq_len(nrow(arrow_pts))) {
  row <- arrow_pts[i, ]
  fig <- fig |> add_trace(
    x         = c(row$slope, row$b_end),
    y         = c(row$intercept, row$a_end),
    type      = "scatter", mode = "lines",
    line      = list(color = "white", width = 2),
    text      = paste0("∇MSE magnitude = ", round(row$mag, 3)),
    hoverinfo = "text",
    showlegend = FALSE
  )
}

fig |> layout(
  title = "Gradient arrows on the MSE surface (point towards steepest ascent)",
  xaxis = list(title = "Slope (b)"),
  yaxis = list(title = "Intercept (a)")
)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 05_gradient.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm heatmap with white arrows pointing away from minimum.

- [ ] **Step 4: Commit**

```bash
git add 05_gradient.qmd
git commit -m "feat: demo 05 - gradient arrows on MSE surface"
```

---

## Task 7: Demo 06 — Gradient Descent

**Files:**
- Create: `06_gradient_descent.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 06_gradient_descent.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "06 — Gradient Descent"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

**Gradient descent** iteratively updates the parameters by subtracting a small fraction (the *learning rate*) of the gradient.
Press Play to watch the fitted line home in on the optimum.
The right panel shows the same descent path on the cost surface.

```{r}
# --- Gradient descent implementation ---
run_gd <- function(lr, n_iter, start_a = 1.5, start_b = -1.0) {
  a <- start_a; b <- start_b
  history <- vector("list", n_iter)
  for (i in seq_len(n_iter)) {
    res        <- a + b * course_data$x - course_data$y
    a          <- a - lr * 2 * mean(res)
    b          <- b - lr * 2 * mean(course_data$x * res)
    history[[i]] <- tibble(iter = i, a = a, b = b,
                           mse = mean((course_data$y - a - b * course_data$x)^2))
  }
  bind_rows(history)
}

gd  <- run_gd(lr = 0.05, n_iter = 80)

# --- SGD ---
run_sgd <- function(lr, n_iter, start_a = 1.5, start_b = -1.0) {
  a <- start_a; b <- start_b
  history <- vector("list", n_iter)
  set.seed(7)
  for (i in seq_len(n_iter)) {
    idx  <- sample(nrow(course_data), 1)
    xi   <- course_data$x[idx]; yi <- course_data$y[idx]
    res  <- a + b * xi - yi
    a    <- a - lr * 2 * res
    b    <- b - lr * 2 * xi * res
    history[[i]] <- tibble(iter = i, a = a, b = b,
                           mse = mean((course_data$y - a - b * course_data$x)^2))
  }
  bind_rows(history)
}

sgd <- run_sgd(lr = 0.05, n_iter = 80)

# --- Build animated fit plot (GD) ---
x_seq   <- seq(0, 2 * pi, length.out = 200)

fit_frames <- map_dfr(seq_len(nrow(gd)), function(i) {
  tibble(x = x_seq, y = gd$a[i] + gd$b[i] * x_seq,
         frame = i, type = "GD")
})

p_fit <- ggplot() +
  geom_point(data = course_data, aes(x = x, y = y),
             colour = COL_DATA, size = 2) +
  geom_line(data = fit_frames,
            aes(x = x, y = y, frame = frame),
            colour = COL_FIT, linewidth = 1) +
  theme_course() +
  labs(title = "Gradient descent — fitted line", x = "x", y = "y")

ggplotly(p_fit) |>
  animation_opts(frame = 80, redraw = FALSE) |>
  animation_slider(currentvalue = list(prefix = "Iteration "))
```

```{r}
# --- Descent path on MSE heatmap ---
mse_at <- function(intercept, slope) {
  y_hat <- intercept + slope * course_data$x
  mean((course_data$y - y_hat)^2)
}

n_grid     <- 60
slopes_g   <- seq(-1.5, 1.5,  length.out = n_grid)
ints_g     <- seq(-0.5, 2.5,  length.out = n_grid)
z_mat      <- outer(ints_g, slopes_g, Vectorize(mse_at))

fig_path <- plot_ly(x = ~slopes_g, y = ~ints_g, z = ~z_mat,
                    type = "heatmap", colorscale = "Viridis",
                    showscale = FALSE, name = "MSE") |>
  add_trace(data = gd, x = ~b, y = ~a,
            type = "scatter", mode = "lines+markers",
            line   = list(color = COL_FIT,   width = 2),
            marker = list(color = "white",   size  = 4),
            name = "GD path") |>
  add_trace(data = sgd, x = ~b, y = ~a,
            type = "scatter", mode = "lines+markers",
            line   = list(color = COL_ERROR, width = 2, dash = "dot"),
            marker = list(color = "white",   size  = 4),
            name = "SGD path") |>
  layout(title = "Descent paths on the cost surface",
         xaxis = list(title = "Slope (b)"),
         yaxis = list(title = "Intercept (a)"))

fig_path
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 06_gradient_descent.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm animated line fit with Play button, and separate path plot showing GD vs SGD trajectories.

- [ ] **Step 4: Commit**

```bash
git add 06_gradient_descent.qmd
git commit -m "feat: demo 06 - gradient descent and SGD animation"
```

---

## Task 8: Demo 07 — Model vs Reality

**Files:**
- Create: `07_model_vs_reality.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 07_model_vs_reality.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "07 — Model vs Reality"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

The best linear fit looks reasonable **within** the training range.
But extrapolate beyond it and the model diverges badly from the true signal.

Use the buttons to toggle between the training range and extrapolated view.

```{r}
fit        <- lm(y ~ x, data = course_data)

x_train    <- seq(0,     2 * pi, length.out = 300)
x_extrap   <- seq(-pi,   3 * pi, length.out = 500)

truth_train  <- tibble(x = x_train,  y = true_signal(x_train))
truth_extrap <- tibble(x = x_extrap, y = true_signal(x_extrap))
fit_train    <- tibble(x = x_train,  y = predict(fit, newdata = tibble(x = x_train)))
fit_extrap   <- tibble(x = x_extrap, y = predict(fit, newdata = tibble(x = x_extrap)))

fig <- plot_ly() |>
  # --- Training-range traces (visible by default) ---
  add_trace(data = course_data, x = ~x, y = ~y,
            type = "scatter", mode = "markers",
            marker = list(color = COL_DATA),
            name = "Observations", visible = TRUE) |>
  add_trace(data = truth_train, x = ~x, y = ~y,
            type = "scatter", mode = "lines",
            line = list(color = COL_TRUTH, width = 2),
            name = "True signal", visible = TRUE) |>
  add_trace(data = fit_train, x = ~x, y = ~y,
            type = "scatter", mode = "lines",
            line = list(color = COL_FIT, width = 2, dash = "dash"),
            name = "Linear fit", visible = TRUE) |>
  # --- Extrapolated traces (hidden by default) ---
  add_trace(data = course_data, x = ~x, y = ~y,
            type = "scatter", mode = "markers",
            marker = list(color = COL_DATA),
            name = "Observations", visible = FALSE, showlegend = FALSE) |>
  add_trace(data = truth_extrap, x = ~x, y = ~y,
            type = "scatter", mode = "lines",
            line = list(color = COL_TRUTH, width = 2),
            name = "True signal (extrapolated)", visible = FALSE) |>
  add_trace(data = fit_extrap, x = ~x, y = ~y,
            type = "scatter", mode = "lines",
            line = list(color = COL_FIT, width = 2, dash = "dash"),
            name = "Linear fit (extrapolated)", visible = FALSE) |>
  layout(
    title = "Does the model capture reality?",
    xaxis = list(title = "x"),
    yaxis = list(title = "y"),
    updatemenus = list(list(
      type = "buttons", direction = "right",
      x = 0.5, xanchor = "center", y = 1.12,
      buttons = list(
        list(label = "Training range only",
             method = "update",
             args = list(list(visible = c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE)))),
        list(label = "Extrapolated",
             method = "update",
             args = list(list(visible = c(FALSE, FALSE, FALSE, TRUE, TRUE, TRUE))))
      )
    ))
  )

fig
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 07_model_vs_reality.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm two button states toggle between training and extrapolation views.

- [ ] **Step 4: Commit**

```bash
git add 07_model_vs_reality.qmd
git commit -m "feat: demo 07 - model vs reality with extrapolation toggle"
```

---

## Task 9: Demo 08 — Polynomial Complexity

**Files:**
- Create: `08_polynomial_complexity.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 08_polynomial_complexity.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "08 — Polynomial Complexity"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

Increasing the **degree** of the polynomial lets us fit more complex shapes.
Use the buttons to see how each degree fits the sinusoidal data.

```{r}
degrees  <- c(1, 3, 5, 9, 15)
x_seq    <- seq(0, 2 * pi, length.out = 300)

fits <- map(degrees, function(d) {
  m     <- lm(y ~ poly(x, d, raw = TRUE), data = course_data)
  y_hat <- predict(m, newdata = tibble(x = x_seq))
  tibble(x = x_seq, y = y_hat, degree = d)
}) |> bind_rows()

# Build figure: one trace per degree, only degree-1 visible initially
fig <- plot_ly()

fig <- add_trace(fig,
  data = course_data, x = ~x, y = ~y,
  type = "scatter", mode = "markers",
  marker = list(color = COL_DATA, size = 5),
  name = "Observations"
)

for (i in seq_along(degrees)) {
  d   <- degrees[i]
  dat <- fits |> filter(degree == d)
  fig <- add_trace(fig,
    data = dat, x = ~x, y = ~y,
    type = "scatter", mode = "lines",
    line = list(color = COL_FIT, width = 2),
    name = paste0("Degree ", d),
    visible = (i == 1)
  )
}

# One button per degree: show observations + that degree's fit
n_traces  <- 1 + length(degrees)   # 1 data + n degree traces

buttons <- map(seq_along(degrees), function(i) {
  vis <- c(TRUE, rep(FALSE, length(degrees)))
  vis[i + 1] <- TRUE
  list(
    label  = paste0("Degree ", degrees[i]),
    method = "update",
    args   = list(list(visible = as.list(vis)))
  )
})

fig |> layout(
  title = "How polynomial degree changes the fit",
  xaxis = list(title = "x"),
  yaxis = list(title = "y"),
  updatemenus = list(list(
    type      = "buttons",
    direction = "right",
    x = 0.5, xanchor = "center", y = 1.12,
    buttons = buttons
  ))
)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 08_polynomial_complexity.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm buttons cycle through five polynomial fits.

- [ ] **Step 4: Commit**

```bash
git add 08_polynomial_complexity.qmd
git commit -m "feat: demo 08 - polynomial complexity with degree buttons"
```

---

## Task 10: Demo 09 — Cross-Validation

**Files:**
- Create: `09_cross_validation.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 09_cross_validation.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "09 — Cross-Validation and Overfitting"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

We split the data into a **training set** (80%) and a **validation set** (20%).
For each polynomial degree, we fit on the training set and measure error on both sets.

- The **training error** always decreases as degree grows.
- The **validation error** first drops, then rises — this rise is **overfitting**.

Hover the curves to read the exact errors.

```{r}
set.seed(99)
n_train <- floor(0.8 * nrow(course_data))
idx     <- sample(nrow(course_data), n_train)
train   <- course_data[idx, ]
val     <- course_data[-idx, ]

degrees <- 1:12

errors <- map_dfr(degrees, function(d) {
  m         <- lm(y ~ poly(x, d, raw = TRUE), data = train)
  train_mse <- mean((train$y - predict(m))^2)
  val_mse   <- mean((val$y   - predict(m, newdata = val))^2)
  tibble(degree = d, train = train_mse, validation = val_mse)
})

errors_long <- errors |>
  pivot_longer(c(train, validation), names_to = "set", values_to = "mse")

p <- ggplot(errors_long, aes(x = degree, y = mse, colour = set)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  scale_colour_manual(values = c(train = COL_FIT, validation = COL_DATA)) +
  scale_x_continuous(breaks = degrees) +
  theme_course() +
  labs(title = "Bias–variance tradeoff",
       x = "Polynomial degree", y = "MSE", colour = NULL)

ggplotly(p)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 09_cross_validation.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm two error curves with validation MSE showing a U-shape.

- [ ] **Step 4: Commit**

```bash
git add 09_cross_validation.qmd
git commit -m "feat: demo 09 - cross-validation and overfitting curve"
```

---

## Task 11: Demo 10 — Double Cross-Validation

**Files:**
- Create: `10_double_cv.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 10_double_cv.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "10 — Double Cross-Validation"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

**Single CV**: pick the best degree on the full dataset, then report its CV error.
Problem: the degree was chosen to minimise that same error → the reported error is optimistic.

**Double CV** (nested CV): an **outer** loop measures true generalisation error;
an **inner** loop selects the best degree on the outer-training data only.

The chart compares the performance estimates from 20 random 80/20 splits.
The double-CV estimate is consistently higher (more honest).

```{r}
set.seed(42)
n_reps   <- 20
degrees  <- 1:10

single_errors <- double_errors <- numeric(n_reps)

for (r in seq_len(n_reps)) {
  idx     <- sample(nrow(course_data), floor(0.8 * nrow(course_data)))
  outer_train <- course_data[idx,  ]
  outer_val   <- course_data[-idx, ]

  # --- Single CV: pick best degree on outer_train using its own 5-fold CV ---
  folds    <- sample(rep(1:5, length.out = nrow(outer_train)))
  cv_mse   <- map_dbl(degrees, function(d) {
    mean(map_dbl(1:5, function(k) {
      tr <- outer_train[folds != k, ]
      vl <- outer_train[folds == k, ]
      m  <- lm(y ~ poly(x, d, raw = TRUE), data = tr)
      mean((vl$y - predict(m, newdata = vl))^2)
    }))
  })
  best_d_single <- degrees[which.min(cv_mse)]
  m_single      <- lm(y ~ poly(x, best_d_single, raw = TRUE), data = outer_train)
  # Optimistic: report the CV error of the selected degree on outer_train
  single_errors[r] <- min(cv_mse)

  # --- Double CV: evaluate selected model on held-out outer_val ---
  double_errors[r] <- mean((outer_val$y - predict(m_single, newdata = outer_val))^2)
}

comp_df <- tibble(
  rep    = rep(seq_len(n_reps), 2),
  error  = c(single_errors, double_errors),
  method = rep(c("Single CV (optimistic)", "Double CV (honest)"), each = n_reps)
)

p <- ggplot(comp_df, aes(x = rep, y = error, colour = method)) +
  geom_line(linewidth = 0.8, alpha = 0.7) +
  geom_point(size = 2.5) +
  scale_colour_manual(values = c(
    "Single CV (optimistic)" = COL_FIT,
    "Double CV (honest)"     = COL_DATA
  )) +
  theme_course() +
  labs(title = "Single CV vs double CV error estimates across 20 splits",
       x = "Repetition", y = "MSE estimate", colour = NULL)

ggplotly(p)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 10_double_cv.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm two lines where double CV is consistently above single CV.

- [ ] **Step 4: Commit**

```bash
git add 10_double_cv.qmd
git commit -m "feat: demo 10 - double cross-validation vs single CV"
```

---

## Task 12: Demo 11 — Loss Functions

**Files:**
- Create: `11_loss_functions.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 11_loss_functions.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "11 — Different Objectives, Different Losses"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

The cost function encodes **what we care about**. Three common cases:

1. **Regression** → mean squared error (MSE)
2. **Binary classification** → log-loss (binary cross-entropy)
3. **Multiclass classification** → cross-entropy

Each panel shows how individual observations contribute to the total loss.
Hover a point to see its contribution.

```{r}
# --- Panel 1: MSE ---
reg_df <- course_data |>
  mutate(
    y_hat  = predict(lm(y ~ x, data = course_data)),
    loss   = (y - y_hat)^2,
    label  = paste0("MSE contribution: ", round(loss, 3))
  )

p_mse <- ggplot(reg_df, aes(x = x, y = y, text = label)) +
  geom_segment(aes(xend = x, yend = y_hat), colour = COL_ERROR, alpha = 0.5) +
  geom_line(aes(y = y_hat), colour = COL_FIT,  linewidth = 1) +
  geom_point(colour = COL_DATA, size = 2.5) +
  theme_course() +
  labs(title = "Regression: MSE", x = "x", y = "y")

# --- Panel 2: Binary log-loss ---
set.seed(5)
bin_df <- tibble(
  x     = runif(60, 0, 1),
  label = as.integer(x + rnorm(60, 0, 0.3) > 0.5)
) |>
  mutate(
    p_hat = plogis(4 * x - 2),
    loss  = -(label * log(p_hat + 1e-8) + (1 - label) * log(1 - p_hat + 1e-8)),
    text  = paste0("Log-loss: ", round(loss, 3))
  )

p_logloss <- ggplot(bin_df, aes(x = x, y = p_hat, text = text)) +
  geom_line(colour = COL_FIT, linewidth = 1) +
  geom_point(aes(y = label, colour = factor(label)), size = 2.5, show.legend = FALSE) +
  scale_colour_manual(values = c("0" = COL_DATA, "1" = COL_TRUTH)) +
  theme_course() +
  labs(title = "Binary classification: log-loss", x = "x", y = "P(class=1)")

# --- Panel 3: Cross-entropy (3 classes) ---
set.seed(8)
mc_df <- tibble(
  x     = runif(60, 0, 1),
  class = sample(0:2, 60, replace = TRUE)
) |>
  mutate(
    p0   = pmax(pmin(0.8 - 0.5 * x + rnorm(n(), 0, 0.1), 0.98), 0.02),
    p1   = pmax(pmin(0.5 * x     + rnorm(n(), 0, 0.1), 0.98), 0.02),
    p2   = 1 - p0 - p1,
    p2   = pmax(p2, 0.02),
    loss = case_when(
      class == 0 ~ -log(p0),
      class == 1 ~ -log(p1),
      TRUE       ~ -log(p2)
    ),
    text = paste0("CE loss: ", round(loss, 3))
  )

p_ce <- ggplot(mc_df, aes(x = x, y = loss, colour = factor(class), text = text)) +
  geom_point(size = 2.5) +
  scale_colour_manual(
    values = c("0" = COL_DATA, "1" = COL_FIT, "2" = COL_TRUTH),
    name   = "Class"
  ) +
  theme_course() +
  labs(title = "Multiclass: cross-entropy per observation", x = "x", y = "Loss")

subplot(
  ggplotly(p_mse,     tooltip = "text"),
  ggplotly(p_logloss, tooltip = "text"),
  ggplotly(p_ce,      tooltip = "text"),
  nrows = 1, shareY = FALSE, titleX = TRUE
)
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 11_loss_functions.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm three side-by-side panels with hover showing loss contributions.

- [ ] **Step 4: Commit**

```bash
git add 11_loss_functions.qmd
git commit -m "feat: demo 11 - regression, log-loss, cross-entropy panels"
```

---

## Task 13: Demo 12 — Small Samples

**Files:**
- Create: `12_small_samples.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 12_small_samples.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "12 — What If We Have Too Few Samples?"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

With very few observations, even a moderate-degree polynomial can wildly overfit.
Press Play to step through sample sizes n = 5, 10, 20, 50.

```{r}
ns      <- c(5, 10, 20, 50)
degree  <- 5
x_seq   <- seq(0, 2 * pi, length.out = 300)
truth   <- tibble(x = x_seq, y = true_signal(x_seq))

# Subsample from course_data (so x-values are the same pool, reproducible)
fit_frames <- map_dfr(ns, function(n) {
  set.seed(n)   # different seed per n for variety
  sub <- course_data[sample(nrow(course_data), min(n, nrow(course_data))), ]
  m   <- lm(y ~ poly(x, degree, raw = TRUE), data = sub)
  tibble(
    x     = x_seq,
    y     = predict(m, newdata = tibble(x = x_seq)),
    frame = as.character(n)
  )
})

data_frames <- map_dfr(ns, function(n) {
  set.seed(n)
  sub <- course_data[sample(nrow(course_data), min(n, nrow(course_data))), ]
  sub |> mutate(frame = as.character(n))
})

p <- ggplot() +
  geom_line(data = truth, aes(x = x, y = y),
            colour = COL_TRUTH, linewidth = 1, linetype = "dashed") +
  geom_line(data = fit_frames, aes(x = x, y = y, frame = frame),
            colour = COL_FIT, linewidth = 1) +
  geom_point(data = data_frames, aes(x = x, y = y, frame = frame),
             colour = COL_DATA, size = 3) +
  coord_cartesian(ylim = c(-3, 3)) +
  theme_course() +
  labs(title = paste0("Degree-", degree, " polynomial fit by sample size"),
       x = "x", y = "y")

ggplotly(p) |>
  animation_opts(frame = 600, redraw = TRUE) |>
  animation_slider(currentvalue = list(prefix = "n = "))
```
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 12_small_samples.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm animated slider stepping through n=5, 10, 20, 50 with fit changing.

- [ ] **Step 4: Commit**

```bash
git add 12_small_samples.qmd
git commit -m "feat: demo 12 - small sample variance animation"
```

---

## Task 14: Demo 13 — Zero-Shot Models

**Files:**
- Create: `13_zero_shot.qmd`

- [ ] **Step 1: Create and render scaffold**

```bash
quarto render 13_zero_shot.qmd --quiet && echo "OK"
```

- [ ] **Step 2: Add content**

```qmd
---
title: "13 — What If We Have No Samples At All?"
format:
  html:
    embed-resources: true
    code-fold: true
    toc: false
execute:
  warning: false
  message: false
---

```{r}
#| label: setup
source("R/course_utils.R")
```

When labelled data is scarce or absent, **pretrained models** offer an alternative.
A pretrained model has already learned general patterns from large datasets.
We can use it as-is (zero-shot), adapt it with a little labelled data (few-shot), or retrain the final layers (fine-tuning).

```{r}
# Conceptual annotated diagram using plotly shapes and annotations
fig <- plot_ly() |>
  layout(
    title  = "From pretrained model to your task",
    xaxis  = list(range = c(0, 10), showgrid = FALSE, zeroline = FALSE,
                  showticklabels = FALSE, title = ""),
    yaxis  = list(range = c(0, 8),  showgrid = FALSE, zeroline = FALSE,
                  showticklabels = FALSE, title = ""),
    shapes = list(
      # Pretrained model box
      list(type = "rect", x0 = 0.5, x1 = 3.5, y0 = 3, y1 = 5,
           fillcolor = COL_DATA, opacity = 0.2,
           line = list(color = COL_DATA, width = 2)),
      # Task-specific head box
      list(type = "rect", x0 = 6.5, x1 = 9.5, y0 = 3, y1 = 5,
           fillcolor = COL_FIT, opacity = 0.2,
           line = list(color = COL_FIT, width = 2)),
      # Arrow: zero-shot path (top)
      list(type = "line", x0 = 3.5, x1 = 6.5, y0 = 5.5, y1 = 5.5,
           line = list(color = COL_TRUTH, width = 2)),
      # Arrow: fine-tune path (bottom)
      list(type = "line", x0 = 3.5, x1 = 6.5, y0 = 2.5, y1 = 2.5,
           line = list(color = COL_ERROR, width = 2))
    ),
    annotations = list(
      list(x = 2,   y = 4,   text = "<b>Pretrained<br>model</b>",
           showarrow = FALSE, font = list(size = 13, color = COL_DATA)),
      list(x = 8,   y = 4,   text = "<b>Your<br>task</b>",
           showarrow = FALSE, font = list(size = 13, color = COL_FIT)),
      list(x = 5,   y = 6.1, text = "Zero-shot / few-shot<br>(no extra training)",
           showarrow = FALSE, font = list(size = 11, color = COL_TRUTH)),
      list(x = 5,   y = 1.9, text = "Fine-tuning<br>(small labelled dataset)",
           showarrow = FALSE, font = list(size = 11, color = COL_ERROR)),
      # Arrow heads (markers at end of lines)
      list(x = 6.5, y = 5.5, text = "",
           showarrow = TRUE, arrowhead = 2, arrowcolor = COL_TRUTH,
           ax = -60, ay = 0),
      list(x = 6.5, y = 2.5, text = "",
           showarrow = TRUE, arrowhead = 2, arrowcolor = COL_ERROR,
           ax = -60, ay = 0)
    )
  )

fig
```

**Key insight:** the pretrained model has never seen your data, but its internal representations
may transfer well to your problem. This is especially powerful when labelled data is expensive or rare.
```

- [ ] **Step 3: Render and verify**

```bash
quarto render 13_zero_shot.qmd --quiet && echo "OK"
```

Expected: `OK`. Confirm conceptual diagram with two labelled paths.

- [ ] **Step 4: Commit**

```bash
git add 13_zero_shot.qmd
git commit -m "feat: demo 13 - zero-shot and fine-tuning conceptual diagram"
```

---

## Self-review notes

- All 13 demos source `R/course_utils.R` — if that path changes, all demos break.
- Demos 03–05 define `mse_at()` locally; this is intentional (each demo is self-contained).
- Demo 06 `run_gd()` uses a fixed `start_a = 1.5, start_b = -1.0`; the descent should converge clearly, but if the cost surface has a minimum near the start values the animation may look uninteresting — tune `start_a/start_b` if needed.
- Demo 10 double-CV runtime may be slow on first render (~5–10s) due to nested loops; acceptable for a course demo.
- Demo 12 uses `coord_cartesian(ylim = c(-3, 3))` to prevent outlier polynomial fits from dominating the y-axis at small n.
