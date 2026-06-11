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
