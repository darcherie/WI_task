# ======================== analysis_00_setup.R============================

# -------- Load required libraries ---------------------------------------------
suppressPackageStartupMessages({
  library(readxl)       # Read Excel files
  library(readr)        # Write CSV files
  library(dplyr)        # Data manipulation
  library(tidyr)        # Data reshaping
  library(ggplot2)      # Visualization
  library(patchwork)    # Combine plots
  library(lme4)         # Mixed effects models
  library(lmerTest)     # P-values for lmer
  library(emmeans)      # Estimated marginal means
  library(broom.mixed)  # Tidy model outputs
  library(car)          # Anova() for Type II/III tests
  library(knitr)        # Tables
  library(kableExtra)   # Enhanced tables
  library(rmarkdown)    # Reports
  library(here)         # Relative paths
  library(ordinal)      # Cumulative link models (clmm)
})

# = PATH CONFIGURATION =========================================================
# -------- Project structure (based on WI_task.Rproj) --------------------------

#   WI_task/                        <- here::here() returns this
#   ├── WI_task.Rproj               <- R project file
#   └── Analysis/
#       ├── R/
#       │   ├── scripts/            <- This script
#       │   ├── outputs/
#       │   ├── figures/
#       │   └── reports/
#       └── data_combined/          <- DATA_DIR
#           ├── Participants_practice_data.xlsx
#           ├── Participants_pre_data.xlsx
#           └── Participants_post_data.xlsx

# -------- Define/Create directories -------------------------------------------

# Project root
PROJECT_ROOT <- here::here()

# Project directories
DATA_DIR <- file.path(PROJECT_ROOT, "Analysis", "data_combined")
PROJECT_DIR <- file.path(PROJECT_ROOT, "Analysis", "R")

# Outputs, figures, reports are in subfolders of the R folder
OUTPUT_DIR <- file.path(PROJECT_DIR, "outputs")
FIGURE_DIR <- file.path(PROJECT_DIR, "figures")
REPORT_DIR <- file.path(PROJECT_DIR, "reports")

# Create directories if they don't exist
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(FIGURE_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(REPORT_DIR, showWarnings = FALSE, recursive = TRUE)

# = SET FORMATTING =============================================================
# -------- Define colours ------------------------------------------------------

TIME_COLORS <- c(
  "pre-nap" = "#8332AC",
  "post-nap" = "#FCBA04"
)

TASK_COLORS <- c(
  "MSL" = "#F15156",
  "WI" = "#04A777"
)

STIMULUS_COLORS <- c(
  "scene" = "#1CCAD8",
  "object" = "#587291"
)

SUBJECT_COLORS <- setNames(
  scales::hue_pal()(6),
  c("71", "81", "91", "101", "111", "121")
)

# -------- Define global plot theme --------------------------------------------

plot_theme <- theme_minimal(base_size = 16) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 18),
    plot.subtitle = element_text(hjust = 0.5, size = 14),
    legend.position = "right",
    legend.title = element_text(size = 14),
    legend.text = element_text(size = 12),
    panel.grid.minor = element_blank(),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 12),
    strip.text = element_text(size = 14, face = "bold")
  )

# -------- Plot aesthetics ------------------------------------------------------

# Line and point aesthetics
LINE_WIDTH <- 0.8
LINE_ALPHA <- 0.4
POINT_SIZE <- 3
DENSITY_LINEWIDTH <- 0.5
DENSITY_ALPHA <- 0.3

# Shape values for point types (complete vs incomplete trials)
SHAPE_VALUES <- c("empty" = 1, "solid" = 16)

# Shape values for delta plots (task order × completeness)
SHAPE_DELTA_VALUES <- c("MSL.solid" = 18, "MSL.empty" = 5,
                        "WI.solid" = 16, "WI.empty" = 1)


# Reference line colour
REF_LINE_COLOUR <- "gray50"

# Figure dimensions
FIG_WIDTH <- 7
FIG_HEIGHT <- 6
FIG_WIDTH_WIDE <- 10

# = PRINT DIRECTORY PATHS ======================================================

cat("\n", strrep("=", 80), "\n")
cat("SETUP COMPLETE\n")
cat(strrep("=", 80), "\n")
cat("Project root:    ", PROJECT_ROOT, "\n")
cat("R directory:    ", PROJECT_DIR, "\n")
cat("Data directory:  ", DATA_DIR, "\n")
cat("Output directory:", OUTPUT_DIR, "\n")
cat("Figure directory:", FIGURE_DIR, "\n")
cat(strrep("=", 80), "\n\n")
