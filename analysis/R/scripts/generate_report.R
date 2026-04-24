
# This script can be run from any directory
# It uses here::here() to find the project root automatically

cat("\n")
cat(strrep("=", 80), "\n")
cat("GENERATING ANALYSIS REPORT\n")
cat(strrep("=", 80), "\n\n")

# Ensure here package is loaded
library(here)

# Source setup to get PROJECT_DIR, OUTPUT_DIR, etc.
source(here::here("Analysis", "R", "scripts", "00_setup.R"))

cat("Current working directory:", getwd(), "\n")
cat("Project directory:", PROJECT_DIR, "\n\n")

# Make sure analyses have been run
if (!file.exists(file.path(OUTPUT_DIR, "combined_data.rds"))) {
  cat("Running full analysis first...\n\n")
  source("run_analysis.R")
}

# Load rmarkdown
library(rmarkdown)

# Generate report (use PROJECT_DIR for paths)
cat("Rendering report to HTML...\n")
rmarkdown::render(
  input = file.path(PROJECT_DIR, "reports", "analysis_report.Rmd"),
  output_file = "analysis_report.html",
  output_dir = file.path(PROJECT_DIR, "reports"),
  envir = new.env(),  # Use clean environment
  quiet = FALSE
)

cat("\n")
cat(strrep("=", 80), "\n")
cat("REPORT COMPLETE!\n")
cat(strrep("=", 80), "\n")
cat("\nReport saved to:", file.path(PROJECT_DIR, "reports", "analysis_report.html"), "\n")
cat("Open this file in your web browser to view the results.\n\n")