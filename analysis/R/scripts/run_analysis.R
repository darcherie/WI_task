
# This script can be run from any directory
# It uses here::here() to find the project root automatically

# Ensure here package is loaded
library(here)

cat("\n")
cat(strrep("=", 80), "\n")
cat("WI TASK ANALYSIS\n")
cat(strrep("=", 80), "\n")
cat("\n")
cat("Project root:", here(), "\n")

cat("\n")
cat("Analysis Scripts:\n")
cat("  00: Setup (libraries, constants, themes)\n")
cat("  01: Data loading (pre-sleep, post-sleep, combined)\n")
cat("  02: Helper functions\n")
cat("  03: Basic statistics (encoding, old/new, scene/object)\n")
cat("  04: Memory change (pre-post differences)\n")
cat("  05: Individual differences (KSS, task order effects)\n")
cat("  06: Results plots (trajectories, distributions)\n")
cat("  07: Familiarisation analysis (old/new recognition)\n")
cat("  08: Recall analysis (scene/object accuracy, RT, confidence)\n")
cat("\n")
cat(strrep("=", 80), "\n\n")

# Record start time
start_time <- Sys.time()


cat("Running all analyses...\n\n")

# 0. Setup
cat("Step 0: Loading libraries and setting parameters...\n")
source(here("Analysis", "R", "scripts", "00_setup.R"))

# 1. Data loading
cat("\nStep 1: Loading and preparing data...\n")
source(here("Analysis", "R", "scripts", "01_data_loading.R"))

# 2. Helper functions
cat("\nStep 2: Loading helper functions...\n")
source(here("Analysis", "R", "scripts", "02_helpers.R"))

# 3. Basic statistics
cat("\nStep 3: Calculating basic descriptive statistics...\n")
source(here("Analysis", "R", "scripts", "03_basic_stats.R"))

# 4. Memory change analysis
cat("\nStep 4: Analyzing memory consolidation patterns...\n")
source(here("Analysis", "R", "scripts", "04_memory_change.R"))

# 5. Individual differences
cat("\nStep 5: Analyzing individual subject patterns...\n")
source(here("Analysis", "R", "scripts", "05_individual_differences.R"))

# 6. Results plots
cat("\nStep 6: Generating results plots...\n")
source(here("Analysis", "R", "scripts", "06_results.R"))

# 7. Familiarisation analysis (old/new recognition models)
cat("\nStep 7: Running familiarisation analysis (old/new models)...\n")
source(here("Analysis", "R", "scripts", "07_familiarisation_analysis.R"))

# 8. Recall analysis (scene/object, RT, confidence)
cat("\nStep 8: Running recall analysis (scene/object models)...\n")
source(here("Analysis", "R", "scripts", "08_recall_analysis.R"))


# Check if start_time exists (only exists if run from run_analysis.R)
if (exists("start_time")) {
  end_time <- Sys.time()
  duration <- difftime(end_time, start_time, units = "mins")
  
  cat("\n")
  cat(strrep("=", 80), "\n")
  cat("ANALYSIS COMPLETE!\n")
  cat(strrep("=", 80), "\n\n")
  
  cat("Time elapsed:", round(duration, 2), "minutes\n\n")
} else {
  cat("\n")
  cat(strrep("=", 80), "\n")
  cat("ANALYSIS COMPLETE!\n")
  cat(strrep("=", 80), "\n\n")
}

cat("Outputs saved to:\n")
cat("  Data files:", OUTPUT_DIR, "\n")
cat("  Figures:", FIGURE_DIR, "\n\n")

cat("Key Results Files:\n")
cat("  - ret_on_summary.csv: Old/new recognition summary\n")
cat("  - ret_so_summary.csv: Scene/object accuracy summary\n")
cat("  - ret_on_ind_change.csv: Individual memory change\n")
cat("  - ret_on_group_change.csv: Group-level change\n")
cat("  - kss_summary.csv: Sleepiness ratings\n")
cat("  - on_dprime_model_fixed.csv: D' model coefficients\n")
cat("  - on_rt_all_model_fixed.csv: RT model coefficients\n")
cat("  - so_accuracy_model_fixed.csv: Scene/object model\n")
cat("  - conf_model_fixed.csv: Confidence model\n\n")

cat("Key Figures:\n")
cat("  - on_accuracy_by_subject.png: Old/new accuracy\n")
cat("  - dprime_by_subject.png: D' sensitivity\n")
cat("  - so_accuracy_by_subject.png: Scene/object accuracy\n")
cat("  - on_rt_density.png: RT distributions\n")
cat("  - confidence_distribution.png: Confidence ratings\n")
cat("  - on_accuracy_marginal_effects.png: Model predictions\n\n")

cat(strrep("=", 80), "\n")
cat("To view results:\n")
cat("  1. Check the 'outputs/' folder for CSV files\n")
cat("  2. Check the 'figures/' folder for plots\n")
cat("  3. Review individual R scripts in 'scripts/' for details\n")
cat(strrep("=", 80), "\n\n")

# Print session info for reproducibility
cat("Session Info:\n")
print(sessionInfo())