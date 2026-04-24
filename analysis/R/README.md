# WI Task Analysis Pipeline (R)

Behavioural data analysis for the Word-Image Association Task. This pipeline processes pre-sleep and post-sleep data to compute accuracy, reaction times, d-prime sensitivity, and mixed-effects models for population estimation.

## Requirements

**R Packages:**
```r
install.packages(c(
  "readxl", "readr",      # Data I/O
  "dplyr", "tidyr",       # Data manipulation
  "ggplot2", "patchwork", # Visualization
  "lme4", "lmerTest",     # Mixed effects models
  "emmeans",              # Estimated marginal means
  "broom.mixed",          # Tidy model outputs
  "car",                  # Type II/III tests
  "ordinal",              # Cumulative link models
  "knitr", "kableExtra",  # Tables
  "rmarkdown",            # Reports
  "here"                  # Relative paths
))
```

## Quick Start

```r
# From RStudio, set working directory to project root
# Then run:
source("Analysis/R/scripts/run_analysis.R")
```

This executes all scripts in sequence (00-08) and saves outputs to `outputs/` and `figures/`.

## Script Overview

| Script | Purpose |
|--------|---------|
| `00_setup.R` | Load libraries, set paths, define themes/colors |
| `01_data_loading.R` | Load pre-sleep and post-sleep CSV files |
| `02_helpers.R` | Utility functions (d-prime calculation, etc.) |
| `03_basic_stats.R` | Descriptive statistics (accuracy, RT, d-prime) |
| `04_memory_change.R` | Pre-post memory change analysis |
| `05_individual_differences.R` | Subject-level patterns, task order effects |
| `06_results.R` | Generate summary plots |
| `07_familiarisation_analysis.R` | Old/new recognition models |
| `08_recall_analysis.R` | Scene/object accuracy, RT, confidence models |
| `run_analysis.R` | Master script (runs all in sequence) |
| `generate_report.R` | Generate HTML report from results |

## Data Input

Run `combine_data.py` in `/WI_task/scripts/` to generate the required files, which will populate `Analysis/data_combined/`:

| File | Description |
|------|-------------|
| `Participants_pre_sleep_data.csv` | Combined pre-sleep trials |
| `Participants_post_sleep_data.csv` | Combined post-sleep trials |
| `Participants_practice_data.csv` | Combined familiarisation trials |

**Required columns:**

| Column | Description |
|--------|-------------|
| `participant` | Subject ID |
| `session` | Session number |
| `time` | Time point (pre-nap, post-nap) |
| `block_counter` | Block number |
| `trial_number` | Trial number |
| `word` | Word presented |
| `stimulusType` | Image type (scene, object) |
| `old_new` | Trial type (Old, New) |
| `key_resp_on.corr` | Old/new accuracy (0, 1) |
| `key_resp_so.corr` | Scene/object accuracy (0, 1) |
| `key_resp_on.rt` | Old/new response time |
| `slider.response` | Confidence rating (1-5) |

**Optional columns:**

| Column | Description |
|--------|-------------|
| `KSS` | Karolinska Sleepiness Scale (1-9) |

## Output Files

### `outputs/`

| File | Description |
|------|-------------|
| `ret_on_summary.csv` | Old/new accuracy, hits, false alarms by subject |
| `ret_so_summary.csv` | Scene/object accuracy by subject |
| `ret_on_ind_change.csv` | Individual pre-post change |
| `ret_on_group_change.csv` | Group-level change statistics |
| `kss_summary.csv` | Sleepiness ratings summary |
| `*_model_fixed.csv` | Fixed effects from mixed models |
| `*_model_random.csv` | Random effects from mixed models |

### `figures/`

| File | Description |
|------|-------------|
| `on_accuracy_by_subject.png` | Old/new accuracy by subject |
| `dprime_by_subject.png` | D' sensitivity by subject |
| `so_accuracy_by_subject.png` | Scene/object accuracy |
| `on_rt_density.png` | RT distribution plots |
| `confidence_distribution.png` | Confidence rating distributions |
| `*_marginal_effects.png` | Model predictions |

## Key Variables

**Trial Types:**
- `old_new`: "Old" (previously seen) or "New" (foil)
- `stimulusType`: "scene" or "object"

**Accuracy Measures:**
- `ret_on_correct`: Old/new recognition accuracy
- `ret_so_correct`: Scene/object associative accuracy
- `d_prime`: Sensitivity index (hit rate - false alarm rate, adjusted)

**Response Times:**
- `ret_on_rt`: Old/new response time (seconds)
- `ret_so_rt`: Scene/object response time (seconds)

**Confidence:**
- `slider.response`: 1 (low) to 5 (high)

## Analysis Workflow

```
00_setup.R
    │
    ▼
01_data_loading.R  ──►  combined_data
    │
    ▼
02_helpers.R
    │
    ▼
03_basic_stats.R  ──►  ret_on_summary, ret_so_summary
    │
    ▼
04_memory_change.R  ──►  change scores, paired t-tests
    │
    ▼
05_individual_differences.R  ──►  subject patterns
    │
    ▼
06_results.R  ──►  summary figures
    │
    ▼
07_familiarisation_analysis.R  ──►  d' and RT models
    │
    ▼
08_recall_analysis.R  ──►  scene/object, confidence models
```

## Running Individual Scripts

```r
# Always start with setup
source("Analysis/R/scripts/00_setup.R")
source("Analysis/R/scripts/01_data_loading.R")
source("Analysis/R/scripts/02_helpers.R")

# Then run specific analyses
source("Analysis/R/scripts/07_familiarisation_analysis.R")  # D' models
source("Analysis/R/scripts/08_recall_analysis.R")          # Scene/object models
```

## Mixed Effects Models

The pipeline uses `lme4::lmer()` for continuous outcomes and `ordinal::clmm()` for ordinal confidence ratings.

**Example model structure:**
```r
# D' sensitivity
dprime_model <- lmer(
  d_prime ~ time * first_task + (1 | subject),
  data = ret_on_summary
)

# Scene/object accuracy
so_model <- glmer(
  ret_so_correct ~ time * stimulusType + (1 | subject),
  data = combined_data,
  family = binomial
)
```

## Troubleshooting

**Error: "Cannot find data file"**
→ Add `Participants_pre_sleep_data.csv` and `Participants_post_sleep_data.csv` to `Analysis/data_combined/`

**Error: "object 'OUTPUT_DIR' not found"**
→ Run `00_setup.R` first (sets path variables)

**Error: Package not found**
→ Install missing packages with `install.packages()`

---

For task details, see main [README.md](../../README.md).