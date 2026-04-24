# ======================= analysis_02_helpers.R ==========================
# = D' CALCULATION =============================================================

# Adjusted for extreme values (0% or 100% hit/FA rates)
calculate_dprime <- function(hit_rate, fa_rate, n_old, n_new) {
  hit_adj <- ifelse(hit_rate == 1, 1 - 1/(2*n_old),
                    ifelse(hit_rate == 0, 1/(2*n_old), hit_rate))
  fa_adj <- ifelse(fa_rate == 1, 1 - 1/(2*n_new),
                   ifelse(fa_rate == 0, 1/(2*n_new), fa_rate))
  
  qnorm(hit_adj) - qnorm(fa_adj)
}

# = STIMULUS TYPE LOOKUP =======================================================
# -------- Create stimulus type lookup DF --------------------------------------
stim_lookup <- combined_data %>%
  filter(!is.na(stimulusType) & !is.na(word)) %>%
  select(word, images, stimulusType) %>%
  distinct()

# -------- Fill stimulus type from lookup --------------------------------------
fill_stimulus_type <- function(data, lookup = stim_lookup) {
  data %>%
    mutate(stimulusType = ifelse(
      is.na(stimulusType) & old_new == "Old",
      lookup$stimulusType[match(word, lookup$word)],
      stimulusType
    ))
}

# = CALCULATE RT OUTLIER CUTOFF ================================================
calculate_rt_cutoff <- function(rt_data, n_sd = 3) {
  rt_mean <- mean(rt_data, na.rm = TRUE)
  rt_sd <- sd(rt_data, na.rm = TRUE)
  cutoff <- rt_mean + n_sd * rt_sd
  list(mean = rt_mean, sd = rt_sd, cutoff = cutoff)
}

# = END MESSAGE ================================================================
cat("\n", strrep("=", 80), "\n")
cat("HELPER FUNCTIONS COMPLETE\n")
cat(strrep("=", 80), "\n\n")