# ===================== analysis_03_basic_stats.R ========================
# = FAMILIARISATION (correct old vs new, d', reaction times) ===================
# -------- What is the old/new accuracy and reaction time per subject per session? ----
# ------------ Create/print ret_on_summary DF ----------------------------------

ret_on_summary <- combined_data %>%
  filter(!is.na(old_new) & !is.na(ret_on_correct) & !is.na(ret_on_rt) & ret_on_rt > 0) %>%
  group_by(subject, session, time) %>%
  summarise(
    
    # Old words
    n_old = sum(old_new == "Old", na.rm = TRUE),
    hits = sum(ret_on_correct == 1 & old_new == "Old", na.rm = TRUE),
    misses = sum(ret_on_correct == 0 & old_new == "Old", na.rm = TRUE),
    
    # New words
    n_new = sum(old_new == "New", na.rm = TRUE),
    correct_rejections = sum(ret_on_correct == 1 & old_new == "New", na.rm = TRUE),
    false_alarms = sum(ret_on_correct == 0 & old_new == "New", na.rm = TRUE),
    
    # Calculate accuracy
    on_accuracy = (sum(hits) + sum(correct_rejections)) / (n_old + n_new),
    
    # Calculate rates
    hit_rate = hits / n_old,
    fa_rate = false_alarms / n_new,
    
    # Response times
    # All trials
    all_rt_mean = mean(ret_on_rt, na.rm = TRUE),
    all_rt_sd = sd(ret_on_rt, na.rm = TRUE),
    
    # Correct trials only
    corr_rt_mean = mean(ret_on_rt[ret_on_correct == 1], na.rm = TRUE),
    corr_rt_sd = sd(ret_on_rt[ret_on_correct == 1], na.rm = TRUE),
    
    # Incorrect trials only
    incorr_rt_mean = mean(ret_on_rt[ret_on_correct == 0], na.rm = TRUE),
    incorr_rt_sd = sd(ret_on_rt[ret_on_correct == 0], na.rm = TRUE),
    
    .groups = "drop"
  ) %>%
  
  # Calculate d-prime using helper function
  mutate(
    d_prime = calculate_dprime(hit_rate, fa_rate, n_old, n_new)
  )

cat("Old/New Accuracy by Subject/Session:\n")
print(ret_on_summary)
cat("\n")

# -------- What is the group old/new accuracy and reaction time? ----
# ------------ Create/print ret_on_group DF ------------------------------------

ret_on_group <- ret_on_summary %>%
  group_by(time) %>%
  summarise(
    n = n(),
    on_accuracy_mean = mean(on_accuracy, na.rm = TRUE),
    hit_rate_sd = sd(hit_rate, na.rm = TRUE),
    hit_rate_mean = mean(hit_rate, na.rm = TRUE),
    all_rt_mean = mean(all_rt_mean, na.rm = TRUE),
    corr_rt_mean = mean(corr_rt_mean, na.rm = TRUE),
    fa_rate_sd = sd(fa_rate, na.rm = TRUE),
    fa_rate_mean = mean(fa_rate, na.rm = TRUE),
    d_prime_sd = sd(d_prime, na.rm = TRUE),
    d_prime_mean = mean(d_prime, na.rm = TRUE),
    .groups = "drop"
  )

cat("Old/New Recognition by Time and Task Order:\n")
print(ret_on_group)
cat("\n")

# -------- What is the average accuracy by individual subject? -----------------
# ------------ Create/print ret_on_ind_means DF --------------------------------

ret_on_ind_means <- ret_on_summary %>%
  group_by(subject) %>%
  summarise(
    n_sessions = n_distinct(session),
    # Sum counts across sessions
    n_old = sum(n_old, na.rm = TRUE),
    hits = sum(hits, na.rm = TRUE),
    misses = sum(misses, na.rm = TRUE),
    n_new = sum(n_new, na.rm = TRUE),
    correct_rejections = sum(correct_rejections, na.rm = TRUE),
    false_alarms = sum(false_alarms, na.rm = TRUE),
    # Recalculate rates from summed counts
    on_accuracy = (hits + correct_rejections) / (n_old + n_new),
    hit_rate = hits / n_old,
    cr_rate = correct_rejections / n_new,
    fa_rate = false_alarms / n_new,
    # Average RTs across sessions
    all_rt_mean = mean(all_rt_mean, na.rm = TRUE),
    corr_rt_mean = mean(corr_rt_mean, na.rm = TRUE),
    incorr_rt_mean = mean(incorr_rt_mean, na.rm = TRUE),
    # Average d-prime across sessions
    d_prime = mean(d_prime, na.rm = TRUE),
    .groups = "drop"
  )

cat("Old/New Recognition - Individual Means Across Sessions:\n")
print(ret_on_ind_means)
cat("\n")

# = RECALL (scene/object accuracy for old responses) ===========================
# -------- What is the scene/object accuracy and reaction time per subject per session? ----
# ------------ Create/print ret_so_summary DF ----------------------------------

ret_so_summary <- combined_data %>%
  filter(old_new == "Old") %>%
  group_by(subject, session, time) %>%
  summarise(
    # Total Old trials (for completeness check)
    n_old_trials = n(),
    
    # Trials with valid scene/object response
    n_old = sum(!is.na(ret_so_correct)),
    
    # Scene/object accuracy (correct / hits)
    so_correct = sum(ret_so_correct == 1, na.rm = TRUE),
    so_accuracy = so_correct / n_old,
    
    # Reaction time
    # All trials
    all_rt_mean = mean(ret_so_rt, na.rm = TRUE),
    all_rt_sd = sd(ret_so_rt, na.rm = TRUE),
    
    # Correct trials only
    corr_rt_mean = mean(ret_so_rt[ret_so_correct == 1], na.rm = TRUE),
    corr_rt_sd = sd(ret_so_rt[ret_so_correct == 1], na.rm = TRUE),
    
    # Incorrect trials only
    incorr_rt_mean = mean(ret_so_rt[ret_so_correct == 0], na.rm = TRUE),
    incorr_rt_sd = sd(ret_so_rt[ret_so_correct == 0], na.rm = TRUE),
    
    # Confidence
    # All trials
    all_conf_mean = mean(confidence, na.rm = TRUE),
    all_conf_sd = sd(confidence, na.rm = TRUE),
    
    # Correct trials only
    corr_conf_mean = mean(confidence[ret_so_correct == 1], na.rm = TRUE),
    corr_conf_sd = sd(confidence[ret_so_correct == 1], na.rm = TRUE),
    
    # Incorrect trials only
    incorr_conf_mean = mean(confidence[ret_so_correct == 0], na.rm = TRUE),
    incorr_conf_sd = sd(confidence[ret_so_correct == 0], na.rm = TRUE),
    
    .groups = "drop"
  )

cat("Scene/Object Accuracy by Subject/Session:\n")
print(ret_so_summary)
cat("\n")


# -------- What is the group scene/object accuracy and reaction time? ----
# ------------ Create/print ret_so_group DF ------------------------------------

ret_so_group <- ret_so_summary %>%
  group_by(time) %>%
  summarise(
    n = n(),
    # SD for accuracy
    accuracy_sd = sd(so_accuracy, na.rm = TRUE),
    accuracy_mean = mean(so_accuracy, na.rm = TRUE),
    # SD for RT
    all_rt_sd = sd(all_rt_mean, na.rm = TRUE),
    all_rt_mean = mean(all_rt_mean, na.rm = TRUE),
    corr_rt_sd = sd(corr_rt_mean, na.rm = TRUE),
    corr_rt_mean = mean(corr_rt_mean, na.rm = TRUE),
    # SD for confidence (all trials)
    all_conf_sd = sd(all_conf_mean, na.rm = TRUE),
    all_conf_mean = mean(all_conf_mean, na.rm = TRUE),
    # SD for confidence (correct trials)
    corr_conf_sd = sd(corr_conf_mean, na.rm = TRUE),
    corr_conf_mean = mean(corr_conf_mean, na.rm = TRUE),
    .groups = "drop"
  )

cat("Scene/Object Accuracy by Time and Task Order:\n")
print(ret_so_group)
cat("\n")

# = RT OUTLIER DETECTION =======================================================

cat(strrep("-", 80), "\n")
cat("RT OUTLIER DETECTION (>3 SD from mean)\n")
cat(strrep("-", 80), "\n\n")

# -------- What should the outlier cutoff be for old/new reaction times? -------
# ------------ Create ret_on_stats DF ------------------------------------------

rt_on_stats <- calculate_rt_cutoff(
  combined_data$ret_on_rt[!is.na(combined_data$old_new) & 
                          !is.na(combined_data$ret_on_correct) & 
                          !is.na(combined_data$ret_on_rt) & 
                          combined_data$ret_on_rt > 0], 
  n_sd = 3)

# ------------ Print old/new reaction time stats -------------------------------
n_on_trials <- sum(!is.na(combined_data$old_new) & 
                    !is.na(combined_data$ret_on_correct) & 
                    !is.na(combined_data$ret_on_rt) & 
                    combined_data$ret_on_rt > 0)

cat("  Mean:", round(rt_on_stats$mean, 2), "s\n")
cat("  SD:", round(rt_on_stats$sd, 2), "s\n")
cat("  3 SD cutoff:", round(rt_on_stats$cutoff, 2), "s\n")
cat("  Total trials:", n_on_trials, "\n\n")

# ------------ Create/print rt_on_outliers DF ----------------------------------

rt_on_outliers <- combined_data %>%
  filter(!is.na(old_new) & !is.na(ret_on_correct) & !is.na(ret_on_rt) & ret_on_rt > 0,
         ret_on_rt > rt_on_stats$cutoff) %>%
  select(subject, session, block_counter, word, old_new, ret_on_rt, ret_on_correct) %>%
  arrange(desc(ret_on_rt)) %>%
  rename(
    block = block_counter,
    rt_s = ret_on_rt,
    correct = ret_on_correct
  )

cat("  Outlier trials (RT >", round(rt_on_stats$cutoff, 2), "s):\n")
cat("  Count:", nrow(rt_on_outliers), "\n")
cat("  Percentage:", round(100 * nrow(rt_on_outliers) / n_on_trials, 2), "%\n\n")

if (nrow(rt_on_outliers) > 0) {
  cat("  Outlier table:\n")
  print(rt_on_outliers, n = Inf)
  cat("\n")
}

# -------- What should the outlier cutoff be for scene/object reaction times? ----
# ------------ Create ret_so_stats DF ------------------------------------------

rt_so_stats <- calculate_rt_cutoff(
  combined_data$ret_so_rt[combined_data$old_new == "Old" & !is.na(combined_data$ret_so_correct)], 
  n_sd = 3)

# ------------ Print scene/object reaction time stats --------------------------

n_so_trials <- sum(combined_data$old_new == "Old" & !is.na(combined_data$ret_so_correct))

cat("  Mean:", round(rt_so_stats$mean, 2), "s\n")
cat("  SD:", round(rt_so_stats$sd, 2), "s\n")
cat("  3 SD cutoff:", round(rt_so_stats$cutoff, 2), "s\n")
cat("  Total trials:", n_so_trials, "\n\n")

# ------------ Create/print rt_so_outliers DF ----------------------------------

rt_so_outliers <- combined_data %>%
  filter(old_new == "Old" & !is.na(ret_so_correct),
         ret_so_rt > rt_so_stats$cutoff) %>%
  select(subject, session, block_counter, word, stimulusType, ret_so_rt, ret_so_correct) %>%
  arrange(desc(ret_so_rt)) %>%
  rename(
    block = block_counter,
    stim_type = stimulusType,
    rt_s = ret_so_rt,
    correct = ret_so_correct
  )

cat("  Outlier trials (RT >", round(rt_so_stats$cutoff, 2), "s):\n")
cat("  Count:", nrow(rt_so_outliers), "\n")
cat("  Percentage:", round(100 * nrow(rt_so_outliers) / n_so_trials, 2), "%\n\n")

if (nrow(rt_so_outliers) > 0) {
  cat("  Outlier table:\n")
  print(rt_so_outliers, n = Inf)
  cat("\n")
}

# = SCENE/OBJECT BEHAVIOUR BY SUBJECT ==========================================
# -------- How do individuals' accuracies change based on stimulus type? -------
# ------------ Create ret_so_ind DF --------------------------------------------

ret_so_ind <- combined_data %>%
  filter(old_new == "Old" & !is.na(ret_so_correct)) %>%
  group_by(subject) %>%
  summarise(
    n_hits = n(),
    n_scene_resp = sum(ret_so_response == "left", na.rm = TRUE),
    n_object_resp = sum(ret_so_response == "right", na.rm = TRUE),
    n_so_correct = sum(ret_so_correct == 1, na.rm = TRUE),
    n_so_incorrect = sum(ret_so_correct == 0, na.rm = TRUE),
    n_so_outliers_corr = sum(ret_so_correct == 1 & ret_so_rt > rt_so_stats$cutoff, na.rm = TRUE),
    n_so_outliers_incorr = sum(ret_so_correct == 0 & ret_so_rt > rt_so_stats$cutoff, na.rm = TRUE),
    .groups = "drop"
  )

cat("Scene/Object trial counts by subject:\n")
print(ret_so_ind)
cat("\n")

# -------- How does the group scene/object accuracy change based on stimulus type? ----
# ------------ Create stim_accuracy DF -----------------------------------------

stim_accuracy <- combined_data %>%
  filter(old_new == "Old" & !is.na(ret_so_correct) & !is.na(ret_so_response)) %>%
  group_by(time) %>%
  summarise(
    scene_trials = sum(ret_so_response == "left", na.rm = TRUE),
    scene_correct = sum(ret_so_correct == 1 & ret_so_response == "left", na.rm = TRUE),
    object_trials = sum(ret_so_response == "right", na.rm = TRUE),
    object_correct = sum(ret_so_correct == 1 & ret_so_response == "right", na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    scene_accuracy = scene_correct / scene_trials,
    object_accuracy = object_correct / object_trials,
    scene_advantage = scene_accuracy - object_accuracy
  )

cat("Accuracy by Time, Task Order, and Stimulus Type:\n")
print(stim_accuracy)
cat("\n")

# = KAROLINSKA SLEEPINESS SCALE (KSS) ==========================================
# -------- Check if KSS data exists --------------------------------------------

kss_exists <- "KSS" %in% names(combined_data) && !all(is.na(combined_data$KSS))

if (kss_exists) {
  
  # ------------ Create/print kss_summary DF -----------------------------------
  # KSS by subject (one value per subject/session/time)
  
  kss_summary <- combined_data %>%
    filter(!is.na(KSS)) %>%
    group_by(subject, session, time) %>%
    summarise(kss = first(KSS),
              expStart = first(expStart),
              .groups = "drop"
    ) %>%
    mutate(
      hour = as.numeric(gsub(".*?(\\d{1,2})h.*", "\\1", expStart)),
      time_of_day_cat = case_when(
        hour < 12 ~ "morning",
        hour >= 12 & hour <= 14 ~ "early_afternoon",
        hour > 14 ~ "late_afternoon"
      )
    )
  
  # Set factor order for time_of_day_cat
  kss_summary <- kss_summary %>%
    mutate(time_of_day_cat = factor(time_of_day_cat, levels = c("morning", "early_afternoon", "late_afternoon")))
  
  cat("KSS by subject summary:\n")
  cat("  Observations:", nrow(kss_summary), "\n")
  cat("  KSS range:", min(as.numeric(kss_summary$kss)), "-", max(as.numeric(kss_summary$kss)), "\n\n")
  
  # -------- What is the group average KSS? ------------------------------------
  # ------------ Create/print kss_group DF -------------------------------------
  
  kss_group <- kss_summary %>%
    group_by(time) %>%
    summarise(
      n = n(),
      median_kss = median(as.numeric(kss), na.rm = TRUE),
      mean_kss = mean(as.numeric(kss), na.rm = TRUE),
      sd_kss = sd(as.numeric(kss), na.rm = TRUE),
      .groups = "drop"
    )
  
  cat("KSS by time:\n")
  print(kss_group)
  cat("\n")
  
  # -------- How are KSS scores distributed? ----------------------------------
  # ------------ Create/print kss_dist DF --------------------------------------
  
  kss_dist <- kss_summary %>%
    count(time, kss) %>%
    group_by(time) %>%
    mutate(prop = n / sum(n))
  
  cat("KSS score distribution:\n")
  print(kss_dist %>% select(time, kss, n, prop))
  cat("\n")
  
  # ------------ Plot KSS by time of day and pre/post --------------------------
  
  # Scatter plot: time of day vs KSS, faceted by time
  kss_plot <- ggplot(kss_summary, aes(x = time_of_day_cat, y = as.numeric(kss))) +
    geom_jitter(width = 0.2, height = 0.2, alpha = 0.7, size = 2) +
    facet_wrap(~ time) +
    scale_y_continuous(breaks = 1:9, limits = c(0.5, 9.5)) +
    scale_x_discrete() +
    labs(
      title = "KSS by time of day",
      x = "Time of day",
      y = "KSS score"
    ) +
    plot_theme
  
  print(kss_plot)
  
} else {
  cat("KSS data not available - skipping KSS analysis\n\n")

}

# = SAVE OUTPUTS ===============================================================

cat("Saving outputs\n\n")

# Save all CSV outputs
write.csv(ret_on_summary, file.path(OUTPUT_DIR, "ret_on_summary.csv"), row.names = FALSE)
write.csv(ret_on_ind_means, file.path(OUTPUT_DIR, "ret_on_ind_means.csv"), row.names = FALSE)
write.csv(ret_so_summary, file.path(OUTPUT_DIR, "ret_so_summary.csv"), row.names = FALSE)
write.csv(ret_so_ind, file.path(OUTPUT_DIR, "ret_so_ind.csv"), row.names = FALSE)
write.csv(rt_on_outliers, file.path(OUTPUT_DIR, "rt_on_outliers.csv"), row.names = FALSE)
write.csv(rt_so_outliers, file.path(OUTPUT_DIR, "rt_so_outliers.csv"), row.names = FALSE)
write.csv(stim_accuracy, file.path(OUTPUT_DIR, "stim_accuracy.csv"), row.names = FALSE)

cat("Saved outputs to:", OUTPUT_DIR, "\n")
cat("  - ret_on_summary.csv\n")
cat("  - ret_on_ind_means.csv\n")
cat("  - ret_so_summary.csv\n")
cat("  - ret_so_ind.csv\n")
cat("  - rt_on_outliers.csv\n")
cat("  - rt_on_outliers.csv\n")
cat("  - rt_so_outliers.csv\n")
cat("  - stim_accuracy.csv\n")

# Save KSS outputs conditionally
if (kss_exists) {
  write.csv(kss_summary, file.path(OUTPUT_DIR, "kss_summary.csv"), row.names = FALSE)
  cat("  - kss_summary.csv\n")
  
  ggsave(file.path(FIGURE_DIR, "kss_by_time.png"), kss_plot,
         width = 10, height = 5, dpi = 300)
  cat("Saved KSS by time plot to:", file.path(FIGURE_DIR, "kss_by_time.png"), "\n\n")
} else {
  cat("  (KSS outputs skipped - no data)\n\n")
}

cat("\n", strrep("=", 80), "\n")
cat("BASIC STATISTICS COMPLETE\n")
cat(strrep("=", 80), "\n\n")
