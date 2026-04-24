# ================ analysis_05_individual_differences.R ==================
# = WHO BENEFITS FROM SLEEP? ===================================================
# -------- Whose accuracy improves after sleep? --------------------------------
# ------------ Create/print subject_change DF ----------------------------------

subject_change <- ret_on_ind_change %>%
  mutate(subject = as.character(subject)) %>%
  left_join(
    ret_so_ind_change %>% 
      select(subject, session, so_accuracy_pre, so_accuracy_post, so_accuracy_change) %>%
      mutate(subject = as.character(subject)),
    by = c("subject", "session")
  ) %>%
  mutate(
    # Classification based on scene/object accuracy
    so_benefiter_status = case_when(
      so_accuracy_change > 0.1 ~ "Strong Benefiter",
      so_accuracy_change > 0 ~ "Modest Benefiter",
      so_accuracy_change > -0.1 ~ "No Change",
      TRUE ~ "Decliner"
    ),
    # Classification based on d-prime
    dprime_benefiter_status = case_when(
      d_prime_change > 0.2 ~ "Strong Benefiter",
      d_prime_change > 0 ~ "Modest Benefiter",
      d_prime_change > -0.2 ~ "No Change",
      TRUE ~ "Decliner"
    )
  )

cat("Subject Classification by Scene/Object Accuracy Change:\n")
print(table(subject_change$so_benefiter_status))
cat("\n")

cat("Subject Classification by D' Change:\n")
print(table(subject_change$dprime_benefiter_status))
cat("\n")

# -------- What is the mean change by benefiter status? ------------------------
# ------------ Create/print benefiter_so_summary DF ----------------------------

benefiter_so_summary <- subject_change %>%
  group_by(so_benefiter_status) %>%
  summarise(
    n = n(),
    mean_so_change = mean(so_accuracy_change, na.rm = TRUE),
    sd_so_change = sd(so_accuracy_change, na.rm = TRUE),
    mean_hit_change = mean(hit_rate_change, na.rm = TRUE),
    mean_dprime_change = mean(d_prime_change, na.rm = TRUE),
    .groups = "drop"
  )

cat("Mean change by Scene/Object benefiter status:\n")
print(benefiter_so_summary)
cat("\n")

# ------------ Create/print benefiter_dp_summary DF -----------------------------

benefiter_dp_summary <- subject_change %>%
  group_by(dprime_benefiter_status) %>%
  summarise(
    n = n(),
    mean_dprime_change = mean(d_prime_change, na.rm = TRUE),
    sd_dprime_change = sd(d_prime_change, na.rm = TRUE),
    mean_so_change = mean(so_accuracy_change, na.rm = TRUE),
    mean_hit_change = mean(hit_rate_change, na.rm = TRUE),
    .groups = "drop"
  )

cat("Mean change by D' benefiter status:\n")
print(benefiter_dp_summary)
cat("\n")

# = BASELINE PERFORMANCE PREDICTS CHANGE =======================================
# -------- Does pre-nap performance predict change? ----------------------------
# ------------ Create/print correlation tests ----------------------------------

cor_test_so <- cor.test(subject_change$so_accuracy_pre, subject_change$so_accuracy_change, 
                        use = "complete.obs")
cor_test_hit <- cor.test(subject_change$hit_rate_pre, subject_change$hit_rate_change,
                         use = "complete.obs")
cor_test_dp <- cor.test(subject_change$d_prime_pre, subject_change$d_prime_change,
                        use = "complete.obs")

cat("Correlation between pre-nap SO accuracy and change:\n")
cat("  r =", round(cor_test_so$estimate, 3), "\n")
cat("  p =", round(cor_test_so$p.value, 4), "\n\n")

cat("Correlation between pre-nap hit rate and change:\n")
cat("  r =", round(cor_test_hit$estimate, 3), "\n")
cat("  p =", round(cor_test_hit$p.value, 4), "\n\n")

cat("Correlation between pre-nap d-prime and change:\n")
cat("  r =", round(cor_test_dp$estimate, 3), "\n")
cat("  p =", round(cor_test_dp$p.value, 4), "\n\n")

# = CONFIDENCE CALIBRATION =====================================================
# -------- How well-calibrated is confidence to actual accuracy? ---------------
# ------------ Create/print conf_calibration DF --------------------------------

conf_calibration <- combined_data %>%
  filter(!is.na(confidence) & !is.na(ret_so_correct) & old_new == "Old") %>%
  group_by(subject, session, time) %>%
  summarise(
    n = n(),
    # Confidence vs scene/object accuracy
    cor_conf_so = cor(confidence, ret_so_correct, use = "complete.obs"),
    mean_confidence = mean(confidence, na.rm = TRUE),
    mean_so_accuracy = mean(ret_so_correct, na.rm = TRUE),
    .groups = "drop"
  )

# ------------ Create/print conf_calib_so_summary DF ---------------------------

cat("Mean confidence-SO accuracy correlation:\n")
conf_calib_so_summary <- conf_calibration %>%
  group_by(time) %>%
  summarise(
    n = sum(!is.na(cor_conf_so)),
    mean_correlation = mean(cor_conf_so, na.rm = TRUE),
    sd_correlation = sd(cor_conf_so, na.rm = TRUE)
  )
print(conf_calib_so_summary)
cat("\n")

# -------- Are subjects overconfident or underconfident? -----------------------
# ------------ Create/print conf_bias DF ---------------------------------------

conf_bias <- conf_calibration %>%
  mutate(
    bias_so = mean_confidence - mean_so_accuracy,
    bias_type_so = case_when(
      bias_so > 0.2 ~ "Overconfident",
      bias_so < -0.2 ~ "Underconfident",
      TRUE ~ "Well-calibrated"
    )
  )

cat("Confidence bias distribution (vs SO accuracy):\n")
print(table(conf_bias$time, conf_bias$bias_type_so))
cat("\n")

# = STIMULUS TYPE EFFECTS BY SUBJECT ===========================================
# -------- How does scene vs object accuracy vary by subject? ------------------
# ------------ Create/print performance_stimulus_ind DF --------------------------

stim_accuracy_ind <- combined_data %>%
  filter(old_new == "Old" & !is.na(ret_so_correct) & !is.na(ret_so_response)) %>%
  group_by(subject, session, time) %>%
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

cat("Subject-level accuracy by stimulus type:\n")
print(stim_accuracy_ind)
cat("\n")

# = KSS MODEL ==================================================================
# -------- Does time of day predict sleepiness? --------------------------------

if (exists("kss_summary") && nrow(kss_summary) > 0) {
  
  # ------------ Create/print kss_pre_model_data DF ------------------------------
  
  kss_pre_model_data <- kss_summary %>%
    filter(time == "pre-nap") %>%
    select(subject, session, hour, time_of_day_cat, kss)
  
  cat("Pre-nap KSS model data:\n")
  cat("  Observations:", nrow(kss_pre_model_data), "\n\n")
  
  # ------------ Create/print kss_post_model_data DF ------------------------------
  
  kss_post_model_data <- kss_summary %>%
    filter(time == "post-nap") %>%
    select(subject, session, hour, time_of_day_cat, kss)
  
  cat("Post-nap KSS model data:\n")
  cat("  Observations:", nrow(kss_post_model_data), "\n\n")
  
  # ------------ Fit/print kss_model_to_pre ---------------------------------------
  
  cat("Model 1a (Pre-nap): KSS ~ 1 + (1|subject)\n")
  kss_model_to_pre <- clmm(kss ~ 1 + (1|subject),
                          data = kss_pre_model_data,
                          link = "probit")
  print(summary(kss_model_to_pre))
  cat("\n")
  
  # ------------ Fit/print kss_model_to_post --------------------------------------
  
  cat("Model 1b (Post-nap): KSS ~ 1 + (1|subject)\n")
  kss_model_to_post <- clmm(kss ~ 1 + (1|subject),
                           data = kss_post_model_data,
                           link = "probit")
  print(summary(kss_model_to_post))
  cat("\n")
  
  # -------- Does time of day help explain KSS? ----------------------------------
  # ------------ Fit/print kss_model_to_tod_pre ------------------------------------
  
  cat("Model 2a (Pre-nap): KSS ~ time_of_day_cat + (1|subject)\n")
  kss_model_to_tod_pre <- clmm(kss ~ time_of_day_cat + (1|subject),
                          data = kss_pre_model_data,
                          link = "probit")
  print(summary(kss_model_to_tod_pre))
  cat("\n")
  
  # ------------ Fit/print kss_model_to_tod_post -----------------------------------
  
  cat("Model 2b (Post-nap): KSS ~ time_of_day_cat + (1|subject)\n")
  kss_model_to_tod_post <- clmm(kss ~ time_of_day_cat + (1|subject),
                        data = kss_post_model_data,
                        link = "probit")
  print(summary(kss_model_to_tod_post))
  cat("\n")
  
} else {
  cat("KSS data not available - skipping KSS models\n\n")
}

# = SAVE OUTPUTS ===============================================================

cat("Saving Results\n\n")

write.csv(subject_change, file.path(OUTPUT_DIR, "subject_change.csv"), row.names = FALSE)
write.csv(conf_calibration, file.path(OUTPUT_DIR, "conf_calibration.csv"), row.names = FALSE)

cat("Results saved to:", OUTPUT_DIR, "\n")
cat("  - subject_change.csv\n")
cat("  - conf_calibration.csv\n")

cat("\n", strrep("=", 80), "\n")
cat("INDIVIDUAL DIFFERENCES ANALYSIS COMPLETE\n")
cat(strrep("=", 80), "\n\n")