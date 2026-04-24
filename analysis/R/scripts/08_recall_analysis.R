# ==================== analysis_08_recall_analysis.R =====================
# = SCENE/OBJECT ACCURACY MODEL ================================================
# -------- What predicts scene/object recall accuracy? -------------------------
# ------------ Prepare ret_so_accuracy_data ------------------------------------

ret_so_accuracy_data <- combined_data %>%
  fill_stimulus_type(stim_lookup) %>%
  filter(old_new == "Old" & 
           !is.na(ret_so_correct) & 
           !is.na(time) & 
           
           !is.na(subject) & 
           !is.na(stimulusType) &
           !(subject == "81" & session == 1)) %>%
  mutate(
    stimulusType = factor(stimulusType, levels = c("object", "scene")),
    ret_so_correct = as.integer(ret_so_correct)
  )

cat("Trials for scene/object model:", nrow(ret_so_accuracy_data), "\n")
cat("Subjects:", n_distinct(ret_so_accuracy_data$subject), "\n")
cat("Stimulus types:", table(ret_so_accuracy_data$stimulusType), "\n\n")

# ------------ Fit ret_so_accuracy_model ---------------------------------------

cat("Fitting model: ret_so_correct ~ time * stimulusType + (1|subject)\n")
ret_so_accuracy_model <- glmer(
  ret_so_correct ~ time * stimulusType + (1|subject),
  data = ret_so_accuracy_data,
  family = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa")
)

cat("\nScene/Object accuracy Model summary:\n")
print(summary(ret_so_accuracy_model))

# Fixed effects
cat("\nScene/Object accuracy Fixed effects (odds ratios):\n")
ret_so_accuracy_fixed <- tidy(ret_so_accuracy_model, effects = "fixed", exponentiate = TRUE)
print(ret_so_accuracy_fixed)

# Estimated marginal means
cat("\nScene/Object accuracy Estimated marginal means:\n")
ret_so_accuracy_emm <- emmeans(ret_so_accuracy_model, ~ stimulusType | time + type = "response")
print(ret_so_accuracy_emm)

# Scene vs Object contrast within each time × task group
cat("\nScene vs Object contrasts by time:\n")
ret_so_accuracy_contrasts <- pairs(ret_so_accuracy_emm, by = c("time"))
print(ret_so_accuracy_contrasts)

# Main effects
cat("\nScene/Object accuracy Main effect of time:\n")
ret_so_accuracy_time <- emmeans(ret_so_accuracy_model, ~ time, type = "response")
print(pairs(ret_so_accuracy_time))

cat("\nScene/Object accuracy Main effect of task order:\n")
ret_so_accuracy_task <- emmeans(ret_so_accuracy_model, ~ type = "response")
print(pairs(ret_so_accuracy_task))

cat("\nScene/Object accuracy Main effect of stimulus type:\n")
ret_so_accuracy_stim <- emmeans(ret_so_accuracy_model, ~ stimulusType, type = "response")
print(pairs(ret_so_accuracy_stim))

# ------------ Create/print ret_so_accuracy_marginal_plot ----------------------

# Add predicted values to data
ret_so_accuracy_data <- ret_so_accuracy_data %>%
  mutate(
    pred_conditional = predict(ret_so_accuracy_model, type = "response", re.form = NULL)
  )

# Calculate subject-level observed vs predicted
ret_so_accuracy_subject <- ret_so_accuracy_data %>%
  group_by(subject, time, stimulusType) %>%
  summarise(
    observed = mean(ret_so_correct),
    predicted = first(pred_conditional),
    .groups = "drop"
  )

ret_so_accuracy_marginal_plot <- as.data.frame(ret_so_accuracy_emm) %>%
  ggplot(aes(x = interaction(time), y = prob, fill = stimulusType)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = asymp.LCL, ymax = asymp.UCL),
                   position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = STIMULUS_COLORS) +
  labs(
    title = "Scene/object accuracy by time, task order, and stimulus type",
    subtitle = "Estimated marginal means from mixed model",
    x = "Time × Task order",
    y = "Probability of correct response",
    fill = "Stimulus type"
  ) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  plot_theme

print(ret_so_accuracy_marginal_plot)


# = COMBINED SCENE/OBJECT ACCURACY MODEL =======================================
# -------- What predicts overall scene/object accuracy (ignoring stimulus type)? ----
# ------------ Prepare ret_so_combined_data -------------------------------------

ret_so_combined_data <- combined_data %>%
  fill_stimulus_type(stim_lookup) %>%
  filter(old_new == "Old" & 
           !is.na(ret_so_correct) & 
           !is.na(time) & 
           
           !is.na(subject) &
           !(subject == "81" & session == 1)) %>%
  mutate(ret_so_correct = as.integer(ret_so_correct))

cat("Trials for combined model:", nrow(ret_so_combined_data), "\n")
cat("Subjects:", n_distinct(ret_so_combined_data$subject), "\n\n")

# ------------ Fit ret_so_combined_model ---------------------------------------

cat("Fitting model: ret_so_correct ~ time + (1|subject)\n")
ret_so_combined_model <- glmer(
  ret_so_correct ~ time + (1|subject),
  data = ret_so_combined_data,
  family = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa")
)

cat("\nOverall scene/object accuracy model summary:\n")
print(summary(ret_so_combined_model))

# Fixed effects (odds ratios)
cat("\nOverall scene/object accuracy Fixed effects (odds ratios):\n")
ret_so_combined_fixed <- tidy(ret_so_combined_model, effects = "fixed", exponentiate = TRUE)
print(ret_so_combined_fixed)

# Estimated marginal means
cat("\nOverall scene/object accuracy Estimated marginal means (accuracy):\n")
ret_so_combined_emm <- emmeans(ret_so_combined_model, ~ time | type = "response")
print(ret_so_combined_emm)

# Pairwise contrasts
cat("\nOverall scene/object accuracy Pairwise contrasts (pre vs post within each task order):\n")
ret_so_combined_contrasts <- pairs(ret_so_combined_emm, reverse = TRUE)
print(ret_so_combined_contrasts)

# ------------ Create/print ret_so_combined_obs_pred_plot -----------------------

# Add predicted values to data
ret_so_combined_data <- ret_so_combined_data %>%
  mutate(
    pred_conditional = predict(ret_so_combined_model, type = "response", re.form = NULL)
  )

ret_so_combined_obs_pred_plot <- ret_so_combined_data %>%
  group_by(subject, time) %>%
  summarise(
    observed = mean(ret_so_correct),
    predicted = first(pred_conditional),
    .groups = "drop"
  ) %>%
  ggplot(aes(x = observed, y = predicted, colour = time)) +
  geom_point(size = POINT_SIZE) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = REF_LINE_COLOUR) +
  facet_wrap(~ time) +
  scale_color_manual(values = TIME_COLORS) +
  labs(
    title = "Model fit: Observed vs predicted scene/object accuracy",
    subtitle = "Above line = model overestimated accuracy; Below = underestimated",
    x = "Observed Accuracy",
    y = "Predicted Accuracy (conditional)"
  ) +
  coord_fixed(ratio = 1, xlim = c(0, 1), ylim = c(0, 1)) +
  plot_theme

print(ret_so_combined_obs_pred_plot)

# ------------ Create/print ret_so_combined_ranef_qq_plot -----------------------

# Q-Q plot for subject random effects
ret_so_combined_ranef_df <- ranef(ret_so_combined_model)$subject %>%
  as.data.frame() %>%
  tibble::rownames_to_column("subject") %>%
  rename(intercept = `(Intercept)`) %>%
  mutate(subject = factor(subject))

# Calculate Q-Q coordinates using base R
qq_coords <- qqnorm(ret_so_combined_ranef_df$intercept, plot.it = FALSE)
ret_so_combined_ranef_df$theoretical <- qq_coords$x
ret_so_combined_ranef_df$sample <- qq_coords$y

# Reorder subject by sample quantile (descending) for legend ordering
ret_so_combined_ranef_df <- ret_so_combined_ranef_df %>%
  mutate(subject = factor(subject, levels = subject[order(-sample)]))

# Calculate Q-Q line parameters (line through Q1 and Q3)
y_quantiles <- quantile(ret_so_combined_ranef_df$intercept, c(0.25, 0.75))
x_quantiles <- qnorm(c(0.25, 0.75))
qq_slope <- diff(y_quantiles) / diff(x_quantiles)
qq_intercept <- y_quantiles[1] - qq_slope * x_quantiles[1]

ret_so_combined_ranef_qq_plot <- ggplot(ret_so_combined_ranef_df, aes(x = theoretical, y = sample, color = subject)) +
  geom_point(size = POINT_SIZE) +
  geom_abline(intercept = qq_intercept, slope = qq_slope, color = "red", linewidth = 0.8) +
  scale_color_manual(values = SUBJECT_COLORS) +
  labs(
    title = "Normal Q-Q plot for subject random effects",
    subtitle = "Points should fall along the diagonal line for normal random effects",
    x = "Theoretical quantiles",
    y = "Sample quantiles (subject intercepts)",
    color = "Subject"
  ) +
  plot_theme +
  theme(legend.position = "right")

print(ret_so_combined_ranef_qq_plot)


# = CONFIDENCE MODEL (Ordinal Logistic Regression) =============================
# -------- What predicts confidence ratings? ------------------------------------
# ------------ Prepare conf_data -----------------------------------------------

cat("\n", strrep("=", 80), "\n")
cat("CONFIDENCE RATING MODEL\n")
cat(strrep("=", 80), "\n\n")

conf_data <- combined_data %>%
  fill_stimulus_type(stim_lookup) %>%
  filter(
    old_new == "Old" &
      !is.na(confidence) &
      confidence > 0 &
      !is.na(ret_so_correct) &
      !is.na(time) &
      !is.na(subject) &
      !is.na(stimulusType)
  ) %>%
  mutate(
    confidence = factor(confidence, levels = 1:5, ordered = TRUE),
    stimulusType = factor(stimulusType, levels = c("object", "scene")),
    ret_so_correct = factor(ret_so_correct, levels = c(0, 1), labels = c("incorrect", "correct"))
  )

cat("Confidence data check:\n")
cat("  Observations:", nrow(conf_data), "\n")
cat("  Subjects:", n_distinct(conf_data$subject), "\n")
cat("  Confidence distribution:\n")
print(table(conf_data$confidence))
cat("\n")

cat("Confidence by time:\n")
print(conf_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_conf = mean(as.numeric(confidence)), .groups = "drop"))
cat("\n")

# ------------ Fit conf_model ---------------------------------------------------

cat("Fitting ordinal model: confidence ~ time + stimulusType + ret_so_correct + (1|subject)\n")
cat("Using cumulative link mixed model (probit link)\n\n")

conf_data <- conf_data %>%
  mutate(
    ret_so_correct = factor(ret_so_correct, levels = c("incorrect", "correct"))
  )

conf_model <- clmm(
  confidence ~ time + stimulusType + ret_so_correct + (1|subject),
  data = conf_data,
  link = "probit",
  Hess = TRUE
)

cat("\nModel summary:\n")
print(summary(conf_model))

# Extract coefficients
cat("\nThresholds (cutpoints between confidence levels):\n")
n_thresholds <- length(levels(conf_data$confidence)) - 1
conf_thresholds <- data.frame(
  term = paste0("threshold|", 1:n_thresholds, "|", 2:(n_thresholds + 1)),
  estimate = as.numeric(conf_model$Theta),
  stringsAsFactors = FALSE
)
rownames(conf_thresholds) <- NULL
print(conf_thresholds)

cat("\nPredictor coefficients:\n")
if (length(conf_model$beta) > 0) {
  conf_coefs <- data.frame(
    term = names(conf_model$beta),
    estimate = conf_model$beta,
    stringsAsFactors = FALSE
  )
  tryCatch({
    conf_vcov <- vcov(conf_model)
    se_idx <- which(rownames(conf_vcov) %in% names(conf_model$beta))
    if (length(se_idx) == length(conf_model$beta)) {
      conf_coefs$std.error <- sqrt(diag(conf_vcov)[se_idx])
    }
  }, error = function(e) {
    conf_coefs$std.error <- NA_real_
  })
  conf_coefs <- conf_coefs %>%
    mutate(
      odds_ratio = exp(estimate),
      ci_lower = exp(estimate - 1.96 * std.error),
      ci_upper = exp(estimate + 1.96 * std.error)
    )
  rownames(conf_coefs) <- NULL
  print(conf_coefs)
} else {
  conf_coefs <- data.frame()
  cat("No predictor coefficients\n")
}

# Combine into single output for saving
conf_thresholds_out <- conf_thresholds %>%
  mutate(
    std.error = NA_real_,
    odds_ratio = NA_real_,
    ci_lower = NA_real_,
    ci_upper = NA_real_,
    type = "threshold"
  )
conf_coefs_out <- conf_coefs %>%
  mutate(type = "coefficient") %>%
  select(term, estimate, std.error, odds_ratio, ci_lower, ci_upper, type)

conf_fixed <- rbind(conf_thresholds_out, conf_coefs_out)

# Estimated marginal means
cat("\nEstimated marginal means for confidence:\n")

conf_emm <- emmeans(conf_model, ~ time | stimulusType + ret_so_correct, type = "response")

cat("\nMarginal means by time, task, stimulus, and accuracy:\n")
print(conf_emm)

conf_emm_summary <- summary(conf_emm)
print(conf_emm_summary)

# Pairwise contrasts
cat("\nPairwise contrasts (pre vs post-nap):\n")
conf_contrasts <- pairs(conf_emm)
print(conf_contrasts)

conf_pred_data <- as.data.frame(conf_emm_summary)

# ------------ Create/print conf_distribution_plot ------------------------------

# Plot: Distribution of confidence ratings by time
conf_distribution_plot <- conf_data %>%
  ggplot(aes(x = confidence, fill = time)) +
  geom_bar(position = "dodge") +
  scale_fill_manual(values = TIME_COLORS) +
  facet_wrap(~ stimulusType) +
  labs(
    title = "Distribution of confidence ratings",
    subtitle = "By time, task order, and stimulus type",
    x = "Confidence rating",
    y = "Count",
    fill = "Time"
  ) +
  plot_theme

print(conf_distribution_plot)


# = SCENE/OBJECT REACTION TIME MODEL ============================================
# -------- What predicts scene/object reaction times? ---------------------------
# ------------ Prepare rt_so_data -----------------------------------------------

rt_so_data <- ret_so_summary %>%
  filter(!is.na(all_rt_mean) & all_rt_mean > 0)

cat("Scene/object RT data check:\n")
cat("  Observations:", nrow(rt_so_data), "\n")
cat("  Subjects:", n_distinct(rt_so_data$subject), "\n\n")

# ------------ Fit rt_so_all_model ----------------------------------------------

cat("RT summary (all responses) by time:\n")
print(rt_so_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_rt = mean(all_rt_mean), sd_rt = sd(all_rt_mean), .groups = "drop"))
cat("\n")

cat("Fitting model: all_rt_mean ~ time + (1|subject), family = inverse.gaussian(link='log')\n")
rt_so_all_model <- glmer(
  all_rt_mean ~ time + (1 | subject),
  data = rt_so_data,
  family = inverse.gaussian(link = "log")
)

cat("\nModel summary:\n")
print(summary(rt_so_all_model))

# Fixed effects
cat("\nFixed effects:\n")
rt_so_all_fixed <- tidy(rt_so_all_model, effects = "fixed")
print(rt_so_all_fixed)

# Estimated marginal means (back-transformed to RT scale)
cat("\nEstimated marginal means (RT in seconds):\n")
rt_so_all_emm <- emmeans(rt_so_all_model, ~ time | type = "response")
rt_so_all_emm_rt <- as.data.frame(rt_so_all_emm) %>%
  rename(rt_s = response,
         rt_lower = asymp.LCL,
         rt_upper = asymp.UCL)
print(rt_so_all_emm_rt)

# Pairwise contrasts
cat("\nPairwise contrasts (pre vs post within each task order):\n")
rt_so_all_contrasts <- pairs(rt_so_all_emm, reverse = TRUE)
print(rt_so_all_contrasts)

# -------- What are the RTs for correct responses only? ------------------------
# ------------ Fit rt_so_corr_model ---------------------------------------------

# Filter to subjects with valid correct RT
rt_so_corr_data <- rt_so_data %>%
  filter(!is.na(corr_rt_mean) & corr_rt_mean > 0)

cat("RT summary (correct only) by time:\n")
print(rt_so_corr_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_rt = mean(corr_rt_mean), sd_rt = sd(corr_rt_mean), .groups = "drop"))
cat("\n")

cat("Fitting model: corr_rt_mean ~ time + (1|subject), family = inverse.gaussian(link='log')\n")
rt_so_corr_model <- glmer(
  corr_rt_mean ~ time + (1 | subject),
  data = rt_so_corr_data,
  family = inverse.gaussian(link = "log")
)

cat("\nRT (correct only) model summary:\n")
print(summary(rt_so_corr_model))

# Fixed effects
cat("\nRT (correct only) Fixed effects:\n")
rt_so_corr_fixed <- tidy(rt_so_corr_model, effects = "fixed")
print(rt_so_corr_fixed)

# Estimated marginal means (back-transformed to RT scale)
cat("\nRT (correct only) Estimated marginal means (RT in seconds):\n")
rt_so_corr_emm <- emmeans(rt_so_corr_model, ~ time | type = "response")
rt_so_corr_emm_rt <- as.data.frame(rt_so_corr_emm) %>%
  rename(rt_s = response,
         rt_lower = asymp.LCL,
         rt_upper = asymp.UCL)
print(rt_so_corr_emm_rt)

# Pairwise contrasts
cat("\nRT (correct only) Pairwise contrasts (pre vs post within each task order):\n")
rt_so_corr_contrasts <- pairs(rt_so_corr_emm, reverse = TRUE)
print(rt_so_corr_contrasts)

# ------------ Create/print rt_so_all_marginal_plot -----------------------------

rt_so_all_marginal_plot <- rt_so_all_emm_rt %>%
  ggplot(aes(x = time, y = rt_s)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = rt_lower, ymax = rt_upper),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  labs(
    title = "Scene/Object Reaction Time (All Responses)",
    subtitle = "Estimated marginal means from inverse Gaussian mixed model",
    x = "Time",
    y = "RT (s)",
    fill = "First Task"
  ) +
  plot_theme

print(rt_so_all_marginal_plot)

# ------------ Create/print rt_so_corr_marginal_plot ----------------------------------

rt_so_corr_marginal_plot <- rt_so_corr_emm_rt %>%
  ggplot(aes(x = time, y = rt_s)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = rt_lower, ymax = rt_upper),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  labs(
    title = "Scene/Object Reaction Time (Correct Responses Only)",
    subtitle = "Estimated marginal means from inverse Gaussian mixed model",
    x = "Time",
    y = "RT (s)",
    fill = "First Task"
  ) +
  plot_theme

print(rt_so_corr_marginal_plot)


# = SAVE RESULTS ================================================================

cat("\nSaving results\n\n")

# Save figures
ggsave(file.path(FIGURE_DIR, "so_accuracy_marginal_effects.png"), ret_so_accuracy_marginal_plot,
       width = FIG_WIDTH_WIDE, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_combined_observed_vs_predicted.png"), ret_so_combined_obs_pred_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_combined_ranef_qq.png"), ret_so_combined_ranef_qq_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "conf_distribution.png"), conf_distribution_plot,
       width = FIG_WIDTH_WIDE, height = 8, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_rt_all_marginal.png"), rt_so_all_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_rt_corr_marginal.png"), rt_so_corr_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)

# Save model outputs
write.csv(ret_so_accuracy_fixed, file.path(OUTPUT_DIR, "so_accuracy_model_fixed.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_so_accuracy_emm), file.path(OUTPUT_DIR, "so_accuracy_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_so_accuracy_contrasts), file.path(OUTPUT_DIR, "so_accuracy_contrasts.csv"), row.names = FALSE)
write.csv(ret_so_accuracy_subject, file.path(OUTPUT_DIR, "so_accuracy_data.csv"), row.names = FALSE)

write.csv(ret_so_combined_fixed, file.path(OUTPUT_DIR, "so_combined_model_fixed.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_so_combined_emm), file.path(OUTPUT_DIR, "so_combined_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_so_combined_contrasts), file.path(OUTPUT_DIR, "so_combined_contrasts.csv"), row.names = FALSE)

write.csv(conf_fixed, file.path(OUTPUT_DIR, "conf_model_fixed.csv"), row.names = FALSE)
write.csv(conf_coefs, file.path(OUTPUT_DIR, "conf_coefs.csv"), row.names = FALSE)
write.csv(conf_pred_data, file.path(OUTPUT_DIR, "conf_predictions.csv"), row.names = FALSE)

write.csv(rt_so_all_fixed, file.path(OUTPUT_DIR, "so_rt_all_model_fixed.csv"), row.names = FALSE)
write.csv(rt_so_all_emm_rt, file.path(OUTPUT_DIR, "so_rt_all_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(rt_so_all_contrasts), file.path(OUTPUT_DIR, "so_rt_all_contrasts.csv"), row.names = FALSE)

write.csv(rt_so_corr_fixed, file.path(OUTPUT_DIR, "so_rt_corr_model_fixed.csv"), row.names = FALSE)
write.csv(rt_so_corr_emm_rt, file.path(OUTPUT_DIR, "so_rt_corr_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(rt_so_corr_contrasts), file.path(OUTPUT_DIR, "so_rt_corr_contrasts.csv"), row.names = FALSE)

cat("Saved figures to:", FIGURE_DIR, "\n")
cat("  - so_accuracy_marginal_effects.png\n")
cat("  - so_combined_observed_vs_predicted.png\n")
cat("  - so_combined_ranef_qq.png\n")
cat("  - conf_distribution.png\n")
cat("  - so_rt_all_marginal.png\n")
cat("  - so_rt_corr_marginal.png\n")

cat("\nSaved model outputs to:", OUTPUT_DIR, "\n")
cat("  - so_accuracy_model_fixed.csv\n")
cat("  - so_accuracy_emm.csv\n")
cat("  - so_accuracy_contrasts.csv\n")
cat("  - so_accuracy_data.csv\n")
cat("  - so_combined_model_fixed.csv\n")
cat("  - so_combined_emm.csv\n")
cat("  - so_combined_contrasts.csv\n")
cat("  - conf_model_fixed.csv\n")
cat("  - conf_coefs.csv\n")
cat("  - conf_predictions.csv\n")
cat("  - so_rt_all_model_fixed.csv\n")
cat("  - so_rt_all_emm.csv\n")
cat("  - so_rt_all_contrasts.csv\n")
cat("  - so_rt_corr_model_fixed.csv\n")
cat("  - so_rt_corr_emm.csv\n")
cat("  - so_rt_corr_contrasts.csv\n")

cat("\n", strrep("=", 80), "\n")
cat("RECALL ANALYSIS COMPLETE\n")
cat(strrep("=", 80), "\n\n")