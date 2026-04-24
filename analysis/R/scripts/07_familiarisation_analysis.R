# =============== analysis_07_familiarisation_analysis.R =================
# = FAMILIARISATION ANALYSIS ===================================================
# -------- What predicts old/new recognition accuracy? -------------------------
# ------------ Prepare on_accuracy_data ----------------------------------------

on_accuracy_data <- combined_data %>%
  filter(!is.na(ret_on_correct) & !is.na(time) & !is.na(subject)) %>%
  mutate(ret_on_correct = as.integer(ret_on_correct))

cat("Old/New Data check:\n")
cat("Number of trials:", nrow(on_accuracy_data), "\n")
cat("Number of subjects:", n_distinct(on_accuracy_data$subject), "\n\n")

# ------------ Fit ret_on_accuracy_model ----------------------------------

ret_on_accuracy_model <- glmer(
  ret_on_correct ~ time + (1|subject),
  data = on_accuracy_data,
  family = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa")
)

cat("\nOld/New accuracy model summary:\n")
print(summary(ret_on_accuracy_model))

# Fixed effects (odds ratios)
cat("\nOld/New accuracy model Fixed effects (odds ratios):\n")
ret_on_accuracy_fixed <- tidy(ret_on_accuracy_model, effects = "fixed", exponentiate = TRUE)
print(ret_on_accuracy_fixed)

# Estimated marginal means
cat("\nOld/New accuracy model Estimated marginal means (accuracy):\n")
ret_on_accuracy_emm <- emmeans(ret_on_accuracy_model, ~ time | type = "response")
print(ret_on_accuracy_emm)

# Pairwise contrasts
cat("\nOld/New accuracy model Pairwise contrasts (pre vs post within each task order):\n")
ret_on_accuracy_contrasts <- pairs(ret_on_accuracy_emm, reverse = TRUE)
print(ret_on_accuracy_contrasts)

# ------------ Create/print ret_on_accuracy_obs_pred_plot ----------------------

# Add predicted values to data
on_accuracy_data <- on_accuracy_data %>%
  mutate(
    pred_marginal = predict(ret_on_accuracy_model, type = "response", re.form = NA),
    pred_conditional = predict(ret_on_accuracy_model, type = "response", re.form = NULL)
  )

ret_on_accuracy_obs_pred_plot <- on_accuracy_data %>%
  group_by(subject, time) %>%
  summarise(
    observed = mean(ret_on_correct),
    predicted = first(pred_conditional),
    .groups = "drop"
  ) %>%
  ggplot(aes(x = observed, y = predicted, colour = time)) +
  geom_point(size = POINT_SIZE) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = REF_LINE_COLOUR) +
  facet_wrap(~ time) +
  scale_color_manual(values = TIME_COLORS) +
  labs(
    title = "Model fit: Observed vs predicted accuracy by subject",
    subtitle = "Above line = model overestimated subject performance; Below = underestimated",
    x = "Observed Accuracy",
    y = "Predicted Accuracy (conditional)"
  ) +
  coord_fixed(ratio = 1, xlim = c(0, 1), ylim = c(0, 1)) +
  plot_theme

print(ret_on_accuracy_obs_pred_plot)

# ------------ Create/print ret_on_accuracy_marginal_plot ----------------------

ret_on_accuracy_marginal_plot <- as.data.frame(ret_on_accuracy_emm) %>%
  ggplot(aes(x = time, y = prob)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = asymp.LCL, ymax = asymp.UCL),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  labs(
    title = "Overall old/new recognition accuracy",
    subtitle = "Estimated marginal means from mixed model",
    x = "Time",
    y = "Probability of accurate response",
    fill = "First Task"
  ) +
  plot_theme

print(ret_on_accuracy_marginal_plot)

# ------------ Create/print ret_on_accuracy_ranef_qq_plot ----------------------

ret_on_accuracy_ranef_df <- ranef(ret_on_accuracy_model)$subject %>%
  as.data.frame() %>%
  tibble::rownames_to_column("subject") %>%
  rename(intercept = `(Intercept)`) %>%
  mutate(subject = factor(subject))

qq_coords <- qqnorm(ret_on_accuracy_ranef_df$intercept, plot.it = FALSE)
ret_on_accuracy_ranef_df$theoretical <- qq_coords$x
ret_on_accuracy_ranef_df$sample <- qq_coords$y

# Reorder subject by sample quantile (descending)
ret_on_accuracy_ranef_df <- ret_on_accuracy_ranef_df %>%
  mutate(subject = factor(subject, levels = subject[order(-sample)]))

# Calculate Q-Q line parameters
y_quantiles <- quantile(ret_on_accuracy_ranef_df$intercept, c(0.25, 0.75))
x_quantiles <- qnorm(c(0.25, 0.75))
qq_slope <- diff(y_quantiles) / diff(x_quantiles)
qq_intercept <- y_quantiles[1] - qq_slope * x_quantiles[1]

ret_on_accuracy_ranef_qq_plot <- ggplot(ret_on_accuracy_ranef_df, aes(x = theoretical, y = sample, color = subject)) +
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

print(ret_on_accuracy_ranef_qq_plot)


# = d' MODEL ===================================================================
# -------- What predicts recognition sensitivity (d')? -------------------------
# ------------ Prepare dprime_data ---------------------------------------------

dprime_data <- ret_on_summary %>%
  filter(!is.na(d_prime) & is.finite(d_prime))

cat("d' data check:\n")
cat("  Observations:", nrow(dprime_data), "\n")
cat("  Subjects:", n_distinct(dprime_data$subject), "\n\n")

cat("d' summary by time:\n")
print(dprime_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_d = mean(d_prime), sd_d = sd(d_prime), .groups = "drop"))
cat("\n")

# ------------ Fit dprime_model for task order ---------------------------------

dprime_model <- lmer(
  d_prime ~ time + (1|subject),
  data = dprime_data,
  REML = FALSE
)

cat("\nModel summary:\n")
print(summary(dprime_model))

# Fixed effects
cat("\nFixed effects:\n")
dprime_fixed <- tidy(dprime_model, effects = "fixed")
print(dprime_fixed)

# Estimated marginal means
cat("\nEstimated marginal means (d'):\n")
dprime_emm <- emmeans(dprime_model, ~ time)
print(dprime_emm)

# Pairwise contrasts
cat("\nPairwise contrasts (pre vs post within each task order):\n")
dprime_contrasts <- pairs(dprime_emm, reverse = TRUE)
print(dprime_contrasts)


# Add predicted values to data
dprime_data <- dprime_data %>%
  mutate(pred_conditional = predict(dprime_model, re.form = NULL))

# Prepare marginal means data for plots
dprime_emm_df <- as.data.frame(dprime_emm)

# ------------ Fit dprime_model for session ------------------------------------

dprime_model2 <- lmer(
  d_prime ~ time * session + (1|subject),
  data = dprime_data,
  REML = FALSE
)

cat("\nModel summary:\n")
print(summary(dprime_model2))

# Fixed effects
cat("\nFixed effects:\n")
dprime_fixed2 <- tidy(dprime_model2, effects = "fixed")
print(dprime_fixed2)

# Estimated marginal means
cat("\nEstimated marginal means (d'):\n")
dprime_emm2 <- emmeans(dprime_model2, ~ time | session)
print(dprime_emm2)

# Pairwise contrasts
cat("\nPairwise contrasts (pre vs post within each session):\n")
dprime_contrasts2 <- pairs(dprime_emm2, reverse = TRUE)
print(dprime_contrasts2)


# ------------ Create/print dprime_marginal_plot -------------------------------

ret_on_dprime_marginal_plot <- dprime_emm_df %>%
  ggplot(aes(x = time, y = emmean)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = lower.CL, ymax = upper.CL),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  geom_hline(yintercept = 0, linetype = "dashed", color = REF_LINE_COLOUR) +
  labs(
    title = "d' (Recognition Sensitivity)",
    subtitle = "Estimated marginal means from linear mixed model",
    x = "Time",
    y = "d'",
    fill = "First Task"
  ) +
  plot_theme

print(ret_on_dprime_marginal_plot)

# ------------ Create/print dprime_resid_qq_plot -------------------------------

ret_on_dprime_resid_qq_plot <- ggplot(data.frame(residuals = resid(dprime_model)), aes(sample = residuals)) +
  stat_qq() +
  stat_qq_line(color = "red") +
  labs(
    title = "Normal Q-Q plot for d' model residuals",
    subtitle = "Points should fall along the diagonal line for normal residuals",
    x = "Theoretical quantiles",
    y = "Sample quantiles"
  ) +
  plot_theme

print(ret_on_dprime_resid_qq_plot)

# ------------ Create/print dprime_ranef_qq_plot -------------------------------

dprime_ranef_df <- ranef(dprime_model)$subject %>%
  as.data.frame() %>%
  tibble::rownames_to_column("subject") %>%
  rename(intercept = `(Intercept)`) %>%
  mutate(subject = factor(subject))

# Calculate Q-Q coordinates using base R
qq_coords <- qqnorm(dprime_ranef_df$intercept, plot.it = FALSE)
dprime_ranef_df$theoretical <- qq_coords$x
dprime_ranef_df$sample <- qq_coords$y

# Reorder subject by sample quantile (descending) for legend ordering
dprime_ranef_df <- dprime_ranef_df %>%
  mutate(subject = factor(subject, levels = subject[order(-sample)]))

# Calculate Q-Q line parameters (line through Q1 and Q3)
y_quantiles <- quantile(dprime_ranef_df$intercept, c(0.25, 0.75))
x_quantiles <- qnorm(c(0.25, 0.75))
qq_slope <- diff(y_quantiles) / diff(x_quantiles)
qq_intercept <- y_quantiles[1] - qq_slope * x_quantiles[1]

ret_on_dprime_ranef_qq_plot <- ggplot(dprime_ranef_df, aes(x = theoretical, y = sample, color = subject)) +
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

print(ret_on_dprime_ranef_qq_plot)


# = OLD/NEW REACTION TIME MODEL ================================================
# -------- What predicts old/new reaction times? -------------------------------
# ------------ Prepare rt_on_data ----------------------------------------------

rt_on_data <- ret_on_summary %>%
  filter(!is.na(all_rt_mean) & all_rt_mean > 0)

cat("Old/new RT data check:\n")
cat("  Observations:", nrow(rt_on_data), "\n")
cat("  Subjects:", n_distinct(rt_on_data$subject), "\n\n")

# ------------ Fit ret_on_rt_all_model -----------------------------------------

cat("RT summary (all responses) by time:\n")
print(rt_on_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_rt = mean(all_rt_mean), sd_rt = sd(all_rt_mean), .groups = "drop"))
cat("\n")

cat("Fitting model: all_rt_mean ~ time + (1|subject), family = inverse.gaussian(link='log')\n")

rt_on_all_model <- glmer(
  all_rt_mean ~ time + (1 | subject),
  data = rt_on_data,
  family = inverse.gaussian(link = "log")
)

cat("\nModel summary:\n")
print(summary(rt_on_all_model))

# Fixed effects
cat("\nFixed effects:\n")
rt_on_all_fixed <- tidy(rt_on_all_model, effects = "fixed")
print(rt_on_all_fixed)

# Estimated marginal means (back-transformed to RT scale)
cat("\nEstimated marginal means (RT in seconds):\n")
rt_on_all_emm <- emmeans(rt_on_all_model, ~ time | type = "response")
rt_on_all_emm_rt <- as.data.frame(rt_on_all_emm) %>%
  rename(rt_s = response,
         rt_lower = asymp.LCL,
         rt_upper = asymp.UCL)
print(rt_on_all_emm_rt)

# Pairwise contrasts
cat("\nPairwise contrasts (pre vs post within each task order):\n")
rt_on_all_contrasts <- pairs(rt_on_all_emm, reverse = TRUE)
print(rt_on_all_contrasts)

# -------- What are the RTs for correct responses only? ------------------------
# ------------ Fit ret_on_rt_corr_model ----------------------------------------

# Filter to subjects with valid correct RT
rt_on_corr_data <- rt_on_data %>%
  filter(!is.na(corr_rt_mean) & corr_rt_mean > 0)

cat("RT summary (correct only) by time:\n")
print(rt_on_corr_data %>%
        group_by(time) %>%
        summarise(n = n(), mean_rt = mean(corr_rt_mean), sd_rt = sd(corr_rt_mean), .groups = "drop"))
cat("\n")

cat("Fitting model: corr_rt_mean ~ time + (1|subject), family = inverse.gaussian(link='log')\n")
rt_on_corr_model <- glmer(
  corr_rt_mean ~ time + (1 | subject),
  data = rt_on_corr_data,
  family = inverse.gaussian(link = "log")
)

cat("\nRT (correct only) model summary:\n")
print(summary(rt_on_corr_model))

# Fixed effects
cat("\nRT (correct only) Fixed effects:\n")
rt_on_corr_fixed <- tidy(rt_on_corr_model, effects = "fixed")
print(rt_on_corr_fixed)

# Estimated marginal means (back-transformed to RT scale)
cat("\nRT (correct only) Estimated marginal means (RT in seconds):\n")
rt_on_corr_emm <- emmeans(rt_on_corr_model, ~ time | type = "response")
rt_on_corr_emm_rt <- as.data.frame(rt_on_corr_emm) %>%
  rename(rt_s = response,
         rt_lower = asymp.LCL,
         rt_upper = asymp.UCL)
print(rt_on_corr_emm_rt)

# Pairwise contrasts
cat("\nRT (correct only) Pairwise contrasts (pre vs post within each task order):\n")
rt_on_corr_contrasts <- pairs(rt_on_corr_emm, reverse = TRUE)
print(rt_on_corr_contrasts)

# ------------ Create/print rt_on_all_marginal_plot ----------------------------

rt_on_all_marginal_plot <- rt_on_all_emm_rt %>%
  ggplot(aes(x = time, y = rt_s)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = rt_lower, ymax = rt_upper),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  labs(
    title = "Reaction Time (All Responses)",
    subtitle = "Estimated marginal means from inverse Gaussian mixed model",
    x = "Time",
    y = "RT (s)",
    fill = "First Task"
  ) +
  plot_theme

print(rt_on_all_marginal_plot)

# ------------ Create/print rt_on_corr_marginal_plot ----------------------------------
rt_on_corr_marginal_plot <- rt_on_corr_emm_rt %>%
  ggplot(aes(x = time, y = rt_s)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.9), width = 0.7) +
  geom_errorbar(aes(ymin = rt_lower, ymax = rt_upper),
                  position = position_dodge(width = 0.9), width = 0.2) +
  scale_fill_manual(values = TASK_COLORS) +
  labs(
    title = "Reaction Time (Correct Responses Only)",
    subtitle = "Estimated marginal means from inverse Gaussian mixed model",
    x = "Time",
    y = "RT (s)",
    fill = "First Task"
  ) +
  plot_theme

print(rt_on_corr_marginal_plot)


# = SAVE OUTPUTS ================================================================

cat("\nSaving results\n\n")

# Save figures
ggsave(file.path(FIGURE_DIR, "on_accuracy_obs_pred.png"), ret_on_accuracy_obs_pred_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_accuracy_marginal.png"), ret_on_accuracy_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_accuracy_ranef_qq.png"), ret_on_accuracy_ranef_qq_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_dprime_marginal.png"), ret_on_dprime_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_dprime_resid_qq.png"), ret_on_dprime_resid_qq_plot,
       width = 6, height = 6, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_dprime_ranef_qq.png"), ret_on_dprime_ranef_qq_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_rt_all_marginal.png"), rt_on_all_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_rt_corr_marginal.png"), rt_on_corr_marginal_plot,
       width = FIG_WIDTH, height = FIG_HEIGHT, dpi = 300)

# Save model outputs
write.csv(ret_on_accuracy_fixed, file.path(OUTPUT_DIR, "on_accuracy_model_fixed.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_on_accuracy_emm), file.path(OUTPUT_DIR, "on_accuracy_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(ret_on_accuracy_contrasts), file.path(OUTPUT_DIR, "on_accuracy_contrasts.csv"), row.names = FALSE)

write.csv(dprime_fixed, file.path(OUTPUT_DIR, "on_dprime_model_fixed.csv"), row.names = FALSE)
write.csv(as.data.frame(dprime_emm), file.path(OUTPUT_DIR, "on_dprime_emm.csv"), row.names = FALSE)
write.csv(as.data.frame(dprime_contrasts), file.path(OUTPUT_DIR, "on_dprime_contrasts.csv"), row.names = FALSE)
write.csv(dprime_data, file.path(OUTPUT_DIR, "on_dprime_data.csv"), row.names = FALSE)

write.csv(rt_on_all_fixed, file.path(OUTPUT_DIR, "on_rt_all_model_fixed.csv"), row.names = FALSE)
write.csv(rt_on_all_emm_rt, file.path(OUTPUT_DIR, "on_rt_all_emm.csv"), row.names = FALSE)
write.csv(rt_on_corr_fixed, file.path(OUTPUT_DIR, "on_rt_corr_model_fixed.csv"), row.names = FALSE)
write.csv(rt_on_corr_emm_rt, file.path(OUTPUT_DIR, "on_rt_corr_emm.csv"), row.names = FALSE)

cat("Saved figures to:", FIGURE_DIR, "\n")
cat("  - on_accuracy_obs_pred.png\n")
cat("  - on_accuracy_marginal.png\n")
cat("  - on_accuracy_ranef_qq.png\n")
cat("  - on_dprime_marginal.png\n")
cat("  - on_dprime_resid_qq.png\n")
cat("  - on_dprime_ranef_qq.png\n")
cat("  - on_rt_all_marginal.png\n")
cat("  - on_rt_corr_marginal.png\n")

cat("\nSaved model outputs to:", OUTPUT_DIR, "\n")
cat("  - on_accuracy_model_fixed.csv\n")
cat("  - on_accuracy_emm.csv\n")
cat("  - on_accuracy_contrasts.csv\n")
cat("  - on_dprime_model_fixed.csv\n")
cat("  - on_dprime_emm.csv\n")
cat("  - on_dprime_contrasts.csv\n")
cat("  - on_dprime_data.csv\n")
cat("  - on_rt_all_model_fixed.csv\n")
cat("  - on_rt_all_emm.csv\n")
cat("  - on_rt_corr_model_fixed.csv\n")
cat("  - on_rt_corr_emm.csv\n")

cat("\n", strrep("=", 80), "\n")
cat("FAMILIARISATION ANALYSIS COMPLETE\n")
cat(strrep("=", 80), "\n\n")