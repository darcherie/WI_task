# ===================== analysis_06_results.R ============================
# = OLD/NEW RECOGNITION ACCURACY ===============================================
# -------- How does old/new recognition accuracy vary by subject? ---------------
# ------------ Create/print ret_on_accuracy_plot -------------------------------

ret_on_accuracy_plot <- ret_on_summary %>%
  mutate(point_shape = ifelse(n_old + n_new == 120, "solid", "empty")) %>%
  ggplot(aes(x = time, y = on_accuracy, colour = subject, group = subject)) +
  geom_point(aes(shape = point_shape), size = POINT_SIZE) +
  geom_line(linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(values = SHAPE_VALUES, guide = "none") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), 
                     limits = c(0.3, 1), 
                     breaks = seq(0.3, 1, 0.1)) +
  labs(
    title = "Old/New recognition accuracy by subject",
    subtitle = "Solid = complete 120 trials; Empty = missing trials",
    x = "Time",
    y = "Accuracy (%)",
    colour = "Subject"
  ) +
  plot_theme

cat("Old/New recognition accuracy plot\n\n")
print(ret_on_accuracy_plot)

# = D-PRIME ====================================================================
# -------- How does recognition sensitivity (d') vary by subject? --------------
# ------------ Create/print dprime_plot ----------------------------------------

dprime_plot <- ret_on_summary %>%
  mutate(point_shape = ifelse(n_old + n_new == 120, "solid", "empty")) %>%
  ggplot(aes(x = time, y = d_prime, colour = subject, group = subject)) +
  geom_point(aes(shape = point_shape), size = POINT_SIZE) +
  geom_line(linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(values = SHAPE_VALUES, guide = "none") +
  scale_y_continuous(breaks = scales::breaks_pretty(n = 8)) +
  labs(
    title = "Recognition sensitivity (d') by subject",
    subtitle = "Solid = complete 120 trials; Empty = missing trials",
    x = "Time",
    y = "d'",
    colour = "Subject"
  ) +
  plot_theme

cat("D' plot\n\n")
print(dprime_plot)

# = SCENE/OBJECT ACCURACY ======================================================
# -------- How does scene/object accuracy vary by subject? ---------------------
# ------------ Create/print ret_so_accuracy_plot -------------------------------

ret_so_accuracy_plot <- ret_so_summary %>%
  mutate(point_shape = ifelse(n_old_trials == 90, "solid", "empty")) %>%
  ggplot(aes(x = time, y = so_accuracy, colour = subject, group = subject)) +
  geom_point(aes(shape = point_shape), size = POINT_SIZE) +
  geom_line(linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(values = SHAPE_VALUES, guide = "none") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0.5, 1)) +
  labs(
    title = "Scene/Object accuracy by subject",
    subtitle = "Solid = complete 90 trials; Empty = missing trials",
    x = "Time",
    y = "Accuracy (%)",
    colour = "Subject"
  ) +
  plot_theme

cat("Scene/Object accuracy plot\n\n")
print(ret_so_accuracy_plot)

# = OLD/NEW ACCURACY DELTA (POST - PRE) ========================================
# -------- How does old/new accuracy change from pre to post? ------------------
# ------------ Create/print ret_on_accuracy_delta_plot -------------------------

ret_on_accuracy_delta_plot <- ret_on_ind_change %>%
  mutate(
    on_accuracy_delta = hit_rate_change,
    point_shape = ifelse(n_old_pre + n_new_pre == 120 & 
                         n_old_post + n_new_post == 120, "solid", "empty")
  ) %>%
  filter(!is.na(on_accuracy_delta)) %>%
  ggplot(aes(x = session, y = on_accuracy_delta, colour = subject)) +
  geom_point(aes(shape = interaction(point_shape)), size = POINT_SIZE) +
  geom_line(aes(group = subject), linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(
    values = SHAPE_DELTA_VALUES,
    labels = c("MSL.solid" = "MSL-first", "WI.solid" = "WI-first"),
    breaks = c("MSL.solid", "WI.solid")
  ) +
  scale_x_discrete(limits = c("1", "2", "3")) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                     breaks = seq(-0.4, 0.4, 0.1)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = REF_LINE_COLOUR) +
  labs(
    title = "Δ Old/New accuracy (post - pre) by subject",
    subtitle = "Solid = complete 240 trials; Empty = incomplete trials",
    x = "Session",
    y = "Accuracy Change (%)",
    colour = "Subject",
    shape = "Task Order"
  ) +
  plot_theme

cat("Old/New accuracy delta plot\n\n")
print(ret_on_accuracy_delta_plot)

# = D' DELTA (POST - PRE) ======================================================
# -------- How does d' change from pre to post? --------------------------------
# ------------ Create/print dprime_delta_plot ----------------------------------

dprime_delta_plot <- ret_on_ind_change %>%
  mutate(
    d_prime_delta = d_prime_change,
    point_shape = ifelse(n_old_pre + n_new_pre == 120 & 
                         n_old_post + n_new_post == 120, "solid", "empty")
  ) %>%
  filter(!is.na(d_prime_delta)) %>%
  ggplot(aes(x = session, y = d_prime_delta, colour = subject)) +
  geom_point(aes(shape = interaction(point_shape)), size = POINT_SIZE) +
  geom_line(aes(group = subject), linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(
    values = SHAPE_DELTA_VALUES,
    labels = c("MSL.solid" = "MSL-first", "WI.solid" = "WI-first"),
    breaks = c("MSL.solid", "WI.solid")
  ) +
  scale_x_discrete(limits = c("1", "2", "3")) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = REF_LINE_COLOUR) +
  labs(
    title = "Δ Recognition sensitivity (d') (post - pre) by subject",
    subtitle = "Diamond = MSL-first; Circle = WI-first; Empty = incomplete trials",
    x = "Session",
    y = "d' Change",
    colour = "Subject",
    shape = "Task Order"
  ) +
  plot_theme

cat("D' delta plot\n\n")
print(dprime_delta_plot)

# = SCENE/OBJECT ACCURACY DELTA (POST - PRE) ===================================
# -------- How does scene/object accuracy change from pre to post? -------------
# ------------ Create/print ret_so_accuracy_delta_plot plot --------------------

ret_so_accuracy_delta_plot <- ret_so_ind_change %>%
  mutate(
    so_accuracy_delta = so_accuracy_change,
    point_shape = ifelse(n_old_trials_pre == 90 & n_old_trials_post == 90, "solid", "empty")
  ) %>%
  filter(!is.na(so_accuracy_delta)) %>%
  ggplot(aes(x = session, y = so_accuracy_delta, colour = subject)) +
  geom_point(aes(shape = interaction(point_shape)), size = POINT_SIZE) +
  geom_line(aes(group = subject), linewidth = LINE_WIDTH, alpha = LINE_ALPHA) +
  scale_color_manual(values = SUBJECT_COLORS) +
  scale_shape_manual(
    values = SHAPE_DELTA_VALUES,
    labels = c("MSL.solid" = "MSL-first", "WI.solid" = "WI-first"),
    breaks = c("MSL.solid", "WI.solid")
  ) +
  scale_x_discrete(limits = c("1", "2", "3")) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                     breaks = seq(-0.4, 0.4, 0.1)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = REF_LINE_COLOUR) +
  labs(
    title = "Δ Scene/Object accuracy (post - pre) by subject",
    subtitle = "Diamond = MSL-first; Circle = WI-first; Empty = incomplete trials",
    x = "Session",
    y = "Accuracy Change (%)",
    colour = "Subject",
    shape = "Task Order"
  ) +
  plot_theme


cat("Scene/Object accuracy delta plot\n\n")
print(ret_so_accuracy_delta_plot)

# = OLD/NEW REACTION TIME DISTRIBUTIONS ========================================
# -------- What are the RT distributions for old/new responses? ----------------
# ------------ Prepare rt_on_data ----------------------------------------------

rt_on_data <- combined_data %>%
  filter(!is.na(old_new) & !is.na(ret_on_rt) & ret_on_rt > 0)

# Calculate RT outlier threshold (mean + 3SD)
rt_mean <- mean(rt_on_data$ret_on_rt, na.rm = TRUE)
rt_sd <- sd(rt_on_data$ret_on_rt, na.rm = TRUE)
rt_cutoff <- rt_mean + 3 * rt_sd
cat("RT statistics:\n")
cat("  Mean:", round(rt_mean, 2), "s\n")
cat("  SD:", round(rt_sd, 2), "s\n")
cat("  3 SD cutoff:", round(rt_cutoff, 2), "s\n")
cat("  Trials excluded:", sum(rt_on_data$ret_on_rt > rt_cutoff), "\n\n")

# Filter out RT outliers
rt_on_data <- rt_on_data %>%
  filter(ret_on_rt <= rt_cutoff)

# ------------ Create/print rt_on_density_plot (all trials) --------------------

# Calculate max density across datasets for consistent y-axis
get_max_density <- function(data, rt_col) {
  subjects <- unique(data$subject)
  max_vals <- sapply(subjects, function(s) {
    rt_vals <- data[[rt_col]][data$subject == s]
    if (length(rt_vals) > 1) {
      max(density(rt_vals)$y)
    } else {
      0
    }
  })
  max(max_vals, na.rm = TRUE)
}

all_trials_max <- get_max_density(rt_on_data, "ret_on_rt")
correct_trials_max <- get_max_density(rt_on_data %>% filter(ret_on_correct == 1), "ret_on_rt")
max_density <- max(all_trials_max, correct_trials_max, na.rm = TRUE)

# Set fixed x-axis range
x_max <- ceiling(rt_cutoff)

# Calculate trial counts per subject
rt_on_all_counts <- rt_on_data %>%
  group_by(subject) %>%
  summarise(n_all = n(), .groups = "drop")

rt_on_corr_counts <- rt_on_data %>%
  filter(ret_on_correct == 1) %>%
  group_by(subject) %>%
  summarise(n_correct = n(), .groups = "drop")

cat("Trial counts per subject:\n")
print(left_join(rt_on_all_counts, rt_on_corr_counts, by = "subject"))
cat("\nOutliers excluded (>3SD):", sum(combined_data$ret_on_rt > rt_cutoff, na.rm = TRUE), "trials\n\n")

rt_on_density_plot <- ggplot(rt_on_data, aes(x = ret_on_rt, fill = subject)) +
  geom_density(linewidth = DENSITY_LINEWIDTH, alpha = DENSITY_ALPHA) +
  facet_wrap(~ subject, ncol = 3) +
  scale_fill_manual(values = SUBJECT_COLORS) +
  scale_x_continuous(limits = c(0, x_max)) +
  scale_y_continuous(limits = c(0, max_density * 1.05)) +
  labs(
    title = "Old/New reaction time distributions by subject (all trials)",
    subtitle = paste0("Combined across sessions (RT outliers >3SD removed, cutoff = ", round(rt_cutoff, 1), "s)"),
    x = "Reaction Time (s)",
    y = "Density"
  ) +
  plot_theme +
  theme(legend.position = "none")

cat("Old/New reaction time density plot\n\n")
print(rt_on_density_plot)

# ------------ Create/print rt_on_corr_density_plot (correct only) -------------

rt_on_corr_data <- rt_on_data %>% 
  filter(ret_on_correct == 1) %>%
  left_join(rt_on_corr_counts, by = "subject")

rt_on_corr_density_plot <- ggplot(rt_on_corr_data, aes(x = ret_on_rt, fill = subject)) +
  geom_density(linewidth = DENSITY_LINEWIDTH, alpha = DENSITY_ALPHA) +
  geom_text(aes(x = x_max * 0.95, y = max_density * 0.95, 
                label = paste0("n=", n_correct)), 
            hjust = 1, vjust = 1, size = 3, colour = "gray30") +
  facet_wrap(~ subject, ncol = 3) +
  scale_fill_manual(values = SUBJECT_COLORS) +
  scale_x_continuous(limits = c(0, x_max)) +
  scale_y_continuous(limits = c(0, max_density * 1.05)) +
  labs(
    title = "Old/New reaction time distributions by subject (correct trials only)",
    subtitle = paste0("Combined across sessions (RT outliers >3SD removed, cutoff = ", round(rt_cutoff, 1), "s)"),
    x = "Reaction Time (s)",
    y = "Density"
  ) +
  plot_theme +
  theme(legend.position = "none")

cat("Old/New correct reaction time density plot\n\n")
print(rt_on_corr_density_plot)

# = SCENE/OBJECT REACTION TIME DISTRIBUTIONS ===================================
# -------- What are the RT distributions for scene/object responses? -----------
# ------------ Prepare rt_so_data -----------------------------------------------

rt_so_data <- combined_data %>%
  filter(!is.na(ret_so_response) & !is.na(ret_so_rt) & ret_so_rt > 0)

# Calculate RT outlier threshold (mean + 3SD)
rt_so_mean <- mean(rt_so_data$ret_so_rt, na.rm = TRUE)
rt_so_sd <- sd(rt_so_data$ret_so_rt, na.rm = TRUE)
rt_so_cutoff <- rt_so_mean + 3 * rt_so_sd
cat("Scene/Object RT statistics:\n")
cat("  Mean:", round(rt_so_mean, 2), "s\n")
cat("  SD:", round(rt_so_sd, 2), "s\n")
cat("  3 SD cutoff:", round(rt_so_cutoff, 2), "s\n")
cat("  Trials excluded:", sum(rt_so_data$ret_so_rt > rt_so_cutoff, na.rm = TRUE), "\n\n")

# Filter out RT outliers
rt_so_data <- rt_so_data %>%
  filter(ret_so_rt <= rt_so_cutoff)

# Set fixed x-axis range
x_max_so <- ceiling(rt_so_cutoff)

# Calculate max density for scene/object RT
rt_so_all_max <- get_max_density(rt_so_data, "ret_so_rt")
rt_so_corr_max <- get_max_density(rt_so_data %>% filter(ret_so_correct == 1), "ret_so_rt")
max_density_so <- max(rt_so_all_max, rt_so_corr_max, na.rm = TRUE)

# Calculate trial counts per subject
rt_so_all_counts <- rt_so_data %>%
  group_by(subject) %>%
  summarise(n_all = n(), .groups = "drop")

rt_so_corr_counts <- rt_so_data %>%
  filter(ret_so_correct == 1) %>%
  group_by(subject) %>%
  summarise(n_correct = n(), .groups = "drop")

cat("Scene/Object trial counts per subject:\n")
print(left_join(rt_so_all_counts, rt_so_corr_counts, by = "subject"))
cat("\n")

# ------------ Create/print rt_so_density_plot (all trials) --------------------

rt_so_density_plot <- ggplot(rt_so_data, aes(x = ret_so_rt, fill = subject)) +
  geom_density(linewidth = DENSITY_LINEWIDTH, alpha = DENSITY_ALPHA) +
  facet_wrap(~ subject, ncol = 3) +
  scale_fill_manual(values = SUBJECT_COLORS) +
  scale_x_continuous(limits = c(0, x_max_so)) +
  scale_y_continuous(limits = c(0, max_density_so * 1.05)) +
  labs(
    title = "Scene/Object reaction time distributions by subject (all trials)",
    subtitle = paste0("Combined across sessions (RT outliers >3SD removed, cutoff = ", round(rt_so_cutoff, 1), "s)"),
    x = "Reaction Time (s)",
    y = "Density"
  ) +
  plot_theme +
  theme(legend.position = "none")

cat("Scene/Object reaction time density plot\n\n")
print(rt_so_density_plot)

# ------------ Create/print rt_so_corr_density_plot (correct only) -------------

rt_so_corr_density_plot <- ggplot(rt_so_data %>% filter(ret_so_correct == 1), 
                                   aes(x = ret_so_rt, fill = subject)) +
  geom_density(linewidth = DENSITY_LINEWIDTH, alpha = DENSITY_ALPHA) +
  facet_wrap(~ subject, ncol = 3) +
  scale_fill_manual(values = SUBJECT_COLORS) +
  scale_x_continuous(limits = c(0, x_max_so)) +
  scale_y_continuous(limits = c(0, max_density_so * 1.05)) +
  labs(
    title = "Scene/Object reaction time distributions by subject (correct trials only)",
    subtitle = paste0("Combined across sessions (RT outliers >3SD removed, cutoff = ", round(rt_so_cutoff, 1), "s)"),
    x = "Reaction Time (s)",
    y = "Density"
  ) +
  plot_theme +
  theme(legend.position = "none")

cat("Scene/Object correct reaction time density plot\n\n")
print(rt_so_corr_density_plot)

# = CONFIDENCE RATING DISTRIBUTION =============================================
# -------- How are confidence ratings distributed by subject? ------------------
# ------------ Prepare conf_data -----------------------------------------------

conf_data <- combined_data %>%
  filter(!is.na(confidence) & confidence > 0) %>%
  mutate(confidence = as.integer(confidence))

# Calculate proportion of each confidence level per subject per time
conf_summary <- conf_data %>%
  group_by(subject, time, confidence) %>%
  summarise(n = n(), .groups = "drop") %>%
  group_by(subject, time) %>%
  mutate(
    total = sum(n),
    prop = n / total
  ) %>%
  ungroup() %>%
  mutate(conf_group = ifelse(time == "pre-nap", confidence, confidence + 5))

# Create colour palette: Purples for pre-nap, yellows for post-nap
pre_colors <- RColorBrewer::brewer.pal(5, "Purples")
post_colors <- c("#FFFFD4", "#FFEC80", "#FFD500", "#FFAA00", "#E68A00")
conf_palette <- c(pre_colors, post_colors)
names(conf_palette) <- as.character(1:10)

# ------------ Create/print conf_plot ------------------------------------------

conf_plot <- ggplot(conf_summary, aes(x = prop, y = time, fill = factor(conf_group))) +
  geom_bar(stat = "identity", position = "stack") +
  facet_grid(subject ~ ., scales = "free_y", space = "free_y", switch = "y") +
  scale_fill_manual(values = conf_palette,
                    name = "Confidence",
                    labels = c("1", "2", "3", "4", "5", "1", "2", "3", "4", "5"),
                    breaks = 1:10) +
  scale_x_continuous(labels = scales::percent_format(accuracy = 1), breaks = seq(0, 1, 0.25)) +
  scale_y_discrete(limits = c("post-nap", "pre-nap"), labels = c("post", "pre")) +
  labs(
    title = "Confidence rating distribution by subject",
    subtitle = "Pre-nap (purple) and post-nap (yellow) - confidence levels 1 (light) to 5 (dark)",
    x = "Proportion of Responses",
    y = "Subject"
  ) +
  plot_theme +
  theme(strip.placement = "outside",
        strip.text.y = element_text(angle = 0, hjust = 0.5, face = "bold"),
        panel.spacing.y = unit(1.5, "lines")) +
  guides(fill = guide_legend(ncol = 2, byrow = FALSE))

print(conf_plot)

# ------------ Create/print conf_so_corr_plot (correct trials only) ------------

conf_so_data <- combined_data %>%
  filter(!is.na(confidence) & confidence > 0 & ret_so_correct == 1) %>%
  mutate(confidence = as.integer(confidence))

conf_so_summary <- conf_so_data %>%
  group_by(subject, time, confidence) %>%
  summarise(n = n(), .groups = "drop") %>%
  group_by(subject, time) %>%
  mutate(
    total = sum(n),
    prop = n / total
  ) %>%
  ungroup() %>%
  mutate(conf_group = ifelse(time == "pre-nap", confidence, confidence + 5))

conf_so_corr_plot <- ggplot(conf_so_summary, aes(x = prop, y = time, fill = factor(conf_group))) +
  geom_bar(stat = "identity", position = "stack") +
  facet_grid(subject ~ ., scales = "free_y", space = "free_y", switch = "y") +
  scale_fill_manual(values = conf_palette,
                    name = "Confidence",
                    labels = c("1", "2", "3", "4", "5", "1", "2", "3", "4", "5"),
                    breaks = 1:10) +
  scale_x_continuous(labels = scales::percent_format(accuracy = 1), breaks = seq(0, 1, 0.25)) +
  scale_y_discrete(limits = c("post-nap", "pre-nap"), labels = c("post", "pre")) +
  labs(
    title = "Confidence rating distribution by subject (correct scene/object responses)",
    subtitle = "Pre-nap (purple) and post-nap (yellow) - confidence levels 1 (light) to 5 (dark)",
    x = "Proportion of Responses",
    y = "Subject"
  ) +
  plot_theme +
  theme(strip.placement = "outside",
        strip.text.y = element_text(angle = 0, hjust = 0.5, face = "bold"),
        panel.spacing.y = unit(1.5, "lines")) +
  guides(fill = guide_legend(ncol = 2, byrow = FALSE))

print(conf_so_corr_plot)

# = SCENE VS OBJECT ACCURACY BY SUBJECT ========================================
# -------- How does scene vs object accuracy compare by subject? ---------------
# ------------ Create/print stim_accuracy_plot ---------------------------------

stim_accuracy_data <- combined_data %>%
  fill_stimulus_type(stim_lookup) %>%
  filter(old_new == "Old" & !is.na(stimulusType) & !is.na(ret_so_correct)) %>%
  group_by(subject, stimulusType) %>%
  summarise(
    n = n(),
    correct = sum(ret_so_correct == 1),
    accuracy = correct / n,
    .groups = "drop"
  ) %>%
  filter(!is.na(stimulusType))

stim_accuracy_plot <- ggplot(stim_accuracy_data, aes(x = subject, y = accuracy, fill = stimulusType)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  scale_fill_manual(values = STIMULUS_COLORS, name = "Stimulus Type") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), 
                     limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(
    title = "Scene vs Object accuracy by subject",
    subtitle = "Proportion correct for scene and object trials",
    x = "Subject",
    y = "Accuracy (%)"
  ) +
  plot_theme +
  theme(legend.position = "top")

cat("Scene vs Object accuracy by subject\n\n")
print(stim_accuracy_plot)

# = SAVE OUTPUTS ===============================================================

cat("\nSaving figures\n\n")

fig_width <- 7
fig_height <- 6

ggsave(file.path(FIGURE_DIR, "on_accuracy_by_subject.png"), ret_on_accuracy_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "dprime_by_subject.png"), dprime_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_accuracy_by_subject.png"), ret_so_accuracy_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_accuracy_delta.png"), ret_on_accuracy_delta_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "dprime_delta.png"), dprime_delta_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_accuracy_delta.png"), ret_so_accuracy_delta_plot,
       width = fig_width, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_rt_density.png"), rt_on_density_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "on_rt_density_correct.png"), rt_on_corr_density_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_rt_density.png"), rt_so_density_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "so_rt_density_correct.png"), rt_so_corr_density_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "confidence_distribution.png"), conf_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "confidence_distribution_so.png"), conf_so_corr_plot,
       width = 10, height = fig_height, dpi = 300)
ggsave(file.path(FIGURE_DIR, "stim_accuracy_by_subject.png"), stim_accuracy_plot,
       width = fig_width, height = fig_height, dpi = 300)

cat("Saved figures to:", FIGURE_DIR, "\n")
cat("  - on_accuracy_by_subject.png\n")
cat("  - dprime_by_subject.png\n")
cat("  - so_accuracy_by_subject.png\n")
cat("  - on_accuracy_delta.png\n")
cat("  - dprime_delta.png\n")
cat("  - so_accuracy_delta.png\n")
cat("  - on_rt_density.png\n")
cat("  - on_rt_density_correct.png\n")
cat("  - so_rt_density.png\n")
cat("  - so_rt_density_correct.png\n")
cat("  - confidence_distribution.png\n")
cat("  - confidence_distribution_so.png\n")
cat("  - stim_accuracy_by_subject.png\n")

cat("\n", strrep("=", 80), "\n")
cat("RAW RESULTS PLOTS COMPLETE\n")
cat(strrep("=", 80), "\n\n")