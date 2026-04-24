# ===================== analysis_04_memory_change.R ======================
# = POST-PRE COMPARISON ========================================================
# -------- How does old/new recognition change from pre to post? ---------------
# ------------ Create/print ret_on_ind_change DF -------------------------------

ret_on_ind_change <- ret_on_summary %>%
  group_by(subject) %>%
  filter(n_distinct(time) == 2) %>%
  ungroup() %>%
  mutate(time = ifelse(time == "pre-nap", "pre", "post")) %>%
  select(subject, session, time, hit_rate, fa_rate, d_prime, n_old, n_new) %>%
  pivot_wider(
    id_cols = c(subject, session),
    names_from = time,
    values_from = c(hit_rate, fa_rate, d_prime, n_old, n_new),
    names_sep = "_"
  ) %>%
  mutate(
    hit_rate_change = hit_rate_post - hit_rate_pre,
    fa_rate_change = fa_rate_post - fa_rate_pre,
    d_prime_change = d_prime_post - d_prime_pre
  )

cat("Old/New recognition change:\n")
print(ret_on_ind_change)
cat("\n")

# -------- How does scene/object accuracy change from pre to post? -------------
# ------------ Create/print ret_so_ind_change DF -------------------------------

ret_so_ind_change <- ret_so_summary %>%
  group_by(subject) %>%
  filter(n_distinct(time) == 2) %>%
  ungroup() %>%
  mutate(time = ifelse(time == "pre-nap", "pre", "post")) %>%
  select(subject, session, time, so_accuracy, n_old, n_old_trials) %>%
  pivot_wider(
    id_cols = c(subject, session),
    names_from = time,
    values_from = c(so_accuracy, n_old, n_old_trials),
    names_sep = "_"
  ) %>%
  mutate(
    so_accuracy_change = so_accuracy_post - so_accuracy_pre
  )

cat("Scene/Object accuracy change (post - pre):\n")
print(ret_so_ind_change)
cat("\n")

# = GROUP-LEVEL CHANGE SUMMARIES ===============================================
# -------- What is the group-level old/new recognition change? ---
# ------------ Create/print ret_on_group_change DF -----------------------------

ret_on_group_change <- ret_on_ind_change %>%
  group_by(subject) %>%
  summarise(
    n = n(),
    hit_pre = mean(hit_rate_pre, na.rm = TRUE),
    hit_post = mean(hit_rate_post, na.rm = TRUE),
    hit_change = mean(hit_rate_change, na.rm = TRUE),
    hit_change_sd = sd(hit_rate_change, na.rm = TRUE),
    fa_pre = mean(fa_rate_pre, na.rm = TRUE),
    fa_post = mean(fa_rate_post, na.rm = TRUE),
    fa_change = mean(fa_rate_change, na.rm = TRUE),
    d_pre = mean(d_prime_pre, na.rm = TRUE),
    d_post = mean(d_prime_post, na.rm = TRUE),
    d_change = mean(d_prime_change, na.rm = TRUE),
    d_change_sd = sd(d_prime_change, na.rm = TRUE),
    .groups = "drop"
  )

cat("Old/New recognition change:\n")
print(ret_on_group_change)
cat("\n")

# -------- What is the group-level scene/object accuracy change? --
# ------------ Create/print ret_so_group_change DF -------------------------------

ret_so_group_change <- ret_so_ind_change %>%
  group_by(subject) %>%
  summarise(
    n = n(),
    so_pre = mean(so_accuracy_pre, na.rm = TRUE),
    so_post = mean(so_accuracy_post, na.rm = TRUE),
    so_change = mean(so_accuracy_change, na.rm = TRUE),
    so_change_sd = sd(so_accuracy_change, na.rm = TRUE),
    .groups = "drop"
  )

cat("Scene/Object accuracy change:\n")
print(ret_so_group_change)
cat("\n")

# = HIT AND FALSE ALARM RATE CHANGES ===========================================
# -------- How do hit rates change from pre to post? ---------------------------
# ------------ Create/print hit_rate_change DF ---------------------------------

hit_rate_change <- combined_data %>%
  filter(old_new == "Old" & !is.na(ret_on_correct) ) %>%
  group_by(subject, time) %>%
  summarise(hit_rate = mean(ret_on_correct), .groups = "drop") %>%
  pivot_wider(names_from = time, values_from = hit_rate) %>%
  mutate(hit_rate_change = `post-nap` - `pre-nap`) %>%
  select(subject, hit_rate_change)

cat("Hit rate change by subject:\n")
print(hit_rate_change)
cat("\n")

# -------- How do false alarm rates change from pre to post? -------------------
# ------------ Create/print fa_rate_change DF ------------------------------------

fa_rate_change <- combined_data %>%
  filter(old_new == "New" & !is.na(ret_on_correct) ) %>%
  group_by(subject, time) %>%
  summarise(fa_rate = mean(ret_on_correct == 0), .groups = "drop") %>%
  pivot_wider(names_from = time, values_from = fa_rate) %>%
  mutate(fa_rate_change = `post-nap` - `pre-nap`) %>%
  select(subject, fa_rate_change)

cat("False alarm rate change by subject:\n")
print(fa_rate_change)
cat("\n")

# -------- How many false alarms does each subject make? -----------------------
# ------------ Create/print fa_counts DF ----------------------------------------

fa_counts <- combined_data %>%
  filter(old_new == "New" & !is.na(ret_on_correct) ) %>%
  group_by(subject, time) %>%
  summarise(
    n_foils = n(),
    n_fa = sum(ret_on_correct == 0),
    .groups = "drop"
  ) %>%
  pivot_wider(names_from = time, values_from = c(n_foils, n_fa)) %>%
  mutate(n_fa_total = `n_fa_pre-nap` + `n_fa_post-nap`) %>%
  rename(
    n_foils_pre = `n_foils_pre-nap`,
    n_foils_post = `n_foils_post-nap`,
    n_fa_pre = `n_fa_pre-nap`,
    n_fa_post = `n_fa_post-nap`
  ) %>%
  select(subject, n_foils_pre, n_foils_post, n_fa_pre, n_fa_post, n_fa_total)

cat("False alarm counts by subject:\n")
print(fa_counts)
cat("\n")

# = STIMULI-LEVEL CHANGES ======================================================
# -------- Which words are maintained, gained, or lost (Old/New)? --------------
# ------------ Create/print retention_word DF ----------------------------------

retention_word <- combined_data %>%
  filter(old_new == "Old" & !is.na(word) & !is.na(ret_on_correct)) %>%
  group_by(subject, session, word) %>%
  filter("pre-nap" %in% time & "post-nap" %in% time) %>%
  filter(n_distinct(time) == 2) %>%
  ungroup() %>%
  select(subject, session, word, time, ret_on_correct) %>%
  mutate(time = ifelse(time == "pre-nap", "pre", "post")) %>%
  pivot_wider(
    id_cols = c(subject, session, word),
    names_from = time,
    values_from = ret_on_correct,
    names_sep = "_"
  ) %>%
  filter(!is.na(pre) & !is.na(post)) %>%
  mutate(
    retention = case_when(
      pre == 1 & post == 1 ~ "maintained",
      pre == 0 & post == 1 ~ "gained",
      pre == 1 & post == 0 ~ "lost",
      pre == 0 & post == 0 ~ "never"
    )
  ) %>%
  group_by(retention) %>%
  summarise(n = n(), .groups = "drop") %>%
  complete(retention, fill = list(n = 0)) %>%
  group_by(subject) %>%
  mutate(prop = n / sum(n))

cat("Word retention patterns:\n")
print(retention_word %>% pivot_wider(names_from = retention, values_from = c(n, prop)))
cat("\n")

# -------- How does each individual's word retention pattern look? -------------
# ------------ Create/print retention_word_ind DF ------------------------------

retention_word_ind <- combined_data %>%
  filter(old_new == "Old" & !is.na(word) & !is.na(ret_on_correct)) %>%
  group_by(subject, session, word) %>%
  filter("pre-nap" %in% time & "post-nap" %in% time) %>%
  filter(n_distinct(time) == 2) %>%
  ungroup() %>%
  select(subject, session, word, time, ret_on_correct) %>%
  mutate(time = ifelse(time == "pre-nap", "pre", "post")) %>%
  pivot_wider(
    id_cols = c(subject, session, word),
    names_from = time,
    values_from = ret_on_correct,
    names_sep = "_"
  ) %>%
  filter(!is.na(pre) & !is.na(post)) %>%
  mutate(
    retention = case_when(
      pre == 1 & post == 1 ~ "maintained",
      pre == 0 & post == 1 ~ "gained",
      pre == 1 & post == 0 ~ "lost",
      pre == 0 & post == 0 ~ "never"
    )
  ) %>%
  count(subject, retention) %>%
  complete(subject, retention, fill = list(n = 0)) %>%
  pivot_wider(names_from = retention, values_from = n, values_fill = 0) %>%
  left_join(hit_rate_change, by = c("subject")) %>%
  left_join(fa_rate_change, by = c("subject")) %>%
  left_join(fa_counts, by = c("subject")) %>%
  select(subject, maintained, gained, lost, never, hit_rate_change, fa_rate_change, n_fa_pre, n_fa_post, n_fa_total) %>%
  rename(hit_rate = hit_rate_change, fa_rate = fa_rate_change)

cat("Word retention by subject with rate changes and FA counts:\n")
print(retention_word_ind)
cat("\n")

# -------- Which images are maintained, gained, or lost (Scene/Object)? --------
# ------------ Create/print retention_image DF ----------------------------------

retention_image <- combined_data %>%
  filter(old_new == "Old" & !is.na(word) & !is.na(ret_so_correct)) %>%
  group_by(subject, session, word) %>%
  filter("pre-nap" %in% time & "post-nap" %in% time) %>%
  filter(n_distinct(time) == 2) %>%
  ungroup() %>%
  select(subject, session, word, time, ret_so_correct) %>%
  mutate(time = ifelse(time == "pre-nap", "pre", "post")) %>%
  pivot_wider(
    id_cols = c(subject, session, word),
    names_from = time,
    values_from = ret_so_correct,
    names_sep = "_"
  ) %>%
  filter(!is.na(pre) & !is.na(post)) %>%
  mutate(
    retention = case_when(
      pre == 1 & post == 1 ~ "maintained",
      pre == 0 & post == 1 ~ "gained",
      pre == 1 & post == 0 ~ "lost",
      pre == 0 & post == 0 ~ "never"
    )
  ) %>%
  group_by(retention) %>%
  summarise(n = n(), .groups = "drop") %>%
  complete(retention, fill = list(n = 0)) %>%
  group_by(subject) %>%
  mutate(prop = n / sum(n))

cat("Image retention patterns:\n")
print(retention_image %>% pivot_wider(names_from = retention, values_from = c(n, prop)))
cat("\n")

# = SAVE OUTPUTS ===============================================================

write.csv(ret_on_group_change, file.path(OUTPUT_DIR, "ret_on_group_change.csv"), row.names = FALSE)
write.csv(ret_so_group_change, file.path(OUTPUT_DIR, "ret_so_group_change.csv"), row.names = FALSE)
write.csv(ret_on_ind_change, file.path(OUTPUT_DIR, "ret_on_ind_change.csv"), row.names = FALSE)
write.csv(ret_so_ind_change, file.path(OUTPUT_DIR, "ret_so_ind_change.csv"), row.names = FALSE)
write.csv(retention_image, file.path(OUTPUT_DIR, "image_retention.csv"), row.names = FALSE)
write.csv(retention_word, file.path(OUTPUT_DIR, "word_retention.csv"), row.names = FALSE)
write.csv(retention_word_ind, file.path(OUTPUT_DIR, "word_retention_ind.csv"), row.names = FALSE)

cat("Saved outputs to:", OUTPUT_DIR, "\n")
cat("  - ret_on_group_change.csv\n")
cat("  - ret_so_group_change.csv\n")
cat("  - ret_on_ind_change.csv\n")
cat("  - ret_so_ind_change.csv\n")
cat("  - image_retention.csv\n")
cat("  - word_retention.csv\n")
cat("  - word_retention_ind.csv\n")

cat("\n", strrep("=", 80), "\n")
cat("MEMORY CHANGE ANALYSIS COMPLETE\n")
cat(strrep("=", 80), "\n\n")