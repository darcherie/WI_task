# ===================== analysis_01_data_loading.R =======================
# = LOAD PRE-SLEEP AND POST-SLEEP DATA FILES ===================================
# -------- Verify data files exist ---------------------------------------------

data_files <- c("Participants_pre_sleep_data.csv", "Participants_post_sleep_data.csv")
for (f in data_files) {
  if (!file.exists(file.path(DATA_DIR, f))) {
    stop("Cannot find data file: ", file.path(DATA_DIR, f), "\n",
         "Please add your combined data to:", DATA_DIR)
  }
}

# -------- Set filenames and paths ---------------------------------------------

# Rename files
pre_file <- "Participants_pre_sleep_data.csv"
post_file <- "Participants_post_sleep_data.csv"

# Full paths
pre_path <- file.path(DATA_DIR, pre_file)
post_path <- file.path(DATA_DIR, post_file)

# -------- Read CSVs -----------------------------------------------------------

pre_data <- read_csv(pre_path, show_col_types = FALSE)
post_data <- read_csv(post_path, show_col_types = FALSE)

# Check dimensions
cat("Pre-nap data dimensions:", dim(pre_data), "\n")
cat("Pre-nap columns:", ncol(pre_data), "\n")
cat("Post-nap data dimensions:", dim(post_data), "\n")
cat("Post-nap columns:", ncol(post_data), "\n\n")

# = PRE_SLEEP COLUMN MAPPING ===================================================
# -------- Index key pre-sleep columns -----------------------------------------
# - block_counter, trial_number: trial structure
# - word, soundfile, images, stimulusType: stimuli
# - corr_pos: correct position for encoding
# - old_new: whether word is old or new (for retrieval)
# - left_word, right_word, position: word choices and correct position for old/new selection
# - corrImage: correct key for scene/object selection
# - key_resp_on.*: retrieval old/new selection
# - key_resp_so.*: retrieval scene/object selection
# - slider_response: confidence rating
# - participant, session, date: metadata
# - KSS: sleepiness score

# -------- Select and rename key pre-sleep columns -----------------------------
pre_selected <- pre_data %>%
  select(
    # Trial info
    block_counter,
    trial_number,
    # Stimuli
    word,
    images,
    stimulusType,
    # Retrieval
    old_new,
    position,
    corrImage,
    key_resp_on.keys,
    key_resp_on.corr,
    key_resp_on.rt,
    key_resp_so.keys,
    key_resp_so.corr,
    key_resp_so.rt,
    # Confidence
    slider_response,
    # Metadata
    participant,
    session,
    # Experiment start time
    expStart
  ) %>%
  rename(
    # Standardise names
    subject = participant,
    corr_pos_on = position,
    corr_pos_so = corrImage,
    # Retrieval old/new
    ret_on_response = `key_resp_on.keys`,
    ret_on_correct = `key_resp_on.corr`,
    ret_on_rt = `key_resp_on.rt`,
    # Retrieval scene/object
    ret_so_response = `key_resp_so.keys`,
    ret_so_correct = `key_resp_so.corr`,
    ret_so_rt = `key_resp_so.rt`,
    # Confidence
    confidence = slider_response,
    # Task order
  )

# Add KSS if it exists in pre_data
if ("KSS" %in% names(pre_data)) {
  pre_selected$KSS <- pre_data$KSS
} else {
  pre_selected$KSS <- NA
}

# = POST_SLEEP COLUMN MAPPING===================================================
# -------- Index key post-sleep columns ----------------------------------------
# - block_counter, trial_number: trial structure
# - word, old_new, left_word, right_word, position: stimuli
# - corrImage: correct key for scene/object selection
# - key_resp_on.*: old/new selection
# - key_resp_so.*: scene/object selection
# - slider_response: confidence rating
# - participant, session, date: metadata
# - KSS: Sleepiness score

# -------- Select and rename key post-sleep columns ----------------------------
post_selected <- post_data %>%
  select(
    # Trial info
    block_counter,
    trial_number,
    # Stimuli
    word,
    old_new,
    position,
    corrImage,
    # Retrieval old/new
    `key_resp_on.keys`,
    `key_resp_on.corr`,
    `key_resp_on.rt`,
    # Retrieval scene/object
    `key_resp_so.keys`,
    `key_resp_so.corr`,
    `key_resp_so.rt`,
    # Confidence
    slider_response,
    # Metadata
    participant,
    session,
    # Task order
    # Experiment start
    expStart
  ) %>%
  rename(
    # Standardise names
    subject = participant,
    corr_pos_on = position,
    corr_pos_so = corrImage,
    # Retrieval old/new
    ret_on_response = `key_resp_on.keys`,
    ret_on_correct = `key_resp_on.corr`,
    ret_on_rt = `key_resp_on.rt`,
    # Retrieval scene/object
    ret_so_response = `key_resp_so.keys`,
    ret_so_correct = `key_resp_so.corr`,
    ret_so_rt = `key_resp_so.rt`,
    # Confidence
    confidence = slider_response,
    # Task order
  )

# Add KSS if it exists in post_data
if ("KSS" %in% names(post_data)) {
  post_selected$KSS <- post_data$KSS
} else {
  post_selected$KSS <- NA
}

# = STANDARDISE COLUMNS ========================================================
# -------- Add time marker -----------------------------------------------------
pre_selected$time <- "pre-nap"
post_selected$time <- "post-nap"

# -------- Add missing pre-sleep columns to post_selected ----------------------
post_selected$images <- NA
post_selected$stimulusType <- NA
post_selected$corr_pos_enc <- NA

# -------- Reorder columns to match --------------------------------------------
col_order <- names(pre_selected)
post_selected <- post_selected[, col_order]

# -------- Convert columns to numeric ------------------------------------------

# Define columns where binary "correct" scores are stored
correct_cols <- c("ret_on_correct", "ret_so_correct")

for (col in correct_cols) {
  # Convert "None" to NA
  pre_selected[[col]] <- ifelse(pre_selected[[col]] == "None", NA, pre_selected[[col]])
  post_selected[[col]] <- ifelse(post_selected[[col]] == "None", NA, post_selected[[col]])
  # Convert to numeric
  pre_selected[[col]] <- as.numeric(pre_selected[[col]])
  post_selected[[col]] <- as.numeric(post_selected[[col]])
}

# Convert RT and confidence columns to numeric
rt_cols <- c("ret_on_rt", "ret_so_rt", "confidence")

for (col in rt_cols) {
  pre_selected[[col]] <- as.numeric(pre_selected[[col]])
  post_selected[[col]] <- as.numeric(post_selected[[col]])
}

# Convert confidence 0s to NA (0 occurs when participant selected "New")
pre_selected$confidence <- ifelse(pre_selected$confidence == 0, NA, pre_selected$confidence)
post_selected$confidence <- ifelse(post_selected$confidence == 0, NA, post_selected$confidence)

# Convert scene/object response columns from "None" to NA ("None" when participant selected "New")
for (col in c("ret_so_response")) {
  pre_selected[[col]] <- ifelse(pre_selected[[col]] == "None", NA, pre_selected[[col]])
  post_selected[[col]] <- ifelse(post_selected[[col]] == "None", NA, post_selected[[col]])
}

# = CREATE CLEAN COMBINED DATAFRAME ============================================
# -------- Combine pre and post-sleep data -------------------------------------
combined_data <- bind_rows(pre_selected, post_selected)

# -------- Remove instruction rows ---------------------------------------------
combined_data <- combined_data %>%
  filter(!is.na(word))

# Check dimensions
cat("Combined data dimensions:", dim(combined_data), "\n")
cat("Subjects:", n_distinct(combined_data$subject, na.rm = TRUE), "\n")
cat("Time points:", paste(unique(combined_data$time), collapse = ", "), "\n\n")

# -------- Standardise factors -------------------------------------------------
combined_data <- combined_data %>%
  mutate(
    old_new = factor(old_new, levels = c("Old", "New")),
    time = factor(time, levels = c("pre-nap", "post-nap")),
    session = factor(session),
    subject = factor(subject),
    KSS = factor(KSS, levels = 1:9, ordered = TRUE)
  )

# -------- Sort by subject and time --------------------------------------------
combined_data <- combined_data %>%
  arrange(subject, time)

# = CHECK SUBJECTS AND SESSIONS ================================================
# -------- How many trials per subject per session? -------------
# ------------ Create/print subject_trials_info DF -----------------------------

subject_trials_info <- combined_data %>%
  mutate(time = ifelse(time == "pre-nap", "pre_nap", "post_nap")) %>%
  group_by(subject, session, time) %>%
  summarise(n_trials = n(), .groups = "drop") %>%
  pivot_wider(
    names_from = time,
    values_from = n_trials,
    values_fill = 0
  ) %>%
  mutate(total = pre_nap + post_nap) %>%
  arrange(subject, session)

cat("Trials per subject summary:\n")
print(subject_trials_info)
cat("\n")

cat("Group sum trials:\n")
print(table(combined_data$combined_data$time, useNA = "ifany"))
cat("\n")

# -------- How many subjects and sessions? ----------------------

subject_task_counts <- subject_trials_info %>%
  group_by(subject) %>%
  summarise(
    n_subjects = n_distinct(subject),
    n_sessions = n(),
    .groups = "drop"
  )

cat("Subjects and sessions:\n")
print(subject_task_counts)
cat("\n")

# = SAVE CLEANED DATA ==========================================================

saveRDS(combined_data, file.path(OUTPUT_DIR, "combined_data.rds"))
cat("Saved combined data to:", file.path(OUTPUT_DIR, "combined_data.rds"), "\n")

write_csv(combined_data, file.path(OUTPUT_DIR, "combined_data.csv"))
cat("Saved combined data to:", file.path(OUTPUT_DIR, "combined_data.csv"), "\n")

write.csv(subject_trials_info, file.path(OUTPUT_DIR, "subject_trials_info.csv"), row.names = FALSE)
cat("Saved subject_trials_info to:", file.path(OUTPUT_DIR, "subject_trials_info.csv"), "\n")

cat("\n", strrep("=", 80), "\n")
cat("DATA LOADING COMPLETE\n")
cat(strrep("=", 80), "\n\n")