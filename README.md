# Word-Image Association Task (WI)

This is a PsychoPy experiment for studying episodic memory encoding and retrieval through word-image association and performance changes from test to retest after a period of time (such as a night's sleep).

## Cognitive Mechanism and Brain Targets

This task targets **episodic memory** defined as the ability to [encode, store, and retrieve discrete events](https://doi.org/10.1523/jneurosci.4156-12.2012). Early amnesia studies have shown episodic memory to be mediated by the [hippocampus](https://doi.org/10.1136/jnnp.20.1.11). More recent fMRI studies show associative memory to involve the [parahippocampal cortex](https://doi.org/10.1155/2016/9860604).

Participants learn word-image pairs and are later tested on:

1. **Recognition memory**: Whether a word was previously seen/heard (Old/New judgment)
2. **Associative memory**: Which image was paired with the word (Scene/Object judgment)
3. **Confidence ratings**: Subjective confidence in responses
4. **Recall fidelity**: Free verbal description of the associated image

## Experimental design
The task is designed for use with EEG recording to investigate neural correlates of episodic memory formation and retrieval. It provides a quantitative measure of memory performance change after a period of time, such as a night's sleep. It comprises the following parts which can be run as individual subtasks:

- **Familiarisation:** 90 images (50% objects and 50% scenes) are presented one at a time for 2 seconds each. Descriptive words are printed below each image.
- **Encoding/retrieval test:** The images are presented again over 3 blocks, 30 images per block. A word to associate is printed above the image. The pair is visible for 6 seconds. After each block, the words are presented again in randomised order along with 10 foil words. Subjects select whether the word presented is "old" or "new." If "old," subjects select whether the word was associated with a scene or an object and rate their confidence in their answer from 1 to 5 before recording a verbal description of the image they remember.
- **Retrieval retest:** After the determined period of time, each retrieval block is repeated with 10 new foil words mixed in. The old/new and scene/object testing is repeated with new confidence ratings and description recordings.

**Trial Flow:**

| Phase | Routine | Duration | # Trials | # Blocks |
|-------|---------|----------|----------|----------|
| **Familiarisation** | Fixation cross | 1s | 90 | 1|
| | Image + description | 2s | 90 | 1|
| **Encoding** | Fixation cross | 1s | 30 | 3|
| | Image + Word + Word Audio | 6s | 30 | 3|
| **Retrieval** | Fixation cross | 1s | 30 | 3|
| | Word | Until response | 30 | 3|
| | Old/New | 10s timeout | response-dependent |
| | Scene/Object | 10s timeout | response-dependent |
| | Confidence | 10s timeout | response-dependent |
| | Description recording | 10s timeout | response-dependent |


## Stimuli Overview
 There are unique stimuli sets for 3 sessions of the task, with a 4th block that can be added if desired with simple adjustments to the code. Supplementary stimuli is included in the stimuli folders and could be used to create a 4th session in the future.

- **Words**: 803 sound files (450 in use across 3 blocks & 3 sessions)
- **Images**: 482 total (135 objects and 135 scenes in use across 3 blocks & 3 sessions)

### Stimuli Balance
An attempt was made to reduce variability of the stimuli sets between sessions, blocks, and stimuli/foils. This was done by subjectively classifying each word and image stimulus across dimensions which might influence recall.

#### Word Categories
- **Valence** (Positive, negative, and neutral)
- **Synonyms**
- **Similarity** (Defined as a difference of 2 letters or fewer)


#### Image categories
- **interiors rooms**
- **cityscapes urban**
- **beaches water**
- **clothing accessories**
- **food kitchen**
- **objects misc**
- **nature landscapes**
- **animals wildlife**
- **objects household**
- **technology devices**
- **architecture buildings**
- **art decorations**
- **sports recreation**
- **transportation**
- **people activities**

## Installation

### Requirements

**Operating Systems:**
The task is compatible across the three major operating systems:
- macOS
- Windows 10/11
- Linux (uses a custom sounddevice class to circumvent communication issues between PsychoPy PTB backend and linux Pipewire for audio device detection)

**Python:**
- Python 3.9+
- PsychoPy >= 2025.2.4
- numpy
- scipy
- sounddevice
- soundfile
- pyserial (send hardware triggers)
- pylsl (send LSL triggers)
- pandas
- openpyxl (read excel spreadsheets to call stimuli)

**Hardware:**
- Serial port trigger box (Tested with Brainproducts TriggerBox2LSL)
- Microphone for audio recording
- Headphones/speakers for audio playback
- Keyboard with number keys or numpad (_Note: If using numpad with Linux, the numlockx utility should be installed_)

### Setup

#### Clone the repository to your preferred location
```bash
cd your_directory
git clone https://github.com/nsnlab/WI_task.git
cd WI_task
```
#### Create a virtual environment with venv
```
python -m venv venv
source venv/bin/activate #mac/Linux
venv\Scripts\activate #Windows
```
#### or use conda
```
conda create --name ENV_NAME python
conda activate ENV_NAME
```

#### Install dependencies
```
pip install -r requirements.txt
```

**For R analysis:**
```r
renv::restore()
```

## Running the Task

### Option 1: Launcher GUI (Recommended)
From either the PsychoPy application or your preferred IDE, run the launcher script at the project root.

```bash
python wi_launcher.py
```

The launcher provides a two-step dialog:
1. Enter participant ID, select session and time
2. Select part if time was pre-sleep (familiarisation or encoding-retrieval)

**Mode options:**
- **Pilot mode**: Windowed display for testing
- **Test mode**: Shortened timings and reduced stimuli set for quick run-throughs for testing

### Option 2: Command Line

```bash
# Familiarisation
python scripts/familiarisation.py \
  --participant 001 \
  --session ses-01 \
  --time pre-sleep

# Encoding-Retrieval (pre-sleep)
python scripts/encoding_retrieval.py \
  --participant 001 \
  --session ses-01 \
  --time pre-sleep

# Retrieval only (post-sleep)
python scripts/retrieval.py \
  --participant 001 \
  --session ses-01 \
  --time post-sleep

```

**Arguments:**
| Argument | Values | Description |
|----------|--------|-------------|
| `--participant` | Any string | Participant ID |
| `--session` | ses-01, ses-02, ses-03 | BIDS session |
| `--time` | pre-sleep, post-sleep | Session time |
| `--pilot` | flag | Run in windowed mode |
| `--test` | flag | Shortened timings for testing |

## Data Outputs

### BIDS Structure
The data created from each run is automatically saved in the data folder in a BIDS compliant file structure. Here is an example:

```
data/
└── sub-{id}/
    └── ses-{n}/
        ├── beh/
        │   ├── sub-{id}_task-wi_ses-{n}_{time}_{phase}.csv
        │   ├── sub-{id}_task-wi_ses-{n}_{time}_{phase}.xlsx
        │   ├── sub-{id}_task-wi_ses-{n}_{time}_{phase}.psydat
        │   └── sub-{id}_task-wi_ses-{n}_{time}_{phase}.log
        └── audio/
            └── sub-{id}_task-wi_ses-{n}_{time}_{phase}_{word}.wav
```

### File Types

| Extension | Description |
|-----------|-------------|
| `.csv` | Trial-by-trial data |
| `.xlsx` | Trial-by-trial data (Excel format) |
| `.psydat` | PsychoPy binary format |
| `.log` | Event log with timestamps |
| `.wav` | Audio recordings |

### Key Data Columns

**Stimulus information:**
| Column | Values | Description |
|--------|--------|-------------|
| `word` | String | Word presented |
| `images` | Filename | Image filename |
| `stimulusType` | object/scene | Image category |
| `old_new` | Old/New | Real stimulus or foil |
| `trial_number` | Integer | Trial order |

**Responses:**
| Column | Values | Description |
|--------|--------|-------------|
| `key_resp_on.keys` | left/right | Old/New response |
| `key_resp_on.corr` | 0/1 | Accuracy (0=incorrect, 1=correct) |
| `key_resp_on.rt` | Float | Response time (seconds) |
| `key_resp_so.keys` | left/right | Scene/Object response |
| `key_resp_so.corr` | 0/1 | Associative accuracy |
| `slider.response` | 1-5 | Confidence rating |
| `description_recording_file` | Path | Audio file path |

>| Note: Correct values are determined by the matching the keypress value (left/right) to the predetermined correct position. This is denoted in the columns `corr_pos` and `corrImage` of the _encoding_ and _retrieval_ exp_design files, respectively.

**Metadata:**
| Column | Values | Description |
|--------|--------|-------------|
| `participant` | String | Participant ID |
| `session` | Integer | Session number |
| `expStart` | Timestamp | Experiment start time |
| `expEnd` | Timestamp | Experiment end time |
| `frameRate` | Float | Screen refresh rate (Hz) |


## Project Structure

```
WI_task/
├── wi_launcher.py              # Main launcher script
├── requirements.txt            # Python dependencies
├── renv.lock                   # R package lockfile
├── WI_task.Rproj               # RStudio project file
│
├── scripts/                    # Experiment subscripts
│   ├── familiarisation.py        # Pre-sleep familiarisation
│   ├── encoding_retrieval.py     # Pre-sleep encoding-retrieval
│   └── retrieval.py              # Post-sleep retrieval
│
├── exp_design/                 # Experiment design files
│   ├── practice/                  # Practice stimuli matrices
│   ├── Session_1/                 # S1 stimuli matrices
│   ├── Session_2/                 # S2 stimuli matrices
│   ├── Session_3/                 # S3 stimuli matrices
│   ├── _stimuli_balance/           
│   │   └── stimuli_analysis.xlsx     # stimuli category assignments
│   └── _eeg_triggers/             
│       ├── EEG_Triggers_Key.xlsx     # Complete serial port and LSL trigger mapping
│       └── Routines_Reference.csv    # Complete list of all components and routines
│
├── stimuli/                    # Stimulus materials
│   ├── objects/                  # 248 object image files
│   ├── scenes/                   # 242 scene image files
│   └── sounds/                   # 803 .wav word audio files
│
├── data/                       # Data output (BIDS format)
│   └── sub-{id}/ses-{n}/
│       ├── beh/                # Behavioral data
│       └── audio/              # Audio recordings
│
├── analysis/                   # Analysis scripts
│   ├── R/
│   │   ├── scripts/            # R analysis scripts
│   │   ├── outputs/            # Analysis outputs
│   │   ├── figures/            # Generated figures
│   │   └── reports/            # RMarkdown reports
│   └── data_combined/          # Combined data files
│
├── icons/                      # UI icons for instructions
├── renv/                       # R package library
└── .vscode/                    # VS Code configuration
```

---

## EEG Triggers

Serial port and LSL markers are sent for EEG synchronisation.

See `exp_design/eeg_triggers/EEG_Triggers_Key.xlsx` for full trigger mapping.


### Contact

For questions about the code, send Hope L. G. Henderson an email at hlghcode@proton.me. For questions about the task, contact Dr. Violante at ines.violante@kcl.ac.uk

---

## License

This project is part of the 2026 MINTS (Memory Interference and Neuromodulation with Temporal interference Stimulation) research project at King's College London.