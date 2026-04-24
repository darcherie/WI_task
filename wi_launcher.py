#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WI Task Launcher

This experiment was adapted from a script created with PsychoPy3 Experiment Builder (v2025.2.4).
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

import os
import sys
import subprocess
from pathlib import Path

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.resolve()

# Task scripts
TASKS_DIR = SCRIPT_DIR / "scripts"
FAMILIARISATION_SCRIPT = TASKS_DIR / "familiarisation.py"
ENCODING_RETRIEVAL_SCRIPT = TASKS_DIR / "encoding_retrieval.py"
RETRIEVAL_SCRIPT = TASKS_DIR / "retrieval.py"


def get_participant_info():
    """Show dialog to collect participant and session info using PsychoPy GUI."""
    
    from psychopy import gui, core
    
    # First dialog: Participant and Session/Time (BIDS format)
    exp_info = {
        'Participant ID': '',
        'Session': ['ses-01', 'ses-02', 'ses-03'],
        'Time': ['pre-sleep', 'post-sleep'],
        'Pilot mode': False,
        'Test mode': False,
    }
    
    field_order = ['Participant ID', 'Session', 'Time', 'Pilot mode', 'Test mode']
    
    dlg = gui.DlgFromDict(exp_info, title='WI Task Setup', order=field_order)
    
    if not dlg.OK:
        print("Dialog cancelled. Exiting.")
        core.quit()
        return None
    
    # Validate participant ID
    participant_id = exp_info['Participant ID']
    if not participant_id or participant_id.strip() == '':
        print("Error: Participant ID is required.")
        core.quit()
        return None
    
    # BIDS format directly (no conversion needed)
    result = {
        "participant_id": participant_id.strip(),
        "session": exp_info['Session'],   # ses-01, ses-02, ses-03
        "time": exp_info['Time'],          # pre-sleep, post-sleep
        "pilot_mode": exp_info['Pilot mode'],  # Pilot mode flag
        "test_mode": exp_info['Test mode'],    # Test mode flag
    }
    
    # Second dialog (only for pre-sleep): Part selection
    if exp_info['Time'] == 'pre-sleep':
        part_info = {
            'Part': ['familiarisation', 'encoding-retrieval'],
        }
        part_dlg = gui.DlgFromDict(part_info, title='WI Task - PRE-SLEEP Part Selection')
        
        if not part_dlg.OK:
            print("Dialog cancelled. Exiting.")
            core.quit()
            return None
        
        result["part"] = part_info['Part']
    else:
        # POST-SLEEP only has retrieval
        result["part"] = None
    
    return result


def get_task_script(info):
    """Determine which task script to run based on selection."""
    
    if info["time"] == "pre-sleep":
        if info["part"] == "familiarisation":
            return FAMILIARISATION_SCRIPT
        else:  # encoding-retrieval
            return ENCODING_RETRIEVAL_SCRIPT
    else:  # post-sleep
        return RETRIEVAL_SCRIPT


def launch_task(info):
    """Launch the selected task with the appropriate parameters."""
    
    task_script = get_task_script(info)
    
    if not task_script.exists():
        print(f"Error: Task script not found: {task_script}")
        return False
    
    # Build command (BIDS format directly)
    cmd = [
        sys.executable,
        str(task_script),
        "--participant", info["participant_id"],
        "--session", info["session"],      # ses-01, ses-02, ses-03
        "--time", info["time"],            # pre-sleep, post-sleep
    ]
    
    # Add pilot mode flag if enabled
    if info.get("pilot_mode"):
        cmd.append("--pilot")
    
    # Add test mode flag if enabled
    if info.get("test_mode"):
        cmd.append("--test")
    
    print(f"\n{'='*50}")
    print(f"Launching: {task_script.name}")
    print(f"{'='*50}")
    print(f"  Participant: {info['participant_id']}")
    print(f"  Session: {info['session']}")
    print(f"  Time: {info['time']}")
    if info["time"] == "pre-sleep":
        print(f"  Part: {info['part']}")
    # Show mode flags
    modes = []
    if info.get("pilot_mode"):
        modes.append("PILOT")
    if info.get("test_mode"):
        modes.append("TEST")
    if modes:
        print(f"  Mode: {', '.join(modes)}")
    print(f"{'='*50}\n")
    
    # Run the task
    result = subprocess.run(cmd, cwd=str(SCRIPT_DIR))
    
    return result.returncode == 0


def main():
    """Main entry point."""
    
    print("=" * 50)
    print("WI Task Launcher")
    print("Word-Image Association Task")
    print("=" * 50)
    
    # Get participant info
    info = get_participant_info()
    if info is None:
        sys.exit(1)
    
    # Launch the task
    success = launch_task(info)
    
    if success:
        print("\nTask completed successfully.")
    else:
        print("\nTask exited with errors.")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()