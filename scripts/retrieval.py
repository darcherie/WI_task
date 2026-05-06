#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WI Task - Retrieval (POST-SLEEP)

This experiment was adapted from a script created with PsychoPy3 Experiment Builder v2025.2.4.
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Set audio backend before importing PsychoPy (Linux compatibility) ---
import os
import sys
if sys.platform == 'linux':
    os.environ['PSYCHOPY_AUDIO_LIB'] = 'sounddevice'

# --- Import packages ---
# Standard library
import argparse
import serial
import sounddevice as sd

# Third-party
import numpy as np
import soundfile as sf
from pylsl import StreamInfo, StreamOutlet
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice

# PsychoPy
from psychopy import __version__ as psychopyVersion
from psychopy import locale_setup, prefs, plugins, sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware, core, microphone
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER, priority)
from psychopy.hardware import keyboard
from psychopy.hardware.microphone import MicrophoneDevice
from psychopy.tools import environmenttools
import psychopy.iohub as io

# PsychoPy preferences
prefs.hardware['audioLib'] = 'sounddevice'
prefs.hardware['audioLatencyMode'] = '3'

# --- Serial port initialization ---
class FakeSerial:
    """Fallback serial port when triggerbox not connected."""
    def read(self):
        keys = event.waitKeys(keyList=['space'])
        return b'1'
    def write(self, value):
        pass
    def close(self):
        pass

def get_serial_port():
    """Get platform-appropriate serial port for triggerbox."""
    if sys.platform == 'win32':
        return 'COM4'
    elif sys.platform == 'linux':
        return '/dev/ttyUSB0'
    else:
        return '/dev/tty.usbserial-110'

# Try serial port connection with platform-specific fallback
port = None
use_keyboard = True
serial_port_name = None

if sys.platform == 'linux':
    # Linux: Try Brainproducts triggerbox first, fall back to generic USB
    try:
        port = serial.Serial('/dev/serial/by-id/usb-Brainproducts_TriggerBox2LSL_A10MAV8G-if00-port0', baudrate=2000000)
        serial_port_name = 'Brainproducts TriggerBox'
        use_keyboard = False
    except serial.SerialException:
        try:
            port = serial.Serial(get_serial_port(), baudrate=115200,
                                bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                                stopbits=serial.STOPBITS_ONE)
            serial_port_name = get_serial_port()
            use_keyboard = False
        except serial.SerialException:
            pass
elif sys.platform == 'win32':
    # Windows: Use COM port
    try:
        port = serial.Serial(get_serial_port(), baudrate=115200,
                            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                            stopbits=serial.STOPBITS_ONE)
        serial_port_name = get_serial_port()
        use_keyboard = False
    except serial.SerialException:
        pass
else:
    # macOS: Use generic serial port
    try:
        port = serial.Serial(get_serial_port(), baudrate=115200,
                            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                            stopbits=serial.STOPBITS_ONE)
        serial_port_name = get_serial_port()
        use_keyboard = False
    except serial.SerialException:
        pass

if port is None:
    port = FakeSerial()
    print("No triggerbox detected. Falling back to keyboard.")
else:
    print(f"Triggerbox detected on port: {serial_port_name}")

# Create LSL outlet for descriptive markers
lsl_info = StreamInfo('WI_Trigger', 'Markers', 1, 0, 'string', 'wi_task_v2')
lsl_outlet = StreamOutlet(lsl_info)

def send_trigger(code):
    """Send trigger code to serial port."""
    port.write(bytes([int(code)]))
    if use_keyboard:
        print(f"[TRIGGER] {int(code):3d}")

plugins.activatePlugins()

# --- Parse command line arguments ---
def parse_args():
    """Parse command line arguments from launcher."""
    parser = argparse.ArgumentParser(description='WI Task - Retrieval (POST-SLEEP)')
    parser.add_argument('--participant', required=True, help='Participant ID')
    parser.add_argument('--session', required=True, 
                        choices=['ses-01', 'ses-02', 'ses-03'],
                        help='Session (BIDS format: ses-01, ses-02, ses-03)')
    parser.add_argument('--time', required=True,
                        choices=['pre-sleep', 'post-sleep'],
                        help='Session time (BIDS format: pre-sleep, post-sleep)')
    parser.add_argument('--pilot', action='store_true', help='Run in pilot mode (windowed)')
    parser.add_argument('--test', action='store_true', help='Run in test mode (shorter timing, test conditions)')
    args = parser.parse_args()
    return args

_args = parse_args()
test_mode = _args.test  # Global test mode flag

def get_default_mic_device():
    """Get default microphone device index (cross-platform with name-matching for Mac/Win)."""
    sd_index = sd.default.device[0]
    sd_info = sd.query_devices(sd_index)
    default_name = sd_info['name']

    if sd_info['max_input_channels'] < 1:
        raise RuntimeError(
            f"Default input device '{default_name}' has no input channels. "
            "Check your system's default microphone setting."
        )

    if sys.platform == 'linux':
        print(f"Using default microphone: {default_name} (index {sd_index})")
        return sd_index

    # On Mac and Windows, match against PsychoPy's device registry
    psychopy_devices = MicrophoneDevice.getAvailableDevices()

    for slice_len in [len(default_name), 15, 10, 5]:
        fragment = default_name[:slice_len].lower()
        for d in psychopy_devices:
            psychopy_name = d.get('deviceName', '')
            if fragment in psychopy_name.lower() or psychopy_name.lower() in fragment:
                print(f"Using microphone: {psychopy_name} (PsychoPy index {d['index']})")
                return d['index']

    print(f"'{default_name}' not in PsychoPy registry. Using sounddevice index {sd_index}.")
    return sd_index

mic_record = sound.microphone.Microphone(
    device=get_default_mic_device(),
    channels=1,
    sampleRateHz=48000,
    maxRecordingSize=500000.0,  # ~10 seconds at 48000 Hz
)

try:
    mic_record.start()
    core.wait(0.05)
    mic_record.stop()
    print("Microphone stream primed successfully.")
except Exception as e:
    print(f"Warning: Microphone priming failed: {e}")

# keyboard
_kb_backend = 'ptb'  # Use PTB for all platforms
defaultKeyboard = keyboard.Keyboard(backend=_kb_backend)
devices = {'defaultKeyboard': defaultKeyboard}

# --- Output device enumeration ---
def get_output_devices():
    """Get list of available output devices (speakers/headphones)."""
    devices = []
    for i, dev in enumerate(sd.query_devices()):
        if dev['max_output_channels'] > 0:
            devices.append({
                'index': i,  # sounddevice index
                'name': dev['name'],
                'sample_rate': int(dev['default_samplerate']),
                'channels': dev['max_output_channels']
            })
    # Sort by name, then by sample rate (highest first) for duplicate names
    devices.sort(key=lambda x: (x['name'].lower(), -x['sample_rate']))
    return devices

# Global variable for selected speaker device (set during audio check)
selected_speaker_device = None

class SoundDeviceSound:
    """Sound wrapper that uses sounddevice directly for consistent device handling across platforms."""
    # PsychoPy status constants
    NOT_STARTED = 0
    STARTED = 1
    PLAYING = 2
    FINISHED = 3
    STOPPED = 4
    
    def __init__(self, value=None, secs=1.0, stereo=True, hamming=False, volume=1.0, name='', autoLog=True, device=None):
        self.value = value
        self.secs = secs
        self.stereo = stereo
        self.hamming = hamming
        self.volume = volume
        self.name = name
        self.autoLog = autoLog
        self._audio = None
        self._samplerate = 48000
        # Use provided device, or global selection, or system default
        global selected_speaker_device
        if device is not None:
            self._device = device
        elif selected_speaker_device is not None:
            self._device = selected_speaker_device
        else:
            self._device = sd.default.device[1]  # System default output
        self._status = self.NOT_STARTED
        # Timing attributes for PsychoPy compatibility
        self.frameNStart = None
        self.tStart = None
        self.tStartRefresh = None
        self.tStop = None
        self.tStopRefresh = None
        self.frameNStop = None
    
    def setSound(self, value, secs=None, hamming=None, volume=None):
        """Load a sound file or create a tone."""
        import os
        if volume is not None:
            self.volume = volume
        if hamming is not None:
            self.hamming = hamming
        if secs is not None:
            self.secs = secs
        
        if isinstance(value, str) and os.path.exists(value):
            # Load from file
            import soundfile as sf
            self._audio, self._samplerate = sf.read(value, dtype='float32')
            if self._audio.ndim == 1:
                self._audio = self._audio.reshape(-1, 1)
                if self.stereo:
                    self._audio = self._audio.repeat(2, axis=1)
        elif value is not None:
            # Create from note name or frequency
            import numpy as np
            if isinstance(value, str):
                # Note name like 'A', 'B', etc.
                freq_map = {'A': 440.0, 'B': 493.88, 'C': 261.63, 'D': 293.66, 'E': 329.63, 'F': 349.23, 'G': 392.00}
                freq = freq_map.get(value.upper(), 440.0)
            else:
                freq = float(value)
            t = np.linspace(0, self.secs if self.secs > 0 else 1.0, int(self._samplerate * (self.secs if self.secs > 0 else 1.0)))
            self._audio = np.sin(2 * np.pi * freq * t).reshape(-1, 1).astype('float32')
            if self.stereo:
                self._audio = self._audio.repeat(2, axis=1)
        
        self._status = self.NOT_STARTED
    
    def play(self, when=None):
        """Play the sound."""
        import sounddevice as sd
        if self._audio is not None:
            sd.play(self._audio * self.volume, self._samplerate, device=self._device)
            self._status = self.STARTED
    
    def pause(self):
        """Pause the sound (stop for sounddevice)."""
        import sounddevice as sd
        sd.stop()
        self._status = self.STOPPED
    
    def stop(self):
        """Stop the sound."""
        import sounddevice as sd
        sd.stop()
        self._status = self.STOPPED
    
    def seek(self, position):
        """Seek to position (for compatibility, does nothing for generated tones)."""
        # For generated tones, seek doesn't do much; for files, we'd need to handle it
        # This is a stub for compatibility with PsychoPy's Sound API
        pass
    
    @property
    def isFinished(self):
        """Check if sound has finished playing."""
        return self._status == self.STOPPED or self._status == self.FINISHED or self._audio is None
    
    def setVolume(self, volume, log=False):
        """Set volume. Log parameter is for PsychoPy compatibility (ignored)."""
        self.volume = volume
    
    @property
    def status(self):
        return self._status
    
    @status.setter
    def status(self, value):
        self._status = value
    
    def getStatus(self):
        return self._status

# --- Setup global variables (available in all functions) ---

# define home directory
# Script location and project root
script_dir = os.path.dirname(os.path.abspath(__file__))  # tasks/ folder
project_root = os.path.dirname(script_dir)  # WI_task_v2/ folder

# Centralized directories
exp_design_dir = os.path.join(project_root, 'exp_design')
data_dir = os.path.join(project_root, 'data')

# Session-specific paths (using BIDS format from launcher)
session = _args.session  # ses-01, ses-02, ses-03
session_num = int(session.split('-')[1])  # Extract number: 1, 2, 3
session_design_dir = os.path.join(exp_design_dir, f'Session_{session_num}')  # Session_1, etc.
practice_dir = os.path.join(exp_design_dir, 'practice')
time = _args.time  # pre-sleep or post-sleep

# Stimuli paths (at project root)
objects_dir = os.path.join(project_root, 'objects')
scenes_dir = os.path.join(project_root, 'scenes')
sounds_dir = os.path.join(project_root, 'sounds')

# store info about the experiment session
expName = f'{_args.session}_POST-SLEEP_retrieval'
# information about this experiment
expInfo = {
    'participant': _args.participant,
    'session': str(session_num),
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'psychopyVersion|hid': psychopyVersion,
    'expStart': '',
    'expEnd': '',
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = [1280, 720]
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # if participant ID was provided via command line, skip dialog
    if _args.participant and _args.participant.strip() != "":
        return expInfo
    
    # show participant info dialog
    while True:
        dlg = gui.DlgFromDict(
            dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
        )
        if not dlg.OK:
            core.quit()  # user pressed cancel

        if expInfo['participant'].strip() != "":
            return expInfo  # valid input, exit function
        else:
            errDlg = gui.Dlg(title="Missing Participant ID")
            errDlg.show()


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)

    # define data directory (centralized)
    dataDir = data_dir
    if not os.path.exists(dataDir):
        os.makedirs(dataDir)

    # define date/time format for file saving
    timestamp = data.getDateStr(format="%Y%m%d_%H%M%S")

    # define subject number for BIDS naming
    subject = expInfo['participant']
    
    # Create BIDS-compatible folder structure:
    # data/sub-{subject}/ses-{num}/beh/ (for .xlsx, .csv, .psydat, .log)
    # data/sub-{subject}/ses-{num}/beh/audio/ (for .wav recordings)
    subject_dir = os.path.join(dataDir, f'sub-{subject}')
    session_dir = os.path.join(subject_dir, session)
    beh_dir = os.path.join(session_dir, 'beh')
    
    # Create directories if they don't exist
    if not os.path.exists(beh_dir):
        os.makedirs(beh_dir)

    # BIDS-compatible filename: sub-{subject}_task-wi_ses-{num}_{time}_{phase}
    filename = f"sub-{subject}_task-wi_{session}_{time}_retrieval"
    dataFilePath = os.path.join(beh_dir, filename)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version='',
        extraInfo=expInfo, runtimeInfo=None,
        originPath=os.path.abspath(__file__),
        savePickle=True, saveWideText=True,
        dataFileName=dataFilePath, sortColumns='time'
    )

    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)

    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Full path to the log file (with or without extension).
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # Create log directory if it doesn't exist
    logDir = os.path.dirname(filename)
    if logDir and not os.path.exists(logDir):
        os.makedirs(logDir)

    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    # Use filename directly (already contains full path)
    if filename.endswith('.log'):
        logFilePath = filename
    else:
        logFilePath = filename + '.log'
    logFile = logging.LogFile(logFilePath)
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile

def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=1,
            winType='pyglet', allowGUI=False, allowStencil=True,
            monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        # Use measured frame rate, or fallback to window's actual refresh rate
        if win._monitorFrameRate is not None:
            expInfo['frameRate'] = win._monitorFrameRate
        elif hasattr(win, '_refreshInterval') and win._refreshInterval is not None:
            expInfo['frameRate'] = 1.0 / win._refreshInterval
        # else: frameRate remains None if measurement failed
    win.hideMessage()
    # show a visual indicator if we're in piloting mode
    if PILOTING and prefs.piloting['showPilotingIndicator']:
        win.showPilotingIndicator()
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker etc.)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---

    devices = {}

    # --- Audio backend ---
    if sys.platform == 'win32':
        prefs.hardware['audioLib'] = ['sounddevice']
    else:
        prefs.hardware['audioLib'] = ['ptb']
    prefs.hardware['audioLatencyMode'] = 3

    # --- Setup speakers ---
    devices['sounds'] = {}

    # Use SoundDeviceSound on all platforms for consistent device handling
    print("Using sounddevice for audio playback")
    for i in range(1, 5):
        name = f"sound_{i}"
        devices['sounds'][name] = SoundDeviceSound(
            value=None,
            secs=-1,
            stereo=True,
            hamming=True,
            autoLog=False
        )

    return devices

def pauseExperiment(thisExp, win=None, timers=[], playbackComponents=[]):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    playbackComponents : list, tuple
        List of any components with a `pause` method which need to be paused.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    for comp in playbackComponents:
        comp.pause()
    # get the keyboard
    kb = devices['defaultKeyboard']
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if kb.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    for comp in playbackComponents:
        comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def findSoundPath(soundfile):
    stimPath = os.path.join(project_root, 'sounds', soundfile)
    foilPath = os.path.join(project_root, 'sounds', soundfile)

    if os.path.exists(stimPath):
        return stimPath
    elif os.path.exists(foilPath):
        return foilPath
    else:
        raise FileNotFoundError(f"Sound '{soundfile}' not found in 'sounds' directory.")


def run(expInfo, thisExp, win, globalClock=None, thisSession=None, test=False):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # make sure we're running in the directory for this experiment
    os.chdir(project_root)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation

    # Make folder to store recordings from mic
    # BIDS-compliant: data/sub-{subject}/ses-{num}/
    subject = expInfo['participant']
    # Audio recordings folder: data/sub-{subject}/ses-{num}/beh/audio/
    audio_dir = os.path.join(data_dir, f'sub-{subject}', session, 'beh', 'audio')
    if not os.path.isdir(audio_dir):
        os.makedirs(audio_dir)
    descRecFolder = audio_dir

    # --- Initialize components for Routine "Instruct_welc" ---
    key_resp_ins_welc = keyboard.Keyboard(backend=_kb_backend)
    ins_welc = visual.TextStim(win=win, name='ins_welc',
        text='Welcome back to this word-image task! Now we will test how many word-image pairs from you are still able to remember from before sleeping. \n\n\n\nPress space to continue to the audio check.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    
    # --- Initialize components for Routine "Instruct_audio" ---
    ins_audio = visual.TextStim(win=win, name='ins_audio',
        text='Before you start the session, please select your speaker device and adjust the volume.\n\nUse UP/DOWN arrows to select speaker device.',
        font='Arial',
        pos=(0, 0.30), draggable=False, height=0.04, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_audio = keyboard.Keyboard(backend=_kb_backend)
    
    # --- Speaker device selector ---
    output_devices = get_output_devices()
    current_device_idx = 0
    
    # Find default device in list
    default_output = sd.default.device[1]
    for i, dev in enumerate(output_devices):
        if dev['index'] == default_output:
            current_device_idx = i
            break
    
    # Initialize selected device
    global selected_speaker_device
    selected_speaker_device = output_devices[current_device_idx]['index']
    
    # Device selector text (immediately after instructions)
    device_text = visual.TextStim(win=win, name='device_text',
        text=f"Speaker: {output_devices[current_device_idx]['name']} @ {output_devices[current_device_idx]['sample_rate']} Hz",
        font='Arial',
        pos=(0, 0.15), height=0.045, color='cyan',
        alignText='center', depth=-1)

    # --- Sound/Microphone check icons ---
    icons_dir = os.path.join(project_root, 'icons')
    audio_icon = visual.ImageStim(
        win=win, name='audio_icon',
        image=os.path.join(icons_dir, 'audio.png'),
        pos=(-0.25, 0.0), size=(0.10, 0.10),
        ori=0.0, anchor='center',
        opacity=1.0, depth=-2)
    mic_icon = visual.ImageStim(
        win=win, name='mic_icon',
        image=os.path.join(icons_dir, 'microphone.png'),
        pos=(0.25, 0.0), size=(0.10, 0.10),
        ori=0.0, anchor='center',
        opacity=1.0, depth=-3)
    
    # Labels for icons
    audio_label = visual.TextStim(win=win, name='audio_label',
        text='Press 1 to play a test sound', font='Arial',
        pos=(-0.25, -0.08), height=0.035, color='white',
        alignText='center', depth=-4)
    mic_label = visual.TextStim(win=win, name='mic_label',
        text='Press 3 to test the mic', font='Arial',
        pos=(0.25, -0.08), height=0.035, color='white',
        alignText='center', depth=-5)
    
    # Volume slider for audio (below audio icon)
    volume_slider = visual.Slider(win=win, name='volume_slider',
        startValue=0.5, size=(0.20, 0.03), pos=(-0.25, -0.15),
        style='rating', styleTweaks=(), 
        ticks=[0, 0.25, 0.5, 0.75, 1.0],
        labels=['-', '+'],
        granularity=0.25,
        color='white', fillColor='lightgray',
        font='Arial', labelHeight=0.025,
        depth=-6, readOnly=True)
    
    # Volume instruction (centered below audio icon/slider)
    volume_hint = visual.TextStim(win=win, name='volume_hint',
        text='Press left/right arrow keys\nto change the volume',
        font='Arial',
        pos=(-0.25, -0.25), height=0.032, color='lightgray',
        alignText='center', wrapWidth=0.4, depth=-7)
    
    # Check icon for mic only (below mic icon)
    # Check icon for mic only (below mic status text)
    check_mic = visual.ImageStim(
        win=win, name='check_mic',
        image=os.path.join(icons_dir, 'check.png'),
        pos=(0.25, -0.20), size=(0.06, 0.06),
        ori=0.0, anchor='center',
        opacity=1.0, depth=-8)

    # Status messages for mic test (below mic label)
    mic_ok_label = visual.TextStim(win=win, name='mic_ok_label',
        text='Mic OK', font='Arial',
        pos=(0.25, -0.14), height=0.04, color='lime',
        alignText='center', depth=-9)
    mic_recording_msg = visual.TextStim(win=win, name='mic_recording_msg',
        text='Recording...', font='Arial',
        pos=(0.25, -0.14), height=0.04, color='yellow',
        alignText='center', depth=-10)
    mic_retry_msg = visual.TextStim(win=win, name='mic_retry_msg',
        text='No sound detected.\nPress 3 to retry.', font='Arial',
        pos=(0.25, -0.14), height=0.035, color='red',
        alignText='center', depth=-11)

    # Continue instruction at bottom
    continue_text = visual.TextStim(win=win, name='continue_text',
        text='Press space to continue when ready.',
        font='Arial',
        pos=(0, -0.36), height=0.04, color='white',
        alignText='center', depth=-12)
    
    # Test sound (beep tone) - use SoundDeviceSound on all platforms
    test_sound = SoundDeviceSound(value='A', secs=0.5, volume=0.5)
    test_sound.setSound('A')  # Initialize the tone
    
    # State tracking for sound/mic check
    sound_tested = False
    mic_tested = False
    mic_check_passed = False
    mic_recording = False
    mic_failed = False
    mic_record_start_time = None
    mic_data_buffer = None
    
    # Keyboard for sound/mic tests
    test_keys = keyboard.Keyboard(backend=_kb_backend)
    
    # --- Initialize components for Routine "Instruct_task" ---
    ins_re = visual.TextStim(win=win, name='ins_re',
        text='The post-sleep session of this task has 3 blocks of testing. Please carefully read all the instructions provided within the task. After each block you will be given a short break. \n\nThere is no practice session. The task will begin directly with the testing section for block 1. \n\n\n\nPress space to begin.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_re = keyboard.Keyboard(backend=_kb_backend)
    
    # --- Initialize components for Routine "Instruct_block" ---
    ins_re_block = visual.TextStim(win=win, name='ins_re_block',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_re_block = keyboard.Keyboard(backend=_kb_backend)
    title_ins_re_block = visual.TextBox2(
         win, text=None, placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_ins_re_block',
         depth=-3, autoLog=True,
    )
    # Run 'Begin Experiment' code from code_20
    
    # --- Initialize components for Routine "trial_counter" ---
    trial_counter_re = visual.TextStim(win=win, name='trial_counter_re',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "Retrieval" ---
    fixation_re = visual.ShapeStim(
        win=win, name='fixation_re', vertices='cross',
        size=(0.15, 0.15),
        ori=0.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True)
    right_text = visual.TextStim(win=win, name='right_text',
        text='',
        font='Arial',
        pos=(0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    left_text = visual.TextStim(win=win, name='left_text',
        text='',
        font='Arial',
        pos=(-0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    word_re = visual.TextStim(win=win, name='word_re',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-3.0);
    
    sound_re = devices['sounds']['sound_1']
    sound_re.setVolume(1.0)
    key_resp_on = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Retrieval (Old/New selection)
    timeout_text_on = visual.TextStim(win=win, name='timeout_text_on',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # Run 'Begin Experiment' code from code_10

    # --- Initialize components for Routine "Retrieval_2" ---
    word_re_2 = visual.TextStim(win=win, name='word_re_2',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    scene_text = visual.TextStim(win=win, name='scene_text',
        text='',
        font='Arial',
        pos=(-0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    object_text = visual.TextStim(win=win, name='object_text',
        text='',
        font='Arial',
        pos=(0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_so = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Retrieval_2 (Scene/Object selection)
    timeout_text_so = visual.TextStim(win=win, name='timeout_text_so',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # Run 'Begin Experiment' code from code_13

    # --- Initialize components for Routine "Confidence" ---
    slider = visual.Slider(win=win, name='slider',
        startValue=None, size=(1.0, 0.1), pos=(0, 0), units=win.units,
        labels=[1,2,3,4,5], ticks=(1, 2, 3, 4, 5), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=0, readOnly=False)
    text_slider = visual.TextStim(win=win, name='text_slider',
        text='',
        font='Arial',
        pos=(0, 0.30), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    key_resp_slider = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Confidence (shown when 10s limit reached)
    timeout_text_slider = visual.TextStim(win=win, name='timeout_text_slider',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for Routine "Record" ---
    title_record = visual.TextBox2(
         win, text='Record description', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.30), draggable=False,      letterHeight=0.05,
         borderWidth=2.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_record',
         depth=-1, autoLog=True,
    )
    text_record = visual.TextStim(win=win, name='text_record',
        text='Speak now to describe the image you remember. \n\n\n\n Press space to end the recording.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_record = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Record (shown when 10s limit reached)
    timeout_text_record = visual.TextStim(win=win, name='timeout_text_record',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # Run 'Begin Experiment' code from code_18

    # --- Initialize components for Routine "Break" ---
    text_break = visual.TextStim(win=win, name='text_break',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_break = keyboard.Keyboard(backend=_kb_backend)
    
    # --- Initialize components for Routine "Instruct_end_re_post" ---
    text_end_re = visual.TextStim(win=win, name='text_end_re',
        text='You have completed the post-sleep session of the task. Thank you for your participation. \n\n\n\nPlease press space to end the task and inform the experimenter you have finished.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_end_re = keyboard.Keyboard(backend=_kb_backend)
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    logging.setDefaultClock(globalClock)
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    
    # --- Prepare to start Routine "Instruct_welc" ---
    # create an object to store info about Routine Instruct_welc
    Instruct_welc = data.Routine(
        name='Instruct_welc',
        components=[key_resp_ins_welc, ins_welc],
    )
    Instruct_welc.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_welc
    key_resp_ins_welc.keys = []
    key_resp_ins_welc.rt = []
    _key_resp_1_allKeys = []
    # Run 'Begin Routine' code from code_6
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_start_started = False
    stimulus_pulse_start_ended = False
    # store start times for Instruct_welc
    Instruct_welc.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_welc.tStart = globalClock.getTime(format='float')
    Instruct_welc.status = STARTED
    thisExp.addData('Instruct_welc.started', Instruct_welc.tStart)
    Instruct_welc.maxDuration = None
    # keep track of which components have finished
    InstructComponents = Instruct_welc.components
    for thisComponent in Instruct_welc.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Instruct_welc" ---
    Instruct_welc.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *key_resp_ins_welc* updates
        waitOnFlip = False
        
        # if key_resp_ins_welc is starting this frame...
        if key_resp_ins_welc.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_welc.frameNStart = frameN  # exact frame index
            key_resp_ins_welc.tStart = t  # local t and not account for scr refresh
            key_resp_ins_welc.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_welc, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_welc.started')
            # update status
            key_resp_ins_welc.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_welc.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_welc.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_welc.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_welc.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_1_allKeys.extend(theseKeys)
            if len(_key_resp_1_allKeys):
                key_resp_ins_welc.keys = _key_resp_1_allKeys[-1].name  # just the last key pressed
                key_resp_ins_welc.rt = _key_resp_1_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        
        # *ins_welc* updates
        
        # if ins_welc is starting this frame...
        if ins_welc.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_welc.frameNStart = frameN  # exact frame index
            ins_welc.tStart = t  # local t and not account for scr refresh
            ins_welc.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_welc, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_welc.started')
            # update status
            ins_welc.status = STARTED
            ins_welc.setAutoDraw(True)
        
        # if ins_welc is active this frame...
        if ins_welc.status == STARTED:
            # update params
            pass
        # Run 'Each Frame' code from code_6
        if ins_welc.status == STARTED and not stimulus_pulse_start_started:
            win.callOnFlip(send_trigger, 1)
            lsl_outlet.push_sample(['RE_INSTRUCT_POST'])
            stimulus_pulse_start_start_time = globalClock.getTime()
            stimulus_pulse_start_started = True

        if stimulus_pulse_start_started and not stimulus_pulse_start_ended:
            if globalClock.getTime() - stimulus_pulse_start_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_start_ended = True
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Instruct_welc.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_welc.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Instruct_welc" ---
    for thisComponent in Instruct_welc.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_welc
    Instruct_welc.tStop = globalClock.getTime(format='float')
    Instruct_welc.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_welc.stopped', Instruct_welc.tStop)
    # check responses
    if key_resp_ins_welc.keys in ['', [], None]:  # No response was made
        key_resp_ins_welc.keys = None
    thisExp.addData('key_resp_ins_welc.keys',key_resp_ins_welc.keys)
    if key_resp_ins_welc.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_welc.rt', key_resp_ins_welc.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_welc" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "Instruct_audio" ---
    # create an object to store info about Routine Instruct_audio
    Instruct_audio = data.Routine(
        name='Instruct_audio',
        components=[ins_audio, key_resp_audio, device_text, audio_icon, mic_icon, audio_label, mic_label, volume_slider, volume_hint, check_mic, mic_ok_label, mic_recording_msg, mic_retry_msg, continue_text],
    )
    Instruct_audio.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_audio
    key_resp_audio.keys = []
    key_resp_audio.rt = []
    _key_resp_audio_allKeys = []
    # store start times for Instruct_audio
    Instruct_audio.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_audio.tStart = globalClock.getTime(format='float')
    Instruct_audio.status = STARTED
    thisExp.addData('Instruct_audio.started', Instruct_audio.tStart)
    Instruct_audio.maxDuration = None
    # Trigger flags for audio check
    stimulus_pulse_audio_started = False
    stimulus_pulse_audio_ended = False
    # keep track of which components have finished
    Instruct_audioComponents = Instruct_audio.components
    for thisComponent in Instruct_audio.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Instruct_audio" ---
    Instruct_audio.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1
        # update/draw components on each frame
        
        # *ins_audio* updates
        if ins_audio.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            ins_audio.frameNStart = frameN
            ins_audio.tStart = t
            ins_audio.setAutoDraw(True)
        
        # Send trigger when audio check instructions appear
        if ins_audio.status == STARTED and not stimulus_pulse_audio_started:
            win.callOnFlip(send_trigger, 2)
            lsl_outlet.push_sample(['RE_AUDIO_CHECK_POST'])
            stimulus_pulse_audio_start_time = globalClock.getTime()
            stimulus_pulse_audio_started = True

        if stimulus_pulse_audio_started and not stimulus_pulse_audio_ended:
            if globalClock.getTime() - stimulus_pulse_audio_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_audio_ended = True

        # *key_resp_audio* updates
        if key_resp_audio.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            key_resp_audio.frameNStart = frameN
            key_resp_audio.tStart = t
            key_resp_audio.status = STARTED
            win.callOnFlip(key_resp_audio.clock.reset)
            win.callOnFlip(key_resp_audio.clearEvents, eventType='keyboard')
        if key_resp_audio.status == STARTED:
            theseKeys = key_resp_audio.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_audio_allKeys.extend(theseKeys)
            if len(_key_resp_audio_allKeys):
                key_resp_audio.keys = _key_resp_audio_allKeys[-1].name
                key_resp_audio.rt = _key_resp_audio_allKeys[-1].rt
                continueRoutine = False
        
        # --- Sound/Microphone check and device selector ---
        if ins_audio.status == STARTED:
            # Draw device selector
            device_text.draw()
            
            # Draw sound/mic icons
            audio_icon.draw()
            mic_icon.draw()
            audio_label.draw()
            mic_label.draw()
            volume_slider.draw()
            volume_hint.draw()
            continue_text.draw()
            
            # Get all key presses at once and process
            all_keys = test_keys.getKeys(waitRelease=False, clear=True)
            for key_press in all_keys:
                # Device selection keys (up/down arrows)
                if key_press.name == 'up':
                    current_device_idx = (current_device_idx - 1) % len(output_devices)
                    selected_speaker_device = output_devices[current_device_idx]['index']
                    device_text.text = f"Speaker: {output_devices[current_device_idx]['name']} @ {output_devices[current_device_idx]['sample_rate']} Hz"
                    # Recreate test sound with new device
                    test_sound = SoundDeviceSound(value='A', secs=0.5, volume=volume_slider.getRating() or 0.5)
                    test_sound.setSound('A')
                    print(f"Selected speaker: {output_devices[current_device_idx]['name']} (index {selected_speaker_device})")
                elif key_press.name == 'down':
                    current_device_idx = (current_device_idx + 1) % len(output_devices)
                    selected_speaker_device = output_devices[current_device_idx]['index']
                    device_text.text = f"Speaker: {output_devices[current_device_idx]['name']} @ {output_devices[current_device_idx]['sample_rate']} Hz"
                    # Recreate test sound with new device
                    test_sound = SoundDeviceSound(value='A', secs=0.5, volume=volume_slider.getRating() or 0.5)
                    test_sound.setSound('A')
                    print(f"Selected speaker: {output_devices[current_device_idx]['name']} (index {selected_speaker_device})")
                # Volume adjustment keys
                elif key_press.name == 'right':
                    current_vol = volume_slider.getRating()
                    if current_vol is None:
                        current_vol = 0.5
                    current_vol = min(1.0, current_vol + 0.25)
                    volume_slider.setRating(current_vol)
                elif key_press.name == 'left':
                    current_vol = volume_slider.getRating()
                    if current_vol is None:
                        current_vol = 0.5
                    current_vol = max(0.0, current_vol - 0.25)
                    volume_slider.setRating(current_vol)
                # Sound test key
                elif key_press.name == '1':
                    test_sound.play()
                    sound_tested = True
                # Mic test key - use PsychoPy microphone instead of sounddevice
                elif key_press.name == '3' and not mic_recording:
                    mic_recording = True
                    mic_failed = False
                    mic_check_passed = False
                    mic_record_start_time = globalClock.getTime()
                    # Start recording using PsychoPy's microphone (already has PTB stream open)
                    mic_record.start()
            
            # Update test sound volume
            current_vol = volume_slider.getRating()
            if current_vol is not None:
                test_sound.setVolume(current_vol)
            
            # Show status messages for mic test
            if mic_recording:
                mic_recording_msg.draw()
            elif mic_failed:
                mic_retry_msg.draw()
            elif mic_check_passed:
                check_mic.draw()
                mic_ok_label.draw()
            
            # Check if mic recording is complete
            if mic_recording and mic_record_start_time is not None:
                # Poll the microphone to prevent buffer overflow
                mic_record.poll()
                if globalClock.getTime() - mic_record_start_time >= 2.0:
                    import numpy as np
                    try:
                        # Stop PsychoPy microphone recording
                        result = mic_record.stop()
                        # Handle different return types from stop()
                        audio_data = None
                        
                        # Try result.data first (AudioClip object)
                        if hasattr(result, 'data'):
                            audio_data = result.data
                        # Try tuple (data, rate)
                        elif isinstance(result, tuple) and len(result) > 0:
                            audio_data = result[0]
                        # Try getAudioData method
                        elif hasattr(result, 'getAudioData'):
                            audio_data = result.getAudioData()
                        # Try clips list as fallback
                        elif hasattr(mic_record, 'clips') and len(mic_record.clips) > 0:
                            last_clip = mic_record.clips[-1]
                            if hasattr(last_clip, 'data'):
                                audio_data = last_clip.data
                            elif isinstance(last_clip, tuple) and len(last_clip) > 0:
                                audio_data = last_clip[0]
                        
                        # Convert to numpy array if needed
                        if audio_data is not None and not isinstance(audio_data, np.ndarray):
                            audio_data = np.array(audio_data)
                        
                        # Check amplitude
                        if audio_data is not None and isinstance(audio_data, np.ndarray) and audio_data.size > 0:
                            max_amplitude = np.max(np.abs(audio_data))
                            if max_amplitude > 0.03:
                                mic_check_passed = True
                                mic_tested = True
                            else:
                                mic_failed = True
                        else:
                            print(f"Mic test: Could not get valid audio data. Type: {type(audio_data)}")
                            mic_failed = True
                    except Exception as e:
                        print(f"Mic test error: {e}")
                        mic_failed = True
                    mic_recording = False
                    mic_record_start_time = None
                    # Note: Don't clear clips on Linux as it may affect PTB state
                    if sys.platform != 'linux' and hasattr(mic_record, 'clips'):
                        mic_record.clips = {}
        
        # check for quit
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        if thisExp.status == PAUSED:
            pauseExperiment(thisExp, win=win)
            Instruct_audio.status = NOT_STARTED
            continueRoutine = True
            ins_audio.setAutoDraw(False)
            key_resp_audio.status = NOT_STARTED
            key_resp_audio.keys = []
            key_resp_audio.rt = []
            _key_resp_audio_allKeys = []
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            continue
        
        # check if all components have finished
        if not continueRoutine:
            Instruct_audio.forceEnded = routineForceEnded = True
            break
        continueRoutine = False
        for thisComponent in Instruct_audio.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break
        
        if continueRoutine:
            win.flip()
    
    # --- Ending Routine "Instruct_audio" ---
    for thisComponent in Instruct_audio.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    Instruct_audio.tStop = globalClock.getTime(format='float')
    Instruct_audio.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_audio.stopped', Instruct_audio.tStop)
    if key_resp_audio.keys in ['', [], None]:
        key_resp_audio.keys = None
    thisExp.addData('key_resp_audio.keys', key_resp_audio.keys)
    if key_resp_audio.keys != None:
        thisExp.addData('key_resp_audio.rt', key_resp_audio.rt)
    thisExp.nextEntry()
    routineTimer.reset()
    
    # --- Prepare to start Routine "Instruct_task" ---
    # create an object to store info about Routine Instruct_task
    Instruct_task = data.Routine(
        name='Instruct_task',
        components=[ins_re, key_resp_ins_re],
    )
    Instruct_task.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_re
    key_resp_ins_re.keys = []
    key_resp_ins_re.rt = []
    _key_resp_allKeys = []
    # Run 'Begin Routine' code from code_15
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_start_started = False
    stimulus_pulse_start_ended = False
    # store start times for Instruct_task
    Instruct_task.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_task.tStart = globalClock.getTime(format='float')
    Instruct_task.status = STARTED
    thisExp.addData('Instruct_task.started', Instruct_task.tStart)
    Instruct_task.maxDuration = None
    # keep track of which components have finished
    Instruct_taskComponents = Instruct_task.components
    for thisComponent in Instruct_task.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Instruct_task" ---
    Instruct_task.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *ins_re* updates
        
        # if ins_re is starting this frame...
        if ins_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_re.frameNStart = frameN  # exact frame index
            ins_re.tStart = t  # local t and not account for scr refresh
            ins_re.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_re, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_re.started')
            # update status
            ins_re.status = STARTED
            ins_re.setAutoDraw(True)
        
        # if ins_re is active this frame...
        if ins_re.status == STARTED:
            # update params
            pass
        
        # *key_resp_ins_re* updates
        waitOnFlip = False
        
        # if key_resp_ins_re is starting this frame...
        if key_resp_ins_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_re.frameNStart = frameN  # exact frame index
            key_resp_ins_re.tStart = t  # local t and not account for scr refresh
            key_resp_ins_re.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_re, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_re.started')
            # update status
            key_resp_ins_re.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_re.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_re.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_re.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_re.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_allKeys.extend(theseKeys)
            if len(_key_resp_allKeys):
                key_resp_ins_re.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                key_resp_ins_re.rt = _key_resp_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # Run 'Each Frame' code from code_15
        if ins_re.status == STARTED and not stimulus_pulse_start_started:
            win.callOnFlip(send_trigger, 16)
            lsl_outlet.push_sample(['RE_TASK_INSTRUCT_POST'])
            stimulus_pulse_start_start_time = globalClock.getTime()
            stimulus_pulse_start_started = True

        if stimulus_pulse_start_started and not stimulus_pulse_start_ended:
            if globalClock.getTime() - stimulus_pulse_start_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_start_ended = True
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Instruct_task.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_task.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Instruct_task" ---
    for thisComponent in Instruct_task.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_task
    Instruct_task.tStop = globalClock.getTime(format='float')
    Instruct_task.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_task.stopped', Instruct_task.tStop)
    # check responses
    if key_resp_ins_re.keys in ['', [], None]:  # No response was made
        key_resp_ins_re.keys = None
    thisExp.addData('key_resp_ins_re.keys',key_resp_ins_re.keys)
    if key_resp_ins_re.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_re.rt', key_resp_ins_re.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_task" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(session_design_dir, f'S{session_num}_Repeats_22_test.xlsx')
    else:
        conditionsFile = os.path.join(session_design_dir, f'S{session_num}_Repeats_22.xlsx')
    trials = data.TrialHandler2(
        name='trials',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(conditionsFile), 
        seed=None, 
    )

    # add the loop to the experiment
    thisExp.addLoop(trials)

    # so we can initialise stimuli with some values
    thisTrial = trials.trialList[0]

    # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
    if thisTrial != None:
        for paramName in thisTrial:
            globals()[paramName] = thisTrial[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisTrial in trials:
        currentLoop = trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
        if thisTrial != None:
            for paramName in thisTrial:
                globals()[paramName] = thisTrial[paramName]
        
        # --- Prepare to start Routine "Instruct_block" ---
        # create an object to store info about Routine Instruct_block
        Instruct_block = data.Routine(
            name='Instruct_block',
            components=[ins_re_block, key_resp_ins_re_block, title_ins_re_block],
        )
        Instruct_block.status = NOT_STARTED
        continueRoutine = True
        # Define triggers
        eeg_trig_b = thisTrial.get('eeg_trig_b', 0)
        # update component parameters for each repeat
        ins_re_block.setText('You will now see and hear a series of words. For each word, use the left and right arrow keys to select whether it is "old" or "new." \n\n If it was "old," you will be asked whether it was paired with a scene or an object. You will then rate your confidence in your answer on a scale of 1 to 5 and record a short description of the image you remember.\n\nIMPORTANT: If you think you have heard a word before, select "old," even if you do not remember the image associated. Then for the description, you may say "I do not remember."\n\n\nWhen you have understood these instructions, press space to start.')
        # create starting attributes for key_resp_ins_re_block
        key_resp_ins_re_block.keys = []
        key_resp_ins_re_block.rt = []
        _key_resp_2_allKeys = []
        title_ins_re_block.reset()
        # Run 'Begin Routine' code from code_21
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_start_started = False
        stimulus_pulse_start_ended = False
        
        
        # Run 'Begin Routine' code from code_20
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_block_started = False
        stimulus_pulse_block_ended = False
        
        pause_ended = False
        # store start times for Instruct_block
        Instruct_block.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Instruct_block.tStart = globalClock.getTime(format='float')
        Instruct_block.status = STARTED
        thisExp.addData('Instruct_block.started', Instruct_block.tStart)
        Instruct_block.maxDuration = None
        # keep track of which components have finished
        Instruct_blockComponents = Instruct_block.components
        for thisComponent in Instruct_block.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "Instruct_block" ---
        # if trial has changed, end Routine now
        if isinstance(trials, data.TrialHandler2) and thisTrial.thisN != trials.thisTrial.thisN:
            continueRoutine = False
        Instruct_block.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *ins_re_block* updates
            
            # if ins_re_block is starting this frame...
            if ins_re_block.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                ins_re_block.frameNStart = frameN  # exact frame index
                ins_re_block.tStart = t  # local t and not account for scr refresh
                ins_re_block.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(ins_re_block, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'ins_re_block.started')
                # update status
                ins_re_block.status = STARTED
                ins_re_block.setAutoDraw(True)
            
            # if ins_re_block is active this frame...
            if ins_re_block.status == STARTED:
                # update params
                pass
            # Run 'Each Frame' code from code
            if block_counter==1:
                 title_ins_re_block.setText('Real Block 1 - Testing')
            elif block_counter ==2:
                 title_ins_re_block.setText('Real Block 2 - Testing')
            elif block_counter ==3:
                 title_ins_re_block.setText('Real Block 3 - Testing')
#            elif block_counter==4:
#                 title_ins_re_block.setText('Real Block 4 - Testing') 
            
            # *key_resp_ins_re_block* updates
            waitOnFlip = False
            
            # if key_resp_ins_re_block is starting this frame...
            if key_resp_ins_re_block.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_ins_re_block.frameNStart = frameN  # exact frame index
                key_resp_ins_re_block.tStart = t  # local t and not account for scr refresh
                key_resp_ins_re_block.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_ins_re_block, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_ins_re_block.started')
                # update status
                key_resp_ins_re_block.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_ins_re_block.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_ins_re_block.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_ins_re_block.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_ins_re_block.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_ins_re_block.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_ins_re_block.rt = _key_resp_2_allKeys[-1].rt
            
            # *title_ins_re_block* updates
            
            # if title_ins_re_block is starting this frame...
            if title_ins_re_block.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                title_ins_re_block.frameNStart = frameN  # exact frame index
                title_ins_re_block.tStart = t  # local t and not account for scr refresh
                title_ins_re_block.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(title_ins_re_block, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'title_ins_re_block.started')
                # update status
                title_ins_re_block.status = STARTED
                title_ins_re_block.setAutoDraw(True)
            
            # if title_ins_re_block is active this frame...
            if title_ins_re_block.status == STARTED:
                # update params
                pass
            # Run 'Each Frame' code from code_21
            ##STIMULUS TRIGGERS##
            #Check to see if the stimulus is presented this frame
            if ins_re_block.status == STARTED and not stimulus_pulse_start_started:
                win.callOnFlip(send_trigger, 17)
                lsl_outlet.push_sample(['RE_BLOCK_INSTRUCT_POST'])
                stimulus_pulse_start_start_time = globalClock.getTime()
                stimulus_pulse_start_started = True

            if stimulus_pulse_start_started and not stimulus_pulse_start_ended:
                if globalClock.getTime() - stimulus_pulse_start_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_start_ended = True

            # Run 'Each Frame' code from code_20
            if key_resp_ins_re_block.keys == 'space' and not stimulus_pulse_block_started:
                win.callOnFlip(send_trigger, eeg_trig_b)
                lsl_outlet.push_sample([f'block_start_{eeg_trig_b}'])
                stimulus_pulse_block_start_time = globalClock.getTime()
                stimulus_pulse_block_started = True

            if stimulus_pulse_block_started and not stimulus_pulse_block_ended:
                if globalClock.getTime() - stimulus_pulse_block_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_block_ended = True
                    
            if stimulus_pulse_block_started and stimulus_pulse_block_ended and not pause_ended:
                core.wait(0.01)
                pause_ended = True
             
            if pause_ended:
                continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                Instruct_block.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Instruct_block.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "Instruct_block" ---
        for thisComponent in Instruct_block.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Instruct_block
        Instruct_block.tStop = globalClock.getTime(format='float')
        Instruct_block.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Instruct_block.stopped', Instruct_block.tStop)
        # check responses
        if key_resp_ins_re_block.keys in ['', [], None]:  # No response was made
            key_resp_ins_re_block.keys = None
        trials.addData('key_resp_ins_re_block.keys',key_resp_ins_re_block.keys)
        if key_resp_ins_re_block.keys != None:  # we had a response
            trials.addData('key_resp_ins_re_block.rt', key_resp_ins_re_block.rt)
        # the Routine "Instruct_block" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # set up handler to look after randomisation of conditions etc
        part_2 = thisTrial['part_2']
        part_2_path = os.path.join(session_design_dir, part_2)

        trials_2 = data.TrialHandler2(
            name='trials_2',
            nReps=1.0, 
            method='random', 
            extraInfo=expInfo, 
            originPath=-1, 
            trialList=data.importConditions(part_2_path), 
            seed=None, 
        )
        # add the loop to the experiment
        thisExp.addLoop(trials_2)
        # so we can initialise stimuli with some values
        thisTrial_2 = trials_2.trialList[0]
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_2.rgb)
        if thisTrial_2 != None:
            for paramName in thisTrial_2:
                globals()[paramName] = thisTrial_2[paramName]
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        
        for thisTrial_2 in trials_2:
            currentLoop = trials_2
            trials_trig = thisTrial_2['trials_trig']
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            # abbreviate parameter names if possible (e.g. rgb = thisTrial_2.rgb)
            if thisTrial_2 != None:
                for paramName in thisTrial_2:
                    globals()[paramName] = thisTrial_2[paramName]
            
            # --- Prepare to start Routine "trial_counter" ---
            # create an object to store info about Routine trial_counter
            trial_counter = data.Routine(
                name='trial_counter',
                components=[trial_counter_re],
            )
            trial_counter.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from code_7
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_trial_started = False
            stimulus_pulse_trial_ended = False
            # store start times for trial_counter
            trial_counter.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            trial_counter.tStart = globalClock.getTime(format='float')
            trial_counter.status = STARTED
            thisExp.addData('trial_counter.started', trial_counter.tStart)
            trial_counter.maxDuration = None
            # keep track of which components have finished
            trial_counterComponents = trial_counter.components
            for thisComponent in trial_counter.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "trial_counter" ---
            # if trial has changed, end Routine now
            if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
                continueRoutine = False
            trial_counter.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 0.1:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *trial_counter_re* updates
                
                # if trial_counter_re is starting this frame...
                if trial_counter_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    trial_counter_re.frameNStart = frameN  # exact frame index
                    trial_counter_re.tStart = t  # local t and not account for scr refresh
                    trial_counter_re.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(trial_counter_re, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'trial_counter_re.started')
                    # update status
                    trial_counter_re.status = STARTED
                    trial_counter_re.setAutoDraw(True)
                
                # if trial_counter_re is active this frame...
                if trial_counter_re.status == STARTED:
                    # update params
                    pass
                
                # if trial_counter_re is stopping this frame...
                if trial_counter_re.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > trial_counter_re.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        trial_counter_re.tStop = t  # not accounting for scr refresh
                        trial_counter_re.tStopRefresh = tThisFlipGlobal  # on global time
                        trial_counter_re.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'trial_counter_re.stopped')
                        # update status
                        trial_counter_re.status = FINISHED
                        trial_counter_re.setAutoDraw(False)
                # Run 'Each Frame' code from code_7
                if trial_counter_re.status == STARTED and not stimulus_pulse_trial_started:
                    win.callOnFlip(send_trigger, trials_trig)
                    lsl_outlet.push_sample([f'trial_{trials_trig}'])
                    stimulus_pulse_trial_start_time = globalClock.getTime()
                    stimulus_pulse_trial_started = True

                if stimulus_pulse_trial_started and not stimulus_pulse_trial_ended:
                    if globalClock.getTime() - stimulus_pulse_trial_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_trial_ended = True
                
                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer], 
                        playbackComponents=[]
                    )
                    # skip the frame we paused on
                    continue
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    trial_counter.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in trial_counter.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                if not continueRoutine:
                    trial_counter.forceEnded = True
                    break
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "trial_counter" ---
            for thisComponent in trial_counter.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for trial_counter
            trial_counter.tStop = globalClock.getTime(format='float')
            trial_counter.tStopRefresh = tThisFlipGlobal
            thisExp.addData('trial_counter.stopped', trial_counter.tStop)
            if trial_counter.maxDurationReached:
                routineTimer.addTime(-trial_counter.maxDuration)
            elif trial_counter.forceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-0.100000)
            
            # --- Prepare to start Routine "Retrieval" ---
            # create an object to store info about Routine Retrieval
            Retrieval = data.Routine(
                name='Retrieval',
                components=[fixation_re, right_text, left_text, word_re, sound_re, key_resp_on, timeout_text_on],
            )
            Retrieval.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat

            #words
            word_re.setText(word)
            right_text.setText(right_word)
            left_text.setText(left_word)

            #sounds
            soundfileName = thisTrial_2['soundfile']
            soundfilePath = findSoundPath(soundfile)
            _sound_duration_re = 1.0 if test else 6.0
            sound_re.setSound(soundfilePath, secs=_sound_duration_re, hamming=True)
            sound_re.setVolume(1.0, log=False)
            sound_re.seek(0)


            oldNew = thisTrial_2['old_new']

            if oldNew == 'Old':
                folder = os.path.join(project_root, 'sounds')
            elif oldNew == "New":
                folder = os.path.join(project_root, 'sounds')
            else:
                raise ValueError(f"Unexpected old_new value '{oldNew}' for {soundfileName}")

            # create starting attributes for key_resp_on
            key_resp_on.keys = []
            key_resp_on.rt = []
            _key_resp_3_allKeys = []
            # Run 'Begin Routine' code from code_8
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_1_started = False
            stimulus_pulse_1_ended = False
            # Run 'Begin Routine' code from code_9
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_2_started = False
            stimulus_pulse_2_ended = False
            # Run 'Begin Routine' code from code_10
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_left_started = False
            stimulus_pulse_left_ended = False
            
            pause_left_ended = False
            
            # Run 'Begin Routine' code from code_11
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_right_started = False
            stimulus_pulse_right_ended = False
            
            pause_right_ended = False

            # Timeout tracking for Retrieval (Old/New)
            on_timed_out = False
            stimulus_pulse_timeout_on_started = False
            stimulus_pulse_timeout_on_ended = False

            
            # store start times for Retrieval
            Retrieval.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Retrieval.tStart = globalClock.getTime(format='float')
            Retrieval.status = STARTED
            thisExp.addData('Retrieval.started', Retrieval.tStart)
            Retrieval.maxDuration = None
            # keep track of which components have finished
            RetrievalComponents = Retrieval.components
            for thisComponent in Retrieval.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            # Initialize timeout columns for Retrieval
            thisExp.addData('timeout_text_on.started', None)
            thisExp.addData('timeout_text_on.stopped', None)

            # --- Run Routine "Retrieval" ---
            # if trial has changed, end Routine now
            if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
                continueRoutine = False
            Retrieval.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *fixation_re* updates
                
                # if fixation_re is starting this frame...
                if fixation_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    fixation_re.frameNStart = frameN  # exact frame index
                    fixation_re.tStart = t  # local t and not account for scr refresh
                    fixation_re.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(fixation_re, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_re.started')
                    # update status
                    fixation_re.status = STARTED
                    fixation_re.setAutoDraw(True)
                
                # if fixation_re is active this frame...
                if fixation_re.status == STARTED:
                    # update params
                    pass
                
                # if fixation_re is stopping this frame...
                if fixation_re.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > fixation_re.tStartRefresh + 1.00-frameTolerance:
                        # keep track of stop time/frame for later
                        fixation_re.tStop = t  # not accounting for scr refresh
                        fixation_re.tStopRefresh = tThisFlipGlobal  # on global time
                        fixation_re.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'fixation_re.stopped')
                        # update status
                        fixation_re.status = FINISHED
                        fixation_re.setAutoDraw(False)
                
                # *right_text* updates
                
                # if right_text is starting this frame...
                if right_text.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                    # keep track of start time/frame for later
                    right_text.frameNStart = frameN  # exact frame index
                    right_text.tStart = t  # local t and not account for scr refresh
                    right_text.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(right_text, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'right_text.started')
                    # update status
                    right_text.status = STARTED
                    right_text.setAutoDraw(True)
                
                # if right_text is active this frame...
                if right_text.status == STARTED:
                    # update params
                    pass
                
                # *left_text* updates
                
                # if left_text is starting this frame...
                if left_text.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                    # keep track of start time/frame for later
                    left_text.frameNStart = frameN  # exact frame index
                    left_text.tStart = t  # local t and not account for scr refresh
                    left_text.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(left_text, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'left_text.started')
                    # update status
                    left_text.status = STARTED
                    left_text.setAutoDraw(True)
                
                # if left_text is active this frame...
                if left_text.status == STARTED:
                    # update params
                    pass
                
                # *word_re* updates
                
                # if word_re is starting this frame...
                if word_re.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                    # keep track of start time/frame for later
                    word_re.frameNStart = frameN  # exact frame index
                    word_re.tStart = t  # local t and not account for scr refresh
                    word_re.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(word_re, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'word_re.started')
                    # update status
                    word_re.status = STARTED
                    word_re.setAutoDraw(True)
                
                # if word_re is active this frame...
                if word_re.status == STARTED:
                    # update params
                    pass
                
                # *sound_re* updates
                
                # if sound_re is starting this frame...
                if sound_re.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                    # keep track of start time/frame for later
                    sound_re.frameNStart = frameN  # exact frame index
                    sound_re.tStart = t  # local t and not account for scr refresh
                    sound_re.tStartRefresh = tThisFlipGlobal  # on global time
                    # add timestamp to datafile
                    thisExp.addData('sound_re.started', tThisFlipGlobal)
                    # update status
                    sound_re.status = STARTED
                    sound_re.play(when=win)  # sync with win flip
                
                # if sound_re is stopping this frame...
                if sound_re.status == STARTED:
                    if bool(False) or sound_re.isFinished:
                        # keep track of stop time/frame for later
                        sound_re.tStop = t  # not accounting for scr refresh
                        sound_re.tStopRefresh = tThisFlipGlobal  # on global time
                        sound_re.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'sound_re.stopped')
                        # update status
                        sound_re.status = FINISHED
                        sound_re.stop()
                
                # *key_resp_on* updates
                waitOnFlip = False
                
                # if key_resp_on is starting this frame...
                if key_resp_on.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_on.frameNStart = frameN  # exact frame index
                    key_resp_on.tStart = t  # local t and not account for scr refresh
                    key_resp_on.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_on, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_on.started')
                    # update status
                    key_resp_on.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_on.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_on.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_on.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_on.getKeys(keyList=['left','right'], ignoreKeys=["escape"], waitRelease=False)
                    _key_resp_3_allKeys.extend(theseKeys)
                    if len(_key_resp_3_allKeys):
                        key_resp_on.keys = _key_resp_3_allKeys[-1].name  # just the last key pressed
                        key_resp_on.rt = _key_resp_3_allKeys[-1].rt
                        # was this correct?
                        if (key_resp_on.keys == str(position)) or (key_resp_on.keys == position):
                            key_resp_on.corr = 1
                        else:
                            key_resp_on.corr = 0
                # Run 'Each Frame' code from code_8
                if fixation_re.status == STARTED and not stimulus_pulse_1_started:
                    win.callOnFlip(send_trigger, 40)
                    lsl_outlet.push_sample(['RE_FIXATION_POST'])
                    stimulus_pulse_1_start_time = globalClock.getTime()
                    stimulus_pulse_1_started = True

                if stimulus_pulse_1_started and not stimulus_pulse_1_ended:
                    if globalClock.getTime() - stimulus_pulse_1_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_1_ended = True
                # Run 'Each Frame' code from code_9
                if word_re.status == STARTED and not stimulus_pulse_2_started:
                    # Determine word type for LSL marker based on ques_trig value
                    if ques_trig == 20:
                        lsl_marker = f'RE_OBJECT_WORD_POST_{word}'
                    elif ques_trig == 21:
                        lsl_marker = f'RE_SCENE_WORD_POST_{word}'
                    else:  # ques_trig == 22 (new word)
                        lsl_marker = f'RE_NEW_WORD_POST_{word}'
                    win.callOnFlip(send_trigger, ques_trig)
                    lsl_outlet.push_sample([lsl_marker])
                    stimulus_pulse_2_start_time = globalClock.getTime()
                    stimulus_pulse_2_started = True

                if stimulus_pulse_2_started and not stimulus_pulse_2_ended:
                    if globalClock.getTime() - stimulus_pulse_2_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_2_ended = True
                # Run 'Each Frame' code from code_10
                if key_resp_on.keys== 'left' and not stimulus_pulse_left_started:
                    if key_resp_on.corr == 1:
                        win.callOnFlip(send_trigger, 222)
                        lsl_outlet.push_sample(['RE_ON_RESP_LEFT_CORRECT_POST'])
                    else:
                        win.callOnFlip(send_trigger, 221)
                        lsl_outlet.push_sample(['RE_ON_RESP_LEFT_INCORRECT_POST'])
                    stimulus_pulse_left_start_time = globalClock.getTime()
                    stimulus_pulse_left_started = True

                if stimulus_pulse_left_started and not stimulus_pulse_left_ended:
                    if globalClock.getTime() - stimulus_pulse_left_start_time >= 0.005:
                        stimulus_pulse_left_zero_start_time = globalClock.getTime()
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_left_ended = True


                if stimulus_pulse_left_started and stimulus_pulse_left_ended and not pause_left_ended:
                   if globalClock.getTime() - stimulus_pulse_left_zero_start_time >= 0.01:
                      pause_left_ended = True
                      continueRoutine = False
                # Run 'Each Frame' code from code_11
                if key_resp_on.keys =='right' and not stimulus_pulse_right_started:
                    if key_resp_on.corr == 1:
                        win.callOnFlip(send_trigger, 224)
                        lsl_outlet.push_sample(['RE_ON_RESP_RIGHT_CORRECT_POST'])
                    else:
                        win.callOnFlip(send_trigger, 223)
                        lsl_outlet.push_sample(['RE_ON_RESP_RIGHT_INCORRECT_POST'])
                    stimulus_pulse_right_start_time = globalClock.getTime()
                    stimulus_pulse_right_started = True

                if stimulus_pulse_right_started and not stimulus_pulse_right_ended:
                    if globalClock.getTime() - stimulus_pulse_right_start_time >= 0.005:
                        stimulus_pulse_right_zero_start_time = globalClock.getTime()
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_right_ended = True

                if stimulus_pulse_right_started and stimulus_pulse_right_ended and not pause_right_ended:
                   if globalClock.getTime() - stimulus_pulse_right_zero_start_time >= 0.01:
                      pause_right_ended = True
                      continueRoutine = False

                # Run 'Each Frame' code for timeout handling
                if key_resp_on.status == STARTED:
                    if not on_timed_out and tThisFlipGlobal > key_resp_on.tStartRefresh + 10.0 - frameTolerance:
                        on_timed_out = True
                        key_resp_on.keys = "none"
                        key_resp_on.rt = None
                        key_resp_on.corr = None
                        fixation_re.setAutoDraw(False)
                        word_re.setAutoDraw(False)
                        sound_re.pause()
                        right_text.setAutoDraw(False)
                        left_text.setAutoDraw(False)
                        fixation_re.status = FINISHED
                        word_re.status = FINISHED
                        right_text.status = FINISHED
                        left_text.status = FINISHED
                        key_resp_on.status = FINISHED
                        timeout_text_on.status = STARTED
                        timeout_text_on.setAutoDraw(True)
                        thisExp.timestampOnFlip(win, 'timeout_text_on.started')
                        win.callOnFlip(send_trigger, 46)
                        lsl_outlet.push_sample(['RE_ON_RESP_TIMEOUT_POST'])
                        stimulus_pulse_timeout_on_start_time = globalClock.getTime()
                        stimulus_pulse_timeout_on_started = True
                        defaultKeyboard.getKeys(keyList=['space'])

                if stimulus_pulse_timeout_on_started and not stimulus_pulse_timeout_on_ended:
                    if globalClock.getTime() - stimulus_pulse_timeout_on_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_timeout_on_ended = True

                # *timeout_text_on* updates (shown after 10s timeout)
                # Handled above - shown when timeout_triggered

                # Check for space key after timeout to continue
                if timeout_text_on.status == STARTED:
                    timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                    if len(timeout_keys) > 0:
                        # Mark timeout ins_re as FINISHED so component loop doesn't reset continueRoutine
                        timeout_text_on.status = FINISHED
                        # Space pressed, end routine
                        continueRoutine = False

                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer], 
                        playbackComponents=[sound_re]
                    )
                    # skip the frame we paused on
                    continue
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    Retrieval.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Retrieval.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Retrieval" ---
            for thisComponent in Retrieval.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Retrieval
            Retrieval.tStop = globalClock.getTime(format='float')
            Retrieval.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Retrieval.stopped', Retrieval.tStop)
            # Handle timeout_text_on: add stopped timestamp if it was shown
            if on_timed_out:
                thisExp.timestampOnFlip(win, 'timeout_text_on.stopped')
            sound_re.pause()  # ensure sound has stopped at end of Routine
            # check responses
            if key_resp_on.keys in ['', [], None]:  # No response was made
                key_resp_on.keys = None
                # was no response the correct answer?!
                if str(position).lower() == 'none':
                   key_resp_on.corr = 1;  # correct non-response
                else:
                   key_resp_on.corr = 0;  # failed to respond (incorrectly)
            # store data for trials_2 (TrialHandler)
            trials_2.addData('key_resp_on.keys',key_resp_on.keys)
            trials_2.addData('key_resp_on.corr', key_resp_on.corr)
            if key_resp_on.keys != None:  # we had a response
                trials_2.addData('key_resp_on.rt', key_resp_on.rt)
            # the Routine "Retrieval" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            
            # --- Prepare to start Routine "Retrieval_2" ---
            # create an object to store info about Routine Retrieval_2
            Retrieval_2 = data.Routine(
                name='Retrieval_2',
                components=[word_re_2, scene_text, object_text, key_resp_so, timeout_text_so],
            )
            Retrieval_2.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            word_re_2.setText(word)
            scene_text.setText('Scene')
            object_text.setText('Object')
            # create starting attributes for key_resp_so
            key_resp_so.keys = []
            key_resp_so.rt = []
            _key_resp_4_allKeys = []
            # Run 'Begin Routine' code from code_12
            stimulus_pulse_22_started = False
            stimulus_pulse_22_ended = False
            
            # Show Object/Scene selection when Old is selected, regardless of if correct
            said_old = False
            if key_resp_on.keys == 'left' and left_word == 'Old':
                said_old = True
            elif key_resp_on.keys == 'right' and right_word == 'Old':
                said_old = True

            # Only skip Retrieval_2 if participant did NOT respond "Old"
            if not said_old:
                continueRoutine = False
             
            
            # Run 'Begin Routine' code from code_13
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_sce_started = False
            stimulus_pulse_sce_ended = False
            
            pause_sce_ended = False
            
            stimulus_pulse_sce_start_time = False
            stimulus_pulse_sce_zero_start_time = False
            # Run 'Begin Routine' code from code_14
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_obj_started = False
            stimulus_pulse_obj_ended = False
            
            pause_obj_ended = False
            
            stimulus_pulse_obj_start_time = False
            stimulus_pulse_obj_zero_start_time = False

            # Timeout tracking for Retrieval_2 (Scene/Object)
            so_timed_out = False
            stimulus_pulse_timeout_so_started = False
            stimulus_pulse_timeout_so_ended = False

            # store start times for Retrieval_2 (only if routine runs)
            if said_old:
                Retrieval_2.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
                Retrieval_2.tStart = globalClock.getTime(format='float')
                Retrieval_2.status = STARTED
                thisExp.addData('Retrieval_2.started', Retrieval_2.tStart)
            else:
                # Add empty value for consistent columns when routine is skipped
                thisExp.addData('Retrieval_2.started', None)
            Retrieval_2.maxDuration = None
            # keep track of which components have finished
            Retrieval_2Components = Retrieval_2.components
            for thisComponent in Retrieval_2.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            # Initialize timeout columns for Retrieval_2 (only if routine runs)
            if said_old:
                thisExp.addData('timeout_text_so.started', None)
                thisExp.addData('timeout_text_so.stopped', None)

            # --- Run Routine "Retrieval_2" ---
            # if trial has changed, end Routine now
            if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
                continueRoutine = False
            Retrieval_2.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *word_re_2* updates
                
                # if word_re_2 is starting this frame...
                if word_re_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    word_re_2.frameNStart = frameN  # exact frame index
                    word_re_2.tStart = t  # local t and not account for scr refresh
                    word_re_2.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(word_re_2, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'word_re_2.started')
                    # update status
                    word_re_2.status = STARTED
                    word_re_2.setAutoDraw(True)
                
                # if word_re_2 is active this frame...
                if word_re_2.status == STARTED:
                    # update params
                    pass
                
                # *scene_text* updates
                
                # if scene_text is starting this frame...
                if scene_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    scene_text.frameNStart = frameN  # exact frame index
                    scene_text.tStart = t  # local t and not account for scr refresh
                    scene_text.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(scene_text, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'scene_text.started')
                    # update status
                    scene_text.status = STARTED
                    scene_text.setAutoDraw(True)
                
                # if scene_text is active this frame...
                if scene_text.status == STARTED:
                    # update params
                    pass
                
                # *object_text* updates
                
                # if object_text is starting this frame...
                if object_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    object_text.frameNStart = frameN  # exact frame index
                    object_text.tStart = t  # local t and not account for scr refresh
                    object_text.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(object_text, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'object_text.started')
                    # update status
                    object_text.status = STARTED
                    object_text.setAutoDraw(True)
                
                # if object_text is active this frame...
                if object_text.status == STARTED:
                    # update params
                    pass
                
                # *key_resp_so* updates
                waitOnFlip = False
                
                # if key_resp_so is starting this frame...
                if key_resp_so.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_so.frameNStart = frameN  # exact frame index
                    key_resp_so.tStart = t  # local t and not account for scr refresh
                    key_resp_so.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_so, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_so.started')
                    # update status
                    key_resp_so.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_so.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_so.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_so.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_so.getKeys(keyList=['left','right'], ignoreKeys=["escape"], waitRelease=False)
                    _key_resp_4_allKeys.extend(theseKeys)
                    if len(_key_resp_4_allKeys):
                        key_resp_so.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                        key_resp_so.rt = _key_resp_4_allKeys[-1].rt
                        # was this correct?
                        if (key_resp_so.keys == str(corrImage)) or (key_resp_so.keys == corrImage):
                            key_resp_so.corr = 1
                        else:
                            key_resp_so.corr = 0
                # Run 'Each Frame' code from code_12
                if word_re_2.status == STARTED and not stimulus_pulse_22_started:
                    # Determine word type for LSL marker based on ques_trig_sceobj value
                    if ques_trig_sceobj == 26:
                        lsl_marker = f'RE_OBJECT_WORD_2_POST_{word}'
                    elif ques_trig_sceobj == 27:
                        lsl_marker = f'RE_SCENE_WORD_2_POST_{word}'
                    else:  # ques_trig_sceobj == 45 (new word)
                        lsl_marker = f'RE_NEW_WORD_2_POST_{word}'
                    win.callOnFlip(send_trigger, ques_trig_sceobj)
                    lsl_outlet.push_sample([lsl_marker])
                    stimulus_pulse_22_start_time = globalClock.getTime()
                    stimulus_pulse_22_started = True

                if stimulus_pulse_22_started and not stimulus_pulse_22_ended:
                    if globalClock.getTime() - stimulus_pulse_22_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_22_ended = True
                # Run 'Each Frame' code from code_13
                if key_resp_so.keys== 'left' and not stimulus_pulse_sce_started:
                    if key_resp_so.corr == 1:
                        win.callOnFlip(send_trigger, 226)
                        lsl_outlet.push_sample(['RE_SCENE_RESP_CORRECT_POST'])
                    else:
                        win.callOnFlip(send_trigger, 225)
                        lsl_outlet.push_sample(['RE_SCENE_RESP_INCORRECT_POST'])
                    stimulus_pulse_sce_start_time = globalClock.getTime()
                    stimulus_pulse_sce_started = True

                if stimulus_pulse_sce_started and not stimulus_pulse_sce_ended:
                    if globalClock.getTime() - stimulus_pulse_sce_start_time >= 0.005:
                        stimulus_pulse_sce_zero_start_time = globalClock.getTime()
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_sce_ended = True


                if stimulus_pulse_sce_started and stimulus_pulse_sce_ended and not pause_sce_ended:
                   if globalClock.getTime() - stimulus_pulse_sce_zero_start_time >= 0.01:
                      pause_sce_ended = True
                      continueRoutine = False
                # Run 'Each Frame' code from code_14
                if key_resp_so.keys =='right' and not stimulus_pulse_obj_started:
                    if key_resp_so.corr == 1:
                        win.callOnFlip(send_trigger, 228)
                        lsl_outlet.push_sample(['RE_OBJECT_RESP_CORRECT_POST'])
                    else:
                        win.callOnFlip(send_trigger, 227)
                        lsl_outlet.push_sample(['RE_OBJECT_RESP_INCORRECT_POST'])
                    stimulus_pulse_obj_start_time = globalClock.getTime()
                    stimulus_pulse_obj_started = True

                if stimulus_pulse_obj_started and not stimulus_pulse_obj_ended:
                    if globalClock.getTime() - stimulus_pulse_obj_start_time >= 0.005:
                        stimulus_pulse_obj_zero_start_time = globalClock.getTime()
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_obj_ended = True

                if stimulus_pulse_obj_started and stimulus_pulse_obj_ended and not pause_obj_ended:
                   if globalClock.getTime() - stimulus_pulse_obj_zero_start_time >= 0.01:
                      pause_obj_ended = True
                      continueRoutine = False

                # Run 'Each Frame' code for timeout handling
                if said_old and key_resp_so.status == STARTED:
                    if not so_timed_out and tThisFlipGlobal > key_resp_so.tStartRefresh + 10.0 - frameTolerance:
                        so_timed_out = True
                        key_resp_so.keys = "none"
                        key_resp_so.rt = None
                        key_resp_so.corr = None
                        word_re_2.setAutoDraw(False)
                        scene_text.setAutoDraw(False)
                        object_text.setAutoDraw(False)
                        word_re_2.status = FINISHED
                        scene_text.status = FINISHED
                        object_text.status = FINISHED
                        key_resp_so.status = FINISHED
                        timeout_text_so.status = STARTED
                        timeout_text_so.setAutoDraw(True)
                        thisExp.timestampOnFlip(win, 'timeout_text_so.started')
                        win.callOnFlip(send_trigger, 47)
                        lsl_outlet.push_sample(['RE_SO_RESP_TIMEOUT_POST'])
                        stimulus_pulse_timeout_so_start_time = globalClock.getTime()
                        stimulus_pulse_timeout_so_started = True
                        defaultKeyboard.getKeys(keyList=['space'])

                if stimulus_pulse_timeout_so_started and not stimulus_pulse_timeout_so_ended:
                    if globalClock.getTime() - stimulus_pulse_timeout_so_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_timeout_so_ended = True

                # Check for space key after timeout to continue
                if said_old and timeout_text_so.status == STARTED:
                    timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                    if len(timeout_keys) > 0:
                        # Mark timeout ins_re as FINISHED so component loop doesn't reset continueRoutine
                        timeout_text_so.status = FINISHED
                        # Space pressed, end routine
                        continueRoutine = False

                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer], 
                        playbackComponents=[]
                    )
                    # skip the frame we paused on
                    continue
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    Retrieval_2.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Retrieval_2.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Retrieval_2" ---
            for thisComponent in Retrieval_2.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Retrieval_2 (only if routine ran)
            if said_old:
                Retrieval_2.tStop = globalClock.getTime(format='float')
                Retrieval_2.tStopRefresh = tThisFlipGlobal
                thisExp.addData('Retrieval_2.stopped', Retrieval_2.tStop)
                # Handle timeout_text_so: add stopped timestamp if it was shown
                if so_timed_out:
                    thisExp.timestampOnFlip(win, 'timeout_text_so.stopped')
            else:
                # Add empty value for consistent columns when routine is skipped
                thisExp.addData('Retrieval_2.stopped', None)
            # check responses
            if key_resp_so.keys in ['', [], None]:  # No response was made
                key_resp_so.keys = None
                # was no response the correct answer?!
                if str(corrImage).lower() == 'none':
                   key_resp_so.corr = 1;  # correct non-response
                else:
                   key_resp_so.corr = 0;  # failed to respond (incorrectly)
            # store data for trials_2 (TrialHandler) (exclude scene/object selection for incorrect "old")
            valid_sceobj = (old_new == 'Old')

            if valid_sceobj and key_resp_so.keys != None:
                trials_2.addData('key_resp_so.keys', key_resp_so.keys)
                trials_2.addData('key_resp_so.corr', key_resp_so.corr)
                if key_resp_so.keys is not None:
                    trials_2.addData('key_resp_so.rt', key_resp_so.rt)
            else:
                trials_2.addData('key_resp_so.keys', None)
                trials_2.addData('key_resp_so.corr', None)
                trials_2.addData('key_resp_so.rt', None)
            # the Routine "Retrieval_2" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            
            # --- Prepare to start Routine "Confidence" ---
            # create an object to store info about Routine Confidence
            Confidence = data.Routine(
                name='Confidence',
                components=[slider, text_slider, key_resp_slider, timeout_text_slider],
            )
            Confidence.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from code_16
            # Determine whether participant selected "Old"
            said_old = False
            if key_resp_on.keys == 'left' and left_word == 'Old':
                said_old = True
            elif key_resp_on.keys == 'right' and right_word == 'Old':
                said_old = True

            # Skip Confidence if participant did NOT respond "Old" OR if Retrieval_2 timed out
            so_timed_out = (key_resp_so.keys == "none")
            if not said_old or so_timed_out:
                continueRoutine = False
                # Add empty column values when routine is skipped
                thisExp.addData('timeout_text_slider.started', None)
                thisExp.addData('timeout_text_slider.stopped', None)
            
            
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_confi_started = False
            stimulus_pulse_confi_ended = False
            



            # Run 'Begin Routine' code from code_17
            slider_response = 0
            slider_response_rt = None
            
            stimulus_pulse_1_started = False
            stimulus_pulse_1_ended = False
            
            stimulus_pulse_2_started = False
            stimulus_pulse_2_ended = False
            
            stimulus_pulse_3_started = False
            stimulus_pulse_3_ended = False
            
            stimulus_pulse_4_started = False
            stimulus_pulse_4_ended = False
            
            stimulus_pulse_5_started = False
            stimulus_pulse_5_ended = False

            # Timeout tracking for Confidence
            conf_timed_out = False
            stimulus_pulse_timeout_conf_started = False
            stimulus_pulse_timeout_conf_ended = False

            slider.reset()
            event.clearEvents(eventType='keyboard')  # Clear buffered keys from previous routine
            text_slider.setText('How confident are you with your answer? Use the number keys to select from 1-5 (1 = least confident, 5 = most confident). Press space to confirm or another number key if you want to change your selection. ')
            # create starting attributes for key_resp_slider
            key_resp_slider.keys = []
            key_resp_slider.rt = []
            _key_resp_5_allKeys = []
            # store start times for Confidence
            Confidence.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Confidence.tStart = globalClock.getTime(format='float')
            Confidence.status = STARTED
            thisExp.addData('Confidence.started', Confidence.tStart)
            # Initialize timeout columns for Confidence (only if routine runs)
            if said_old:
                thisExp.addData('timeout_text_slider.started', None)
                thisExp.addData('timeout_text_slider.stopped', None)
            Confidence.maxDuration = None
            # keep track of which components have finished
            ConfidenceComponents = Confidence.components
            for thisComponent in Confidence.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "Confidence" ---
            # if trial has changed, end Routine now
            if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
                continueRoutine = False
            Confidence.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *slider* updates
                
                # if slider is starting this frame...
                if slider.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    slider.frameNStart = frameN  # exact frame index
                    slider.tStart = t  # local t and not account for scr refresh
                    slider.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(slider, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'slider.started')
                    # update status
                    slider.status = STARTED
                    slider.setAutoDraw(True)
                
                # if slider is active this frame...
                if slider.status == STARTED:
                    # update params
                    pass
                
                # Check slider for response to end Routine
                if slider.getRating() is not None and slider.status == STARTED:
                    continueRoutine = False
                
                # *text_slider* updates
                
                # if text_slider is starting this frame...
                if text_slider.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    text_slider.frameNStart = frameN  # exact frame index
                    text_slider.tStart = t  # local t and not account for scr refresh
                    text_slider.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text_slider, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_slider.started')
                    # update status
                    text_slider.status = STARTED
                    text_slider.setAutoDraw(True)
                
                # if text_slider is active this frame...
                if text_slider.status == STARTED:
                    # update params
                    pass
                
                # *key_resp_slider* updates
                waitOnFlip = False
                
                # if key_resp_slider is starting this frame...
                if key_resp_slider.status == NOT_STARTED and slider.getMarkerPos():
                    # keep track of start time/frame for later
                    key_resp_slider.frameNStart = frameN  # exact frame index
                    key_resp_slider.tStart = t  # local t and not account for scr refresh
                    key_resp_slider.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_slider, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_slider.started')
                    # update status
                    key_resp_slider.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_slider.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_slider.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_slider.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_slider.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                    _key_resp_5_allKeys.extend(theseKeys)
                    if len(_key_resp_5_allKeys):
                        key_resp_slider.keys = _key_resp_5_allKeys[-1].name  # just the last key pressed
                        key_resp_slider.rt = _key_resp_5_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False
                # Run 'Each Frame' code from code_16
                if text_slider.status == STARTED and not stimulus_pulse_confi_started:
                    win.callOnFlip(send_trigger, 50)
                    lsl_outlet.push_sample(['CONFIDENCE_ONSET_POST'])
                    stimulus_pulse_confi_start_time = globalClock.getTime()
                    stimulus_pulse_confi_started = True

                if stimulus_pulse_confi_started and not stimulus_pulse_confi_ended:
                    if globalClock.getTime() - stimulus_pulse_confi_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_confi_ended = True
                # Run 'Each Frame' code from code_17
                if not conf_timed_out:
                    keys= event.getKeys()
                    if len(keys):
                        if '1' in keys or 'num_1' in keys:
                            slider.markerPos=1
                            slider_response= slider.getMarkerPos()
                            if slider_response_rt is None:
                                slider_response_rt = t
                            if slider.markerPos == 1 and not stimulus_pulse_1_started:
                                win.callOnFlip(send_trigger, 231)
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_1_POST'])
                                stimulus_pulse_1_start_time = globalClock.getTime()
                                stimulus_pulse_1_started = True

                            if stimulus_pulse_1_started and not stimulus_pulse_1_ended:
                                if globalClock.getTime() - stimulus_pulse_1_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_1_ended = True
                        elif '2' in keys or 'num_2' in keys:
                            slider.markerPos=2
                            slider_response= slider.getMarkerPos()
                            if slider_response_rt is None:
                                slider_response_rt = t
                            if slider.markerPos == 2 and not stimulus_pulse_2_started:
                                win.callOnFlip(send_trigger, 232)
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_2_POST'])
                                stimulus_pulse_2_start_time = globalClock.getTime()
                                stimulus_pulse_2_started = True

                            if stimulus_pulse_2_started and not stimulus_pulse_2_ended:
                                if globalClock.getTime() - stimulus_pulse_2_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_2_ended = True
                    
                            #If it's time to end the pulse, reset the value to "0"
                            #so that we don't continue sending triggers on every frame
                            if stimulus_pulse_2_started and not stimulus_pulse_2_ended:
                                if globalClock.getTime() - stimulus_pulse_2_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_2_ended = True
                        elif '3' in keys or 'num_3' in keys:
                            slider.markerPos=3
                            slider_response= slider.getMarkerPos()
                            if slider_response_rt is None:
                                slider_response_rt = t
                            if slider.markerPos == 3 and not stimulus_pulse_3_started:
                                win.callOnFlip(send_trigger, 233)
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_3_POST'])
                                stimulus_pulse_3_start_time = globalClock.getTime()
                                stimulus_pulse_3_started = True

                            if stimulus_pulse_3_started and not stimulus_pulse_3_ended:
                                if globalClock.getTime() - stimulus_pulse_3_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_3_ended = True
                        elif '4' in keys or 'num_4' in keys:
                            slider.markerPos=4
                            slider_response= slider.getMarkerPos()
                            if slider_response_rt is None:
                                slider_response_rt = t
                            if slider.markerPos == 4 and not stimulus_pulse_4_started:
                                win.callOnFlip(send_trigger, 234)
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_4_POST'])
                                stimulus_pulse_4_start_time = globalClock.getTime()
                                stimulus_pulse_4_started = True

                            if stimulus_pulse_4_started and not stimulus_pulse_4_ended:
                                if globalClock.getTime() - stimulus_pulse_4_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_4_ended = True
                        elif '5' in keys or 'num_5' in keys:
                            slider.markerPos=5
                            slider_response= slider.getMarkerPos()
                            if slider_response_rt is None:
                                slider_response_rt = t
                            if slider.markerPos == 5 and not stimulus_pulse_5_started:
                                win.callOnFlip(send_trigger, 235)
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_5_POST'])
                                stimulus_pulse_5_start_time = globalClock.getTime()
                                stimulus_pulse_5_started = True

                            if stimulus_pulse_5_started and not stimulus_pulse_5_ended:
                                if globalClock.getTime() - stimulus_pulse_5_start_time >= 0.005:
                                    win.callOnFlip(send_trigger, 0)
                                    stimulus_pulse_5_ended = True

                stimulus_pulse_1_started = False
                stimulus_pulse_1_ended = False
                
                stimulus_pulse_2_started = False
                stimulus_pulse_2_ended = False
                
                stimulus_pulse_3_started = False
                stimulus_pulse_3_ended = False
                
                stimulus_pulse_4_started = False
                stimulus_pulse_4_ended = False
                
                stimulus_pulse_5_started = False
                stimulus_pulse_5_ended = False

                # Run 'Each Frame' code for timeout handling
                if said_old and slider.status == STARTED:
                    if not conf_timed_out and tThisFlipGlobal > slider.tStartRefresh + 10.0 - frameTolerance:
                        conf_timed_out = True
                        slider_response = "none"
                        slider_response_rt = None
                        key_resp_slider.keys = "none"
                        key_resp_slider.rt = None
                        text_slider.setAutoDraw(False)
                        slider.setAutoDraw(False)
                        slider.status = FINISHED
                        text_slider.status = FINISHED
                        key_resp_slider.status = FINISHED
                        timeout_text_slider.status = STARTED
                        timeout_text_slider.setAutoDraw(True)
                        thisExp.timestampOnFlip(win, 'timeout_text_slider.started')
                        win.callOnFlip(send_trigger, 48)
                        lsl_outlet.push_sample(['CONFIDENCE_RESP_TIMEOUT_POST'])
                        stimulus_pulse_timeout_conf_start_time = globalClock.getTime()
                        stimulus_pulse_timeout_conf_started = True
                        defaultKeyboard.getKeys(keyList=['space'])

                if stimulus_pulse_timeout_conf_started and not stimulus_pulse_timeout_conf_ended:
                    if globalClock.getTime() - stimulus_pulse_timeout_conf_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_timeout_conf_ended = True

                # Check for space key after timeout to continue
                if said_old and timeout_text_slider.status == STARTED:
                    timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                    if len(timeout_keys) > 0:
                        # Mark timeout ins_re as FINISHED so component loop doesn't reset continueRoutine
                        timeout_text_slider.status = FINISHED
                        # Space pressed, end routine
                        continueRoutine = False

                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer], 
                        playbackComponents=[]
                    )
                    # skip the frame we paused on
                    continue
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    Confidence.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Confidence.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Confidence" ---
            for thisComponent in Confidence.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Confidence
            Confidence.tStop = globalClock.getTime(format='float')
            Confidence.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Confidence.stopped', Confidence.tStop)
            # Handle timeout_text_slider: add stopped timestamp if it was shown
            if said_old and conf_timed_out:
                thisExp.timestampOnFlip(win, 'timeout_text_slider.stopped')
            # check responses
            if key_resp_slider.keys in ['', [], None]:  # No response was made
                key_resp_slider.keys = None
            trials_2.addData('slider.response', slider.getRating())
            trials_2.addData('slider_response', slider_response)
            trials_2.addData('slider_response.rt', slider_response_rt)
            trials_2.addData('slider.rt', slider.getRT())
            trials_2.addData('key_resp_slider.keys', key_resp_slider.keys)
            if key_resp_slider.keys is not None:
                trials_2.addData('key_resp_slider.rt', key_resp_slider.rt)
            # the Routine "Confidence" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            # --- Prepare to start Routine "Record" ---
            # create an object to store info about Routine Record
            Record = data.Routine(
                name='Record',
                components=[title_record, text_record, mic_record, key_resp_record, timeout_text_record],
            )
            Record.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from code_desc
            # Determine whether participant selected "Old"
            said_old = False
            if key_resp_on.keys == 'left' and left_word == 'Old':
                said_old = True
            elif key_resp_on.keys == 'right' and right_word == 'Old':
                said_old = True

            # Skip Record if participant did NOT respond "Old" OR if Retrieval_2 timed out
            so_timed_out = (key_resp_so.keys == "none")
            if not said_old or so_timed_out:
                continueRoutine = False
                # Add empty column values when routine is skipped
                thisExp.addData('title_record.started', None)
                thisExp.addData('title_record.stopped', None)
                thisExp.addData('text_record.started', None)
                thisExp.addData('text_record.stopped', None)
                thisExp.addData('mic_record.started', None)
                thisExp.addData('mic_record.stopped', None)
                thisExp.addData('key_resp_record.started', None)
                thisExp.addData('key_resp_record.stopped', None)
                thisExp.addData('timeout_text_record.started', None)
                thisExp.addData('timeout_text_record.stopped', None)

            # Initialize recording filename placeholder
            desc_recording_file = ''
            desc_transcription = ''

            # create starting attributes for key_resp_record
            key_resp_record.keys = []
            key_resp_record.rt = []
            _key_resp_record_allKeys = []

            # store start times for Record
            Record.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Record.tStart = globalClock.getTime(format='float')
            Record.status = STARTED
            thisExp.addData('Record.started', Record.tStart)
            Record.maxDuration = None
            # keep track of which components have finished
            RecordComponents = Record.components
            for thisComponent in Record.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1

            # --- Run Routine "Record" ---
            # if trial has changed, end Routine now
            if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
                continueRoutine = False
            Record.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame

                # *title_record* updates

                # if title_record is starting this frame...
                if title_record.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    title_record.frameNStart = frameN  # exact frame index
                    title_record.tStart = t  # local t and not account for scr refresh
                    title_record.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(title_record, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'title_record.started')
                    # update status
                    title_record.status = STARTED
                    title_record.setAutoDraw(True)

                # if title_record is active this frame...
                if title_record.status == STARTED:
                    # update params
                    pass

                # if title_record is stopping this frame...
                if title_record.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > title_record.tStartRefresh + 10.0-frameTolerance:
                        # keep track of stop time/frame for later
                        title_record.tStop = t  # not accounting for scr refresh
                        title_record.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'title_record.stopped')
                        # update status
                        title_record.status = FINISHED
                        title_record.setAutoDraw(False)

                # *text_record* updates

                # if text_record is starting this frame...
                if text_record.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    text_record.frameNStart = frameN  # exact frame index
                    text_record.tStart = t  # local t and not account for scr refresh
                    text_record.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text_record, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_record.started')
                    # update status
                    text_record.status = STARTED
                    text_record.setAutoDraw(True)
                    # Send trigger for Record routine onset
                    win.callOnFlip(send_trigger, 21)
                    lsl_outlet.push_sample(['RECORD_ONSET_POST'])

                # if text_record is active this frame...
                if text_record.status == STARTED:
                    # update params
                    pass

                # if text_record is stopping this frame...
                if text_record.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > text_record.tStartRefresh + 10.0-frameTolerance:
                        # keep track of stop time/frame for later
                        text_record.tStop = t  # not accounting for scr refresh
                        text_record.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'text_record.stopped')
                        # update status
                        text_record.status = FINISHED
                        text_record.setAutoDraw(False)

                # *timeout_text_record* updates (shown after 10s timeout)
                # if timeout_text_record is starting this frame...
                if timeout_text_record.status == NOT_STARTED and text_record.status == FINISHED:
                    # keep track of start time/frame for later
                    timeout_text_record.frameNStart = frameN  # exact frame index
                    timeout_text_record.tStart = t  # local t and not account for scr refresh
                    timeout_text_record.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(timeout_text_record, 'tStartRefresh')  # time at next screen flip
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'timeout_text_record.started')
                    # update status
                    timeout_text_record.status = STARTED
                    timeout_text_record.setAutoDraw(True)
                    # Send trigger for Record timeout onset
                    win.callOnFlip(send_trigger, 29)
                    lsl_outlet.push_sample(['RECORD_RESP_TIMEOUT_POST'])

                # *mic_record* updates

                # if mic_record is starting this frame...
                if mic_record.status == NOT_STARTED and t >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    mic_record.frameNStart = frameN  # exact frame index
                    mic_record.tStart = t  # local t and not account for scr refresh
                    mic_record.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(mic_record, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.addData('mic_record.started', t)
                    # update status
                    mic_record.status = STARTED
                    # start recording with mic_record
                    mic_record.start()

                # if mic_record is active this frame...
                if mic_record.status == STARTED:
                    # update params
                    pass
                    # update recorded clip for mic_record
                    mic_record.poll()

                # if mic_record is stopping this frame...
                if mic_record.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > mic_record.tStartRefresh + 10.0-frameTolerance:
                        # keep track of stop time/frame for later
                        mic_record.tStop = t  # not accounting for scr refresh
                        mic_record.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.addData('mic_record.stopped', t)
                        # update status
                        mic_record.status = FINISHED
                        # stop recording with mic_record
                        mic_record.stop()

                # *key_resp_record* updates
                waitOnFlip = False

                # if key_resp_record is starting this frame...
                if key_resp_record.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_record.frameNStart = frameN  # exact frame index
                    key_resp_record.tStart = t  # local t and not account for scr refresh
                    key_resp_record.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_record, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_record.started')
                    # update status
                    key_resp_record.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_record.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_record.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_record.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_record.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                    _key_resp_record_allKeys = []
                    _key_resp_record_allKeys.extend(theseKeys)
                    if len(_key_resp_record_allKeys):
                        key_resp_record.keys = _key_resp_record_allKeys[-1].name  # just the last key pressed
                        key_resp_record.rt = _key_resp_record_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False
                        # Send trigger for Record response end
                        win.callOnFlip(send_trigger, 22)
                        lsl_outlet.push_sample(['RECORD_RESP_END_POST'])

                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp,
                        win=win,
                        timers=[routineTimer],
                        playbackComponents=[]
                    )
                    # skip the frame we paused on
                    continue

                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    Record.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Record.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished

                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()

            # --- Ending Routine "Record" ---
            for thisComponent in Record.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Record
            Record.tStop = globalClock.getTime(format='float')
            Record.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Record.stopped', Record.tStop)
            
            # Record stop times for components that started but didn't finish naturally
            # (i.e., routine ended early via space press)
            # Use timestampOnFlip for proper timing alignment with started timestamps
            if title_record.status == STARTED:
                thisExp.timestampOnFlip(win, 'title_record.stopped')
            if text_record.status == STARTED:
                thisExp.timestampOnFlip(win, 'text_record.stopped')
            if mic_record.status == STARTED:
                thisExp.addData('mic_record.stopped', Record.tStop)
            if key_resp_record.status == STARTED:
                thisExp.timestampOnFlip(win, 'key_resp_record.stopped')
            # Add timeout_text_record columns: stopped timestamp if shown, None values if not shown
            if timeout_text_record.status == STARTED:
                # timeout_text_record was shown (participant timed out)
                # Use timestampOnFlip for proper timing alignment with started
                thisExp.timestampOnFlip(win, 'timeout_text_record.stopped')
            elif timeout_text_record.status == NOT_STARTED:
                # timeout_text_record was never shown (participant pressed space before timeout)
                thisExp.addData('timeout_text_record.started', None)
                thisExp.addData('timeout_text_record.stopped', None)

            # Save the recording
            if mic_record.status == STARTED:
                mic_record.stop()
            desc_filepath = ''
            descClip = None

            if said_old and Record.status == STARTED:
                # BIDS-compliant filename: sub-{subject}_task-wi_{session}_{time}_{phase}_{word}.wav
                desc_filename = f"sub-{expInfo['participant']}_task-wi_{session}_{time}_retrieval_{word}.wav"
                desc_filepath = os.path.join(descRecFolder, desc_filename)
                
                # On Linux, audio is in the 'recording' list; on Mac/Windows, use bank()
                if sys.platform == 'linux':
                    pass  # Audio extracted from recording list below
                else:
                    result = mic_record.bank(
                        tag=desc_filename.replace('.wav', ''),
                        transcribe='None',
                        config=None
                    )
                    if isinstance(result, tuple):
                        descClip = result[0]
                    else:
                        descClip = result
                desc_recording_file = os.path.join(f'sub-{subject}', session, 'beh', 'audio', desc_filename)
            else:
                desc_recording_file = ''
                desc_transcription = ''

            # Save audio file
            if desc_filepath:
                if sys.platform == 'linux':
                    # Linux/PTB: concatenate all clips from recording list
                    audio_data = None
                    sample_rate = 48000
                    
                    if hasattr(mic_record, 'recording') and len(mic_record.recording) > 0:
                        all_audio = []
                        for clip in mic_record.recording:
                            if hasattr(clip, 'samples'):
                                all_audio.append(clip.samples)
                                if hasattr(clip, 'sampleRate'):
                                    sample_rate = clip.sampleRate
                        if all_audio:
                            audio_data = np.concatenate(all_audio, axis=0)
                    
                    if audio_data is not None and hasattr(audio_data, 'shape') and audio_data.size > 0:
                        sf.write(desc_filepath, audio_data, sample_rate)
                elif descClip is not None:
                    # Mac/Windows: use clip's save method
                    descClip.save(desc_filepath)

            # Add recording data to trial
            trials_2.addData('description_recording_file', desc_recording_file)
            trials_2.addData('description_transcription', desc_transcription)

            # the Routine "Record" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()

            thisExp.nextEntry()

        # --- Prepare to start Routine "Break" ---
        # create an object to store info about Routine Break
        Break = data.Routine(
            name='Break',
            components=[text_break, key_resp_break],
        )
        Break.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        text_break.setText('')
        # create starting attributes for key_resp_break
        key_resp_break.keys = []
        key_resp_break.rt = []
        _key_resp_break_allKeys = []
        # Run 'Begin Routine' code from code_5
        if block_counter==1:
          text_break.setText('You have completed the test section for block 1. You can now take a short break. Please do not take longer than 1 minute for this break. \n\n Press space to continue.')
        elif block_counter ==2:
           text_break.setText('You have completed the test section for block 2. You can now take a short break. Please do not take longer than 1 minute for this break. \n\n Press space to continue.')
        elif block_counter ==3:
            text_break.setText('You have completed the test section for block 3. \n\n Press space to continue.')
#        elif block_counter==4:
#           text_break.setText('You have completed the test section for block 4. Press space to continue.')
        # Run 'Begin Routine' code from code_19
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_breakb_started = False
        stimulus_pulse_breakb_ended = False
        pause_breakb_ended = False
        
        # store start times for Break
        Break.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Break.tStart = globalClock.getTime(format='float')
        Break.status = STARTED
        thisExp.addData('Break.started', Break.tStart)
        Break.maxDuration = None
        # keep track of which components have finished
        BreakComponents = Break.components
        for thisComponent in Break.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "Break" ---
        # if trial has changed, end Routine now
        if isinstance(trials, data.TrialHandler2) and thisTrial.thisN != trials.thisTrial.thisN:
            continueRoutine = False
        Break.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *text_break* updates
            
            # if text_break is starting this frame...
            if text_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_break.frameNStart = frameN  # exact frame index
                text_break.tStart = t  # local t and not account for scr refresh
                text_break.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_break, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_break.started')
                # update status
                text_break.status = STARTED
                text_break.setAutoDraw(True)
            
            # if text_break is active this frame...
            if text_break.status == STARTED:
                # update params
                pass
            
            # *key_resp_break* updates
            waitOnFlip = False
            
            # if key_resp_break is starting this frame...
            if key_resp_break.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_break.frameNStart = frameN  # exact frame index
                key_resp_break.tStart = t  # local t and not account for scr refresh
                key_resp_break.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_break, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_break.started')
                # update status
                key_resp_break.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_break.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_break.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_break.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_break.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_break_allKeys.extend(theseKeys)
                if len(_key_resp_break_allKeys):
                    key_resp_break.keys = _key_resp_break_allKeys[-1].name  # just the last key pressed
                    key_resp_break.rt = _key_resp_break_allKeys[-1].rt
                    # a response ends the routine
                    continueRoutine = False
            # Run 'Each Frame' code from code_19
            if text_break.status == STARTED and not stimulus_pulse_breakb_started:
                win.callOnFlip(send_trigger, 42)
                lsl_outlet.push_sample([f'BREAK_BLOCK_POST_{block_counter}'])
                stimulus_pulse_breakb_start_time = globalClock.getTime()
                stimulus_pulse_breakb_started = True

            if stimulus_pulse_breakb_started and not stimulus_pulse_breakb_ended:
                if globalClock.getTime() - stimulus_pulse_breakb_start_time >= 0.005:
                    stimulus_pulse_breakb_zero_start_time = globalClock.getTime()
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_breakb_ended = True
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer], 
                    playbackComponents=[]
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                Break.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Break.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "Break" ---
        for thisComponent in Break.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Break
        Break.tStop = globalClock.getTime(format='float')
        Break.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Break.stopped', Break.tStop)
        # check responses
        if key_resp_break.keys in ['', [], None]:  # No response was made
            key_resp_break.keys = None
        trials.addData('key_resp_break.keys',key_resp_break.keys)
        if key_resp_break.keys != None:  # we had a response
            trials.addData('key_resp_break.rt', key_resp_break.rt)
        # the Routine "Break" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    # completed 1.0 repeats of 'trials'
    
    
    # --- Prepare to start Routine "Instruct_end_re_post" ---
    # create an object to store info about Routine Instruct_end_re_post
    Instruct_end_re_post = data.Routine(
        name='Instruct_end_re_post',
        components=[text_end_re, key_resp_end_re],
    )
    Instruct_end_re_post.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_end_re
    key_resp_end_re.keys = []
    key_resp_end_re.rt = []
    _key_resp_end_re_allKeys = []
    # Run 'Begin Routine' code from code_22
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_end_started = False
    stimulus_pulse_end_ended = False
    
    # store start times for Instruct_end_re_post
    Instruct_end_re_post.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_end_re_post.tStart = globalClock.getTime(format='float')
    Instruct_end_re_post.status = STARTED
    thisExp.addData('Instruct_end_re_post.started', Instruct_end_re_post.tStart)
    Instruct_end_re_post.maxDuration = None
    # keep track of which components have finished
    Instruct_end_re_postComponents = Instruct_end_re_post.components
    for thisComponent in Instruct_end_re_post.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "Instruct_end_re_post" ---
    Instruct_end_re_post.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_end_re* updates
        
        # if text_end_re is starting this frame...
        if text_end_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_end_re.frameNStart = frameN  # exact frame index
            text_end_re.tStart = t  # local t and not account for scr refresh
            text_end_re.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_end_re, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_end_re.started')
            # update status
            text_end_re.status = STARTED
            text_end_re.setAutoDraw(True)
        
        # if text_end_re is active this frame...
        if text_end_re.status == STARTED:
            # update params
            pass
        
        # *key_resp_end_re* updates
        waitOnFlip = False
        
        # if key_resp_end_re is starting this frame...
        if key_resp_end_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_end_re.frameNStart = frameN  # exact frame index
            key_resp_end_re.tStart = t  # local t and not account for scr refresh
            key_resp_end_re.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_end_re, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_end_re.started')
            # update status
            key_resp_end_re.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_end_re.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_end_re.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_end_re.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_end_re.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_end_re_allKeys.extend(theseKeys)
            if len(_key_resp_end_re_allKeys):
                key_resp_end_re.keys = _key_resp_end_re_allKeys[-1].name  # just the last key pressed
                key_resp_end_re.rt = _key_resp_end_re_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # Run 'Each Frame' code from code_22
        if text_end_re.status == STARTED and not stimulus_pulse_end_started:
            win.callOnFlip(send_trigger, 43)
            lsl_outlet.push_sample(['RE_END_POST'])
            stimulus_pulse_end_start_time = globalClock.getTime()
            stimulus_pulse_end_started = True

        if stimulus_pulse_end_started and not stimulus_pulse_end_ended:
            if globalClock.getTime() - stimulus_pulse_end_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_end_ended = True
                
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer], 
                playbackComponents=[]
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            Instruct_end_re_post.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_end_re_post.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "Instruct_end_re_post" ---
    for thisComponent in Instruct_end_re_post.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_end_re_post
    Instruct_end_re_post.tStop = globalClock.getTime(format='float')
    Instruct_end_re_post.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_end_re_post.stopped', Instruct_end_re_post.tStop)
    # check responses
    if key_resp_end_re.keys in ['', [], None]:  # No response was made
        key_resp_end_re.keys = None
    thisExp.addData('key_resp_end_re.keys',key_resp_end_re.keys)
    if key_resp_end_re.keys != None:  # we had a response
        thisExp.addData('key_resp_end_re.rt', key_resp_end_re.rt)
    # Add experiment end time to expInfo before saving last entry
    expInfo['expEnd'] = data.getDateStr(format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6)
    thisExp.nextEntry()
    # the Routine "Instruct_end_re_post" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    # Run 'End Experiment' code from code_23
    #Close the connection to the serial port
    port.close()

    # mark experiment as finished
    endExperiment(thisExp, win=win)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    test = True,
    thisExp = setupData(expInfo=expInfo)
    subject = expInfo['participant']
    
    # BIDS-compatible subject and session directories
    # Data: data/sub-{subject}/ses-{num}/beh/ (xlsx, csv, psydat, log)
    # Audio: data/sub-{subject}/ses-{num}/audio/ (wav)
    subject_dir = os.path.join(data_dir, f'sub-{subject}')
    session_dir = os.path.join(subject_dir, session)
    beh_dir = os.path.join(session_dir, 'beh')
    
    # Create directories if they don't exist
    if not os.path.exists(beh_dir):
        os.makedirs(beh_dir)
    
    # BIDS-compatible log filename
    bids_basename = f"sub-{subject}_task-wi_{session}_{time}_retrieval"
    logFileName = os.path.join(beh_dir, f"{bids_basename}.log")
    logFile = setupLogging(filename=logFileName)

    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )

    logging.log(level=logging.EXP, msg=f"Experiment started at {expInfo['expStart']}")

    win = setupWindow(expInfo=expInfo)

    devices.update(setupDevices(expInfo, thisExp, win))

    run(
        expInfo=expInfo,
        test=test_mode,
        thisExp=thisExp,
        win=win,
        globalClock='float'
    )

    # expEnd is already set inside run() before last nextEntry()

    quit(thisExp=thisExp, win=win)
