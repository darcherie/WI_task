#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WI Task - Encoding/Retrieval (PRE-SLEEP)

This experiment was adapted from a script created with PsychoPy3 Experiment Builder (v2025.2.4).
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
    parser = argparse.ArgumentParser(description='WI Task - Encoding/Retrieval')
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

# --- Setup global variables (available in all functions) ---

# Script location and project root
script_dir = os.path.dirname(os.path.abspath(__file__))  # tasks/ folder
project_root = os.path.dirname(script_dir)  # WI_task_v2/ folder

# Centralized directories
exp_design_dir = os.path.join(project_root, 'exp_design')
data_dir = os.path.join(project_root, 'data')

# Session-specific paths (BIDS format)
session = _args.session              # ses-01, ses-02, ses-03
session_num = int(session.split('-')[1])  # Extract number: 1, 2, 3
session_design_dir = os.path.join(exp_design_dir, f'Session_{session_num}')
practice_dir = os.path.join(exp_design_dir, 'practice')
time = _args.time                   # pre-sleep, post-sleep

# Stimuli paths (at project root)
objects_dir = os.path.join(project_root, 'objects')
scenes_dir = os.path.join(project_root, 'scenes')
sounds_dir = os.path.join(project_root, 'sounds')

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

    # Fallback: use sounddevice index directly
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
    core.wait(0.05)  # Brief pause to let PTB initialize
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

# --- Custom Sound class (uses sounddevice directly, all platforms) ---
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

# store info about the experiment session
expName = f'{_args.session}_PRE-SLEEP_encoding_retrieval'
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

    # define subject number for BIDS naming
    subject = expInfo['participant']

    # Create BIDS-compatible folder structure:
    # data/sub-{subject}/ses-{num}/beh/ (for .xlsx, .csv, .psydat)
    # data/sub-{subject}/ses-{num}/beh/audio/ (for .wav recordings)
    subject_dir = os.path.join(dataDir, f'sub-{subject}')
    session_dir = os.path.join(subject_dir, session)
    beh_dir = os.path.join(session_dir, 'beh')  # Behavioral data

    # Create directories if they don't exist
    if not os.path.exists(beh_dir):
        os.makedirs(beh_dir)

    # BIDS-compatible filename: sub-{subject}_task-wi_ses-{num}_{time}
    filename = f"sub-{subject}_task-wi_{session}_{time}_encoding_retrieval"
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
    Setup whatever devices are available (mouse, keyboard, speaker, etc.)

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

def findImagePath(imageName):
    objPath = os.path.join(project_root, 'objects', imageName)
    scenePath = os.path.join(project_root, 'scenes', imageName)

    if os.path.exists(objPath):
        return objPath
    elif os.path.exists(scenePath):
        return scenePath
    else:
        raise FileNotFoundError(f"Image '{imageName}' not found in 'objects' or 'scenes' subdirectories.")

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
    ins_welc = visual.TextStim(win=win, name='ins_welc',
        text='Welcome back to the pre-sleep session of this word-image task. \n\n\n\nPress space to continue to check the audio.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_welc = keyboard.Keyboard(backend=_kb_backend)

    # --- Initialize components for Routine "Instruct_audio" ---
    ins_audio = visual.TextStim(win=win, name='ins_audio',
        text='Before you start the session, please select your speaker device and adjust the volume.\n\nUse UP/DOWN arrows to select speaker device.',
        font='Arial',
        pos=(0, 0.30), draggable=False, height=0.04, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_audio = keyboard.Keyboard(backend=_kb_backend)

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

    # --- Initialize components for Routine "Instruct_en" ---
    ins_en = visual.TextStim(win=win, name='ins_en',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    title_ins_en = visual.TextBox2(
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
         name='title_ins_en',
         depth=-2, autoLog=True,
    )
    key_resp_ins_en = keyboard.Keyboard(backend=_kb_backend)
    # --- Initialize components for Routine "trial_counter_en" ---
    text_trial_en = visual.TextStim(win=win, name='trial_counter_en',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-1.0);

    # --- Initialize components for Routine "Encoding" ---
    fixation_en = visual.ShapeStim(
        win=win, name='fixation_en', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True, autoDraw=False)
    sound_en = devices['sounds']['sound_3']
    sound_en.setVolume(1.0)
    word_en = visual.TextStim(win=win, name='word_en',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-4.0);
    image_en = visual.ImageStim(
        win=win,
        name='image_en',
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)

    # --- Initialize components for Routine "Instruct_re" ---
    ins_re = visual.TextStim(win=win, name='ins_re',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_re = keyboard.Keyboard(backend=_kb_backend)
    title_ins_re = visual.TextBox2(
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
         name='title_ins_re',
         depth=-3, autoLog=True,
    )

    # --- Initialize components for Routine "trial_counter_re" ---
    text_trial_re = visual.TextStim(win=win, name='trial_counter_re',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-1.0);

    # --- Initialize components for Routine "Retrieval" ---
    fixation_re = visual.ShapeStim(
        win=win, name='fixation_re', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True, autoDraw=False)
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
    key_resp_on = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Retrieval (Old/New selection)
    timeout_text_on = visual.TextStim(win=win, name='timeout_text_on',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    sound_re = devices['sounds']['sound_4']
    sound_re.setVolume(1.0)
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

    # --- Initialize components for Routine "Confidence" ---
    slider = visual.Slider(win=win, name='slider',
        startValue=None, size=(1.0, 0.1), pos=(0, 0), units=win.units,
        labels=[1,2,3,4,5], ticks=(1, 2, 3, 4, 5), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-2, readOnly=False)
    text_slider = visual.TextStim(win=win, name='text_slider',
        text='',
        font='Arial',
        pos=(0, 0.30), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-3.0);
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

    # --- Initialize components for Routine "Break" ---
    text_break = visual.TextStim(win=win, name='text_break',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_break = keyboard.Keyboard(backend=_kb_backend)

    # --- Initialize components for Routine "Instruct_end_re_pre" ---
    text_end_re = visual.TextStim(win=win, name='text_end_re',
        text='You have completed the pre-sleep session for this task. Thank you for your participation.\n\n\n\nPlease press space to end the task and inform the experimenter you have finished.',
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
        components=[ins_welc, key_resp_ins_welc],
    )
    Instruct_welc.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_welc
    key_resp_ins_welc.keys = []
    key_resp_ins_welc.rt = []
    _key_resp_1_allKeys = []
    # Run 'Begin Routine' code from code_23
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
    Instruct_welcComponents = Instruct_welc.components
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
        # Run 'Each Frame' code from code_23
        if ins_welc.status == STARTED and not stimulus_pulse_start_started:
            win.callOnFlip(send_trigger, 1)
            lsl_outlet.push_sample(['ENC_WELC_INSTRUCT'])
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
        components=[ins_audio, key_resp_ins_audio, device_text, audio_icon, mic_icon, audio_label, mic_label, volume_slider, volume_hint, check_mic, mic_ok_label, mic_recording_msg, mic_retry_msg, continue_text],
    )
    Instruct_audio.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_audio
    key_resp_ins_audio.keys = []
    key_resp_ins_audio.rt = []
    _key_resp_ins_audio_allKeys = []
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
            lsl_outlet.push_sample(['ENC_AUDIO_CHECK'])
            stimulus_pulse_audio_start_time = globalClock.getTime()
            stimulus_pulse_audio_started = True

        if stimulus_pulse_audio_started and not stimulus_pulse_audio_ended:
            if globalClock.getTime() - stimulus_pulse_audio_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_audio_ended = True

        # *key_resp_ins_audio* updates
        if key_resp_ins_audio.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            key_resp_ins_audio.frameNStart = frameN
            key_resp_ins_audio.tStart = t
            key_resp_ins_audio.status = STARTED
            win.callOnFlip(key_resp_ins_audio.clock.reset)
            win.callOnFlip(key_resp_ins_audio.clearEvents, eventType='keyboard')
        if key_resp_ins_audio.status == STARTED:
            theseKeys = key_resp_ins_audio.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_ins_audio_allKeys.extend(theseKeys)
            if len(_key_resp_ins_audio_allKeys):
                key_resp_ins_audio.keys = _key_resp_ins_audio_allKeys[-1].name
                key_resp_ins_audio.rt = _key_resp_ins_audio_allKeys[-1].rt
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
                # Volume adjustment keys (left/right arrows)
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
            key_resp_ins_audio.status = NOT_STARTED
            key_resp_ins_audio.keys = []
            key_resp_ins_audio.rt = []
            _key_resp_ins_audio_allKeys = []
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
    if key_resp_ins_audio.keys in ['', [], None]:
        key_resp_ins_audio.keys = None
    thisExp.addData('key_resp_ins_audio.keys', key_resp_ins_audio.keys)
    if key_resp_ins_audio.keys != None:
        thisExp.addData('key_resp_ins_audio.rt', key_resp_ins_audio.rt)
    thisExp.nextEntry()
    routineTimer.reset()

    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(session_design_dir, f'S{session_num}_Repeats_2_test.xlsx')
    else:
        conditionsFile = os.path.join(session_design_dir, f'S{session_num}_Repeats_2.xlsx')
    trials_7 = data.TrialHandler2(
        name='trials_7',
        nReps=1.0,
        method='sequential',
        extraInfo=expInfo,
        originPath=-1,
        trialList=data.importConditions(conditionsFile),
        seed=None,
    )
    thisExp.addLoop(trials_7)  # add the loop to the experiment
    thisTrial_7 = trials_7.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial_7.rgb)
    if thisTrial_7 != None:
        for paramName in thisTrial_7:
            globals()[paramName] = thisTrial_7[paramName]

    for thisTrial_7 in trials_7:
        currentLoop = trials_7
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_7.rgb)
        if thisTrial_7 != None:
            for paramName in thisTrial_7:
                globals()[paramName] = thisTrial_7[paramName]

        # --- Prepare to start Routine "Instruct_en" ---
        # create an object to store info about Routine Instruct_en
        Instruct_en = data.Routine(
            name='Instruct_en',
            components=[ins_en, title_ins_en, key_resp_ins_en],
        )
        Instruct_en.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        ins_en.setText("You will now be shown again some of the images you saw before the break. Each image will be paired with a word, which you will both see and hear. Try and imagine a story connecting the image and the word to help you remember the pair. This encoding part of the task has 3 blocks. \n\n\n\nPress space to start.")
        title_ins_en.reset()
        # create starting attributes for key_resp_ins_en
        key_resp_ins_en.keys = []
        key_resp_ins_en.rt = []
        _key_resp_ins_en_allKeys = []
        # Run 'Begin Routine' code from code_12
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_inst_started = False
        stimulus_pulse_inst_ended = False
        # Run 'Begin Routine' code from code_15
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_block_started = False
        stimulus_pulse_block_ended = False

        pause_ended = False
        # store start times for Instruct_en
        Instruct_en.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Instruct_en.tStart = globalClock.getTime(format='float')
        Instruct_en.status = STARTED
        thisExp.addData('Instruct_en.started', Instruct_en.tStart)
        Instruct_en.maxDuration = None
        # keep track of which components have finished
        Instruct_enComponents = Instruct_en.components
        for thisComponent in Instruct_en.components:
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

        # Define triggers from block spreadsheet
        eeg_trig_b = thisTrial_7.get('eeg_trig_b', 0)

        # --- Run Routine "Instruct_en" ---
        # if trial has changed, end Routine now
        if isinstance(trials_7, data.TrialHandler2) and thisTrial_7.thisN != trials_7.thisTrial.thisN:
            continueRoutine = False
        Instruct_en.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *ins_en* updates

            # if ins_en is starting this frame...
            if ins_en.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                ins_en.frameNStart = frameN  # exact frame index
                ins_en.tStart = t  # local t and not account for scr refresh
                ins_en.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(ins_en, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'ins_en.started')
                # update status
                ins_en.status = STARTED
                ins_en.setAutoDraw(True)

            # if ins_en is active this frame...
            if ins_en.status == STARTED:
                # update params
                pass
            # Run 'Each Frame' code from code_4
            if block_counter==1:
                 title_ins_en.setText('Real Block 1 - Encoding')
            if block_counter==2:
                 title_ins_en.setText('Real Block 2 - Encoding')
            if block_counter==3:
                 title_ins_en.setText('Real Block 3 - Encoding')
#            if block_counter==4:
#                 title_ins_en.setText('Real Block 4 - Encoding')


            # *title_ins_en* updates

            # if title_ins_en is starting this frame...
            if title_ins_en.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                title_ins_en.frameNStart = frameN  # exact frame index
                title_ins_en.tStart = t  # local t and not account for scr refresh
                title_ins_en.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(title_ins_en, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'title_ins_en.started')
                # update status
                title_ins_en.status = STARTED
                title_ins_en.setAutoDraw(True)

            # if title_ins_en is active this frame...
            if title_ins_en.status == STARTED:
                # update params
                pass

            # *key_resp_ins_en* updates
            waitOnFlip = False

            # if key_resp_ins_en is starting this frame...
            if key_resp_ins_en.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_ins_en.frameNStart = frameN  # exact frame index
                key_resp_ins_en.tStart = t  # local t and not account for scr refresh
                key_resp_ins_en.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_ins_en, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_ins_en.started')
                # update status
                key_resp_ins_en.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_ins_en.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_ins_en.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_ins_en.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_ins_en.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_ins_en_allKeys.extend(theseKeys)
                if len(_key_resp_ins_en_allKeys):
                    key_resp_ins_en.keys = _key_resp_ins_en_allKeys[-1].name  # just the last key pressed
                    key_resp_ins_en.rt = _key_resp_ins_en_allKeys[-1].rt
            # Run 'Each Frame' code from code_12
            if ins_en.status == STARTED and not stimulus_pulse_inst_started:
                win.callOnFlip(send_trigger, 8)
                lsl_outlet.push_sample(['ENC_INSTRUCT'])
                stimulus_pulse_inst_start_time = globalClock.getTime()
                stimulus_pulse_inst_started = True

            if stimulus_pulse_inst_started and not stimulus_pulse_inst_ended:
                if globalClock.getTime() - stimulus_pulse_inst_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_inst_ended = True
            # Run 'Each Frame' code from code_15
            if key_resp_ins_en.keys == 'space' and not stimulus_pulse_block_started:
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
                Instruct_en.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Instruct_en.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Instruct_en" ---
        for thisComponent in Instruct_en.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Instruct_en
        Instruct_en.tStop = globalClock.getTime(format='float')
        Instruct_en.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Instruct_en.stopped', Instruct_en.tStop)
        # check responses
        if key_resp_ins_en.keys in ['', [], None]:  # No response was made
            key_resp_ins_en.keys = None
        trials_7.addData('key_resp_ins_en.keys',key_resp_ins_en.keys)
        if key_resp_ins_en.keys != None:  # we had a response
            trials_7.addData('key_resp_ins_en.rt', key_resp_ins_en.rt)
        # the Routine "Instruct_en" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        # set up handler to look after randomisation of conditions etc
        part_1 = thisTrial_7['part_1']
        part_1_path = os.path.join(session_design_dir, part_1)
        trials_5 = data.TrialHandler2(
            name='trials_5',
            nReps=1.0,
            method='random',
            extraInfo=expInfo,
            originPath=-1,
            trialList=data.importConditions(part_1_path),
            seed=None,
        )
        thisExp.addLoop(trials_5)  # add the loop to the experiment
        thisTrial_5 = trials_5.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_5.rgb)
        if thisTrial_5 != None:
            for paramName in thisTrial_5:
                globals()[paramName] = thisTrial_5[paramName]
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()

        for thisTrial_5 in trials_5:
            currentLoop = trials_5
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            # abbreviate parameter names if possible (e.g. rgb = thisTrial_5.rgb)
            if thisTrial_5 != None:
                for paramName in thisTrial_5:
                    globals()[paramName] = thisTrial_5[paramName]

            # --- Prepare to start Routine "trial_counter_en" ---
            # create an object to store info about Routine trial_counter_en
            trial_counter_en = data.Routine(
                name='trial_counter_en',
                components=[text_trial_en],
            )
            trial_counter_en.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from code_47
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_trial_enc_started = False
            stimulus_pulse_trial_enc_ended = False
            # store start times for text_trial_en
            trial_counter_en.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            trial_counter_en.tStart = globalClock.getTime(format='float')
            trial_counter_en.status = STARTED
            thisExp.addData('trial_counter_en.started', trial_counter_en.tStart)
            trial_counter_en.maxDuration = None
            # keep track of which components have finished
            trial_counter_enComponents = trial_counter_en.components
            for thisComponent in trial_counter_en.components:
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

            # --- Run Routine "trial_counter_en" ---
            # if trial has changed, end Routine now
            if isinstance(trials_5, data.TrialHandler2) and thisTrial_5.thisN != trials_5.thisTrial.thisN:
                continueRoutine = False
            trial_counter_en.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 0.1:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                # Run 'Each Frame' code from code_47
                if trial_counter_en.status == STARTED and not stimulus_pulse_trial_enc_started:
                    win.callOnFlip(send_trigger, trials_trig_enc)
                    lsl_outlet.push_sample([f'trial_{trials_trig_enc}'])
                    stimulus_pulse_trial_enc_start_time = globalClock.getTime()
                    stimulus_pulse_trial_enc_started = True

                if stimulus_pulse_trial_enc_started and not stimulus_pulse_trial_enc_ended:
                    if globalClock.getTime() - stimulus_pulse_trial_enc_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_trial_enc_ended = True

                # *text_trial_en* updates

                # if text_trial_en is starting this frame...
                if text_trial_en.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    text_trial_en.frameNStart = frameN  # exact frame index
                    text_trial_en.tStart = t  # local t and not account for scr refresh
                    text_trial_en.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text_trial_en, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_trial_en.started')
                    # update status
                    text_trial_en.status = STARTED
                    text_trial_en.setAutoDraw(True)

                # if text_trial_en is active this frame...
                if text_trial_en.status == STARTED:
                    # update params
                    pass

                # if text_trial_en is stopping this frame...
                if text_trial_en.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > text_trial_en.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        text_trial_en.tStop = t  # not accounting for scr refresh
                        text_trial_en.tStopRefresh = tThisFlipGlobal  # on global time
                        text_trial_en.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'text_trial_en.stopped')
                        # update status
                        text_trial_en.status = FINISHED
                        text_trial_en.setAutoDraw(False)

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
                    trial_counter_en.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in trial_counter_en.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                if not continueRoutine:
                    trial_counter_en.forceEnded = True
                    routineTimer.reset()
                    break

                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()

            # --- Ending Routine "trial_counter_en" ---
            for thisComponent in trial_counter_en.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for text_trial_en
            trial_counter_en.tStop = globalClock.getTime(format='float')
            trial_counter_en.tStopRefresh = tThisFlipGlobal
            thisExp.addData('trial_counter_en.stopped', trial_counter_en.tStop)
            if trial_counter_en.maxDurationReached:
                routineTimer.addTime(-trial_counter_en.maxDuration)
            elif trial_counter_en.forceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-0.100000)

            # --- Prepare to start Routine "Encoding" ---
            # create an object to store info about Routine Encoding
            Encoding = data.Routine(
                name='Encoding',
                components=[fixation_en, sound_en, word_en, image_en],
            )
            Encoding.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            soundfileName = thisTrial_5['soundfile']
            soundfilePath = findSoundPath(soundfile)
            _sound_duration = 1.0 if test else 6.0
            sound_en.setSound(soundfilePath, secs=_sound_duration, hamming=True)
            sound_en.setVolume(1.0, log=False)
            sound_en.seek(0)
            word_en.setText(word)
            imagePath = findImagePath(images)
            image_en.setImage(imagePath)
            # Run 'Begin Routine' code from code_30
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_1_started = False
            stimulus_pulse_1_ended = False
            # Run 'Begin Routine' code from code_29
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_image_started = False
            stimulus_pulse_image_ended = False
            # store start times for Encoding
            Encoding.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Encoding.tStart = globalClock.getTime(format='float')
            Encoding.status = STARTED
            thisExp.addData('Encoding.started', Encoding.tStart)
            Encoding.maxDuration = None
            # keep track of which components have finished
            EncodingComponents = Encoding.components
            for thisComponent in Encoding.components:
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

            # --- Run Routine "Encoding" ---
            # if trial has changed, end Routine now
            if isinstance(trials_5, data.TrialHandler2) and thisTrial_5.thisN != trials_5.thisTrial.thisN:
                continueRoutine = False
            Encoding.forceEnded = routineForceEnded = not continueRoutine
            _encoding_total_duration = 2.0 if test else 7.0
            _encoding_duration = 1.0 if test else 6.0
            while continueRoutine and routineTimer.getTime() < _encoding_total_duration:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame

                # *fixation_en* updates

                # if fixation_en is starting this frame...
                if fixation_en.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    fixation_en.frameNStart = frameN  # exact frame index
                    fixation_en.tStart = t  # local t and not account for scr refresh
                    fixation_en.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(fixation_en, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_en.started')
                    # update status
                    fixation_en.status = STARTED
                    fixation_en.setAutoDraw(True)

                # if fixation_en is active this frame...
                if fixation_en.status == STARTED:
                    # update params
                    pass

                # if fixation_en is stopping this frame...
                if fixation_en.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlip > 1.00-frameTolerance:
                        # keep track of stop time/frame for later
                        fixation_en.tStop = t  # not accounting for scr refresh
                        fixation_en.tStopRefresh = tThisFlipGlobal  # on global time
                        fixation_en.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'fixation_en.stopped')
                        # update status
                        fixation_en.status = FINISHED
                        fixation_en.setAutoDraw(False)


                # *image_en* updates

                # if image_en is starting this frame...
                if image_en.status == NOT_STARTED and fixation_en.status == FINISHED:
                    # keep track of start time/frame for later
                    image_en.frameNStart = frameN  # exact frame index
                    image_en.tStart = t  # local t and not account for scr refresh
                    image_en.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(image_en, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_en.started')
                    # update status
                    image_en.status = STARTED
                    image_en.setAutoDraw(True)

                # if image_en is active this frame...
                if image_en.status == STARTED:
                    # update params
                    pass

                # if image_en is stopping this frame...
                if image_en.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > image_en.tStartRefresh + _encoding_duration-frameTolerance:
                        # keep track of stop time/frame for later
                        image_en.tStop = t  # not accounting for scr refresh
                        image_en.tStopRefresh = tThisFlipGlobal  # on global time
                        image_en.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'image_en.stopped')
                        # update status
                        image_en.status = FINISHED
                        image_en.setAutoDraw(False)

                # *word_en* updates

                # if word_en is starting this frame...
                if word_en.status == NOT_STARTED and image_en.status == STARTED:
                    # keep track of start time/frame for later
                    word_en.frameNStart = frameN  # exact frame index
                    word_en.tStart = t  # local t and not account for scr refresh
                    word_en.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(word_en, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'word_en.started')
                    # update status
                    word_en.status = STARTED
                    word_en.setAutoDraw(True)

                # if word_en is active this frame...
                if word_en.status == STARTED:
                    # update params
                    pass

                # if word_en is stopping this frame...
                if word_en.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > word_en.tStartRefresh + _encoding_duration-frameTolerance:
                        # keep track of stop time/frame for later
                        word_en.tStop = t  # not accounting for scr refresh
                        word_en.tStopRefresh = tThisFlipGlobal  # on global time
                        word_en.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'word_en.stopped')
                        # update status
                        word_en.status = FINISHED
                        word_en.setAutoDraw(False)

                # *sound_en* updates

                # if sound_en is starting this frame...
                if sound_en.status == NOT_STARTED and image_en.status == STARTED:
                    # keep track of start time/frame for later
                    sound_en.frameNStart = frameN  # exact frame index
                    sound_en.tStart = t  # local t and not account for scr refresh
                    sound_en.tStartRefresh = tThisFlipGlobal  # on global time
                    # add timestamp to datafile
                    thisExp.addData('sound_en.started', tThisFlipGlobal)
                    # update status
                    sound_en.status = STARTED
                    sound_en.play(when=win)  # sync with win flip

                # if sound_en is stopping this frame...
                if sound_en.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > sound_en.tStartRefresh + _encoding_duration-frameTolerance or sound_en.isFinished:
                        # keep track of stop time/frame for later
                        sound_en.tStop = t  # not accounting for scr refresh
                        sound_en.tStopRefresh = tThisFlipGlobal  # on global time
                        sound_en.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'sound_en.stopped')
                        # update status
                        sound_en.status = FINISHED
                        sound_en.stop()

                # Run 'Each Frame' code from code_30
                ##STIMULUS TRIGGERS##
                if fixation_en.status == STARTED and not stimulus_pulse_1_started:
                    win.callOnFlip(send_trigger, 20)
                    lsl_outlet.push_sample(['ENC_FIXATION'])
                    stimulus_pulse_1_start_time = globalClock.getTime()
                    stimulus_pulse_1_started = True

                if stimulus_pulse_1_started and not stimulus_pulse_1_ended:
                    if globalClock.getTime() - stimulus_pulse_1_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_1_ended = True
                # Run 'Each Frame' code from code_29
                if image_en.status == STARTED and not stimulus_pulse_image_started:
                    # Determine image type for LSL marker
                    if 'objects' in imagePath:
                        lsl_marker = f'ENC_OBJECT_{images}_{word}'
                    else:
                        lsl_marker = f'ENC_SCENE_{images}_{word}'
                    win.callOnFlip(send_trigger, eeg_trig_image)
                    lsl_outlet.push_sample([lsl_marker])
                    stimulus_pulse_image_time = globalClock.getTime()
                    stimulus_pulse_image_started = True

                if stimulus_pulse_image_started and not stimulus_pulse_image_ended:
                    if globalClock.getTime() - stimulus_pulse_image_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_image_ended = True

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
                        playbackComponents=[sound_en]
                    )
                    # skip the frame we paused on
                    continue

                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    Encoding.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Encoding.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break # at least one component has not yet finished
                if not continueRoutine:
                    Encoding.forceEnded = True
                    routineTimer.reset()
                    break

                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()

            # --- Ending Routine "Encoding" ---
            for thisComponent in Encoding.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Encoding
            Encoding.tStop = globalClock.getTime(format='float')
            Encoding.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Encoding.stopped', Encoding.tStop)
            sound_en.pause()  # ensure sound has stopped at end of Routine
            # using non-slip timing
            if Encoding.maxDurationReached:
                routineTimer.addTime(-Encoding.maxDuration)
            elif Encoding.forceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-_encoding_total_duration)

            # Create new row for each encoding trial
            thisExp.nextEntry()

        # --- Prepare to start Routine "Instruct_re" ---
        # create an object to store info about Routine Instruct_re
        Instruct_re = data.Routine(
            name='Instruct_re',
            components=[ins_re, key_resp_ins_re, title_ins_re],
        )
        Instruct_re.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        ins_re.setText('You will now see and hear a series of words. For each word, use the left and right arrow keys to select whether it is "old" or "new." \n\n If it was "old," you will be asked whether it was paired with a scene or an object. You will then rate your confidence in your answer on a scale of 1 to 5 and record a short description of the image you remember.\n\nIMPORTANT: If you think you have heard a word before, select "old," even if you do not remember the image associated. Then for the description, you may say "I do not remember."\n\n\nWhen you have understood these instructions, press space to start.')
        # create starting attributes for key_resp_ins_re
        key_resp_ins_re.keys = []
        key_resp_ins_re.rt = []
        _key_resp_ins_re_allKeys = []
        title_ins_re.reset()
        # Run 'Begin Routine' code from code_35
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_inst_started = False
        stimulus_pulse_inst_ended = False
        # store start times for Instruct_re
        Instruct_re.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Instruct_re.tStart = globalClock.getTime(format='float')
        Instruct_re.status = STARTED
        thisExp.addData('Instruct_re.started', Instruct_re.tStart)
        Instruct_re.maxDuration = None
        # keep track of which components have finished
        Instruct_reComponents = Instruct_re.components
        for thisComponent in Instruct_re.components:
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

        # --- Run Routine "Instruct_re" ---
        # if trial has changed, end Routine now
        if isinstance(trials_7, data.TrialHandler2) and thisTrial_7.thisN != trials_7.thisTrial.thisN:
            continueRoutine = False
        Instruct_re.forceEnded = routineForceEnded = not continueRoutine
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
                _key_resp_ins_re_allKeys.extend(theseKeys)
                if len(_key_resp_ins_re_allKeys):
                    key_resp_ins_re.keys = _key_resp_ins_re_allKeys[-1].name  # just the last key pressed
                    key_resp_ins_re.rt = _key_resp_ins_re_allKeys[-1].rt
                    # a response ends the routine
                    continueRoutine = False
            # Run 'Each Frame' code from code_6
            if block_counter==1:
              title_ins_re.setText('Real Block 1 - Testing')
            if block_counter==2:
              title_ins_re.setText('Real Block 2 - Testing')
            if block_counter==3:
              title_ins_re.setText('Real Block 3 - Testing')
#            if block_counter==4:
#              title_ins_re.setText('Real Block 4 - Testing')



            # *title_ins_re* updates

            # if title_ins_re is starting this frame...
            if title_ins_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                title_ins_re.frameNStart = frameN  # exact frame index
                title_ins_re.tStart = t  # local t and not account for scr refresh
                title_ins_re.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(title_ins_re, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'title_ins_re.started')
                # update status
                title_ins_re.status = STARTED
                title_ins_re.setAutoDraw(True)

            # if title_ins_re is active this frame...
            if title_ins_re.status == STARTED:
                # update params
                pass
            # Run 'Each Frame' code from code_35
            if ins_re.status == STARTED and not stimulus_pulse_inst_started:
                win.callOnFlip(send_trigger, 9)
                lsl_outlet.push_sample(['RE_INSTRUCT_PRE'])
                stimulus_pulse_inst_start_time = globalClock.getTime()
                stimulus_pulse_inst_started = True

            if stimulus_pulse_inst_started and not stimulus_pulse_inst_ended:
                if globalClock.getTime() - stimulus_pulse_inst_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_inst_ended = True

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
                Instruct_re.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Instruct_re.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Instruct_re" ---
        for thisComponent in Instruct_re.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Instruct_re
        Instruct_re.tStop = globalClock.getTime(format='float')
        Instruct_re.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Instruct_re.stopped', Instruct_re.tStop)
        # check responses
        if key_resp_ins_re.keys in ['', [], None]:  # No response was made
            key_resp_ins_re.keys = None
        trials_7.addData('key_resp_ins_re.keys',key_resp_ins_re.keys)
        if key_resp_ins_re.keys != None:  # we had a response
            trials_7.addData('key_resp_ins_re.rt', key_resp_ins_re.rt)
        # the Routine "Instruct_re" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        # set up handler to look after randomisation of conditions etc
        part_2 = thisTrial_7['part_2']
        part_2_path = os.path.join(session_design_dir, part_2)
        trials_6 = data.TrialHandler2(
            name='trials_6',
            nReps=1.0,
            method='random',
            extraInfo=expInfo,
            originPath=-1,
            trialList=data.importConditions(part_2_path),
            seed=None,
        )
        thisExp.addLoop(trials_6)  # add the loop to the experiment
        thisTrial_6 = trials_6.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_6.rgb)
        if thisTrial_6 != None:
            for paramName in thisTrial_6:
                globals()[paramName] = thisTrial_6[paramName]
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()

        for thisTrial_6 in trials_6:
            currentLoop = trials_6
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            # abbreviate parameter names if possible (e.g. rgb = thisTrial_6.rgb)
            if thisTrial_6 != None:
                for paramName in thisTrial_6:
                    globals()[paramName] = thisTrial_6[paramName]

            # --- Prepare to start Routine "trial_counter_re" ---
            # create an object to store info about Routine trial_counter_re
            trial_counter_re = data.Routine(
                name='trial_counter_re',
                components=[text_trial_re],
            )
            trial_counter_re.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from code_36
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_trial_started = False
            stimulus_pulse_trial_ended = False
            # store start times for text_trial_re
            trial_counter_re.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            trial_counter_re.tStart = globalClock.getTime(format='float')
            trial_counter_re.status = STARTED
            thisExp.addData('trial_counter_re.started', trial_counter_re.tStart)
            trial_counter_re.maxDuration = None
            # keep track of which components have finished
            trial_counterComponents = trial_counter_re.components
            for thisComponent in trial_counter_re.components:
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

            # --- Run Routine "trial_counter_re" ---
            # if trial has changed, end Routine now
            if isinstance(trials_6, data.TrialHandler2) and thisTrial_6.thisN != trials_6.thisTrial.thisN:
                continueRoutine = False
            trial_counter_re.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 0.1:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                # Run 'Each Frame' code from code_36
                if trial_counter_re.status == STARTED and not stimulus_pulse_trial_started:
                    win.callOnFlip(send_trigger, trials_trig)
                    lsl_outlet.push_sample([f'trial_{trials_trig}'])
                    stimulus_pulse_trial_start_time = globalClock.getTime()
                    stimulus_pulse_trial_started = True

                if stimulus_pulse_trial_started and not stimulus_pulse_trial_ended:
                    if globalClock.getTime() - stimulus_pulse_trial_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_trial_ended = True

                # *text_trial_re* updates

                # if text_trial_re is starting this frame...
                if text_trial_re.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    text_trial_re.frameNStart = frameN  # exact frame index
                    text_trial_re.tStart = t  # local t and not account for scr refresh
                    text_trial_re.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text_trial_re, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_trial_re.started')
                    # update status
                    text_trial_re.status = STARTED
                    text_trial_re.setAutoDraw(True)

                # if text_trial_re is active this frame...
                if text_trial_re.status == STARTED:
                    # update params
                    pass

                # if text_trial_re is stopping this frame...
                if text_trial_re.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > text_trial_re.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        text_trial_re.tStop = t  # not accounting for scr refresh
                        text_trial_re.tStopRefresh = tThisFlipGlobal  # on global time
                        text_trial_re.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'text_trial_re.stopped')
                        # update status
                        text_trial_re.status = FINISHED
                        text_trial_re.setAutoDraw(False)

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
                    trial_counter_re.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in trial_counter_re.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                if not continueRoutine:
                    # All components finished naturally - set forceEnded so end-of-routine resets timer
                    trial_counter_re.forceEnded = True
                    break

                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()

            # --- Ending Routine "trial_counter_re" ---
            for thisComponent in trial_counter_re.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for text_trial_re
            trial_counter_re.tStop = globalClock.getTime(format='float')
            trial_counter_re.tStopRefresh = tThisFlipGlobal
            thisExp.addData('trial_counter_re.stopped', trial_counter_re.tStop)
            if trial_counter_re.maxDurationReached:
                routineTimer.addTime(-trial_counter_re.maxDuration)
            elif trial_counter_re.forceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-0.100000)

            # --- Prepare to start Routine "Retrieval" ---
            # create an object to store info about Routine Retrieval
            Retrieval = data.Routine(
                name='Retrieval',
                components=[fixation_re, right_text, left_text, word_re, key_resp_on, sound_re, timeout_text_on],
            )
            Retrieval.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            fixation_re.setOri(0.0)
            right_text.setText(right_word)
            left_text.setText(left_word)
            word_re.setText(word)
            # create starting attributes for key_resp_on
            key_resp_on.keys = []
            key_resp_on.rt = []
            _key_resp_on_allKeys = []
            soundfileName = thisTrial_6['soundfile']
            soundfilePath = findSoundPath(soundfile)
            sound_re.setSound(soundfilePath, hamming=True)
            sound_re.setVolume(1.0, log=False)
            sound_re.seek(0)
            # Run 'Begin Routine' code from code_38
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_1_started = False
            stimulus_pulse_1_ended = False
            # Run 'Begin Routine' code from code_37
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_2_started = False
            stimulus_pulse_2_ended = False
            # Run 'Begin Routine' code from code_39
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_left_started = False
            stimulus_pulse_left_ended = False

            pause_left_ended = False

            # Run 'Begin Routine' code from code_40
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_right_started = False
            stimulus_pulse_right_ended = False

            pause_right_ended = False

            # Timeout tracking for Retrieval (Old/New)
            retrieval_timeout_triggered = False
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
            # Initialize timeout columns (will be updated if timeout occurs)
            thisExp.addData('timeout_text_on.started', None)
            thisExp.addData('timeout_text_on.stopped', None)

            # --- Run Routine "Retrieval" ---
            # if trial has changed, end Routine now
            if isinstance(trials_6, data.TrialHandler2) and thisTrial_6.thisN != trials_6.thisTrial.thisN:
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
                    _key_resp_on_allKeys.extend(theseKeys)
                    if len(_key_resp_on_allKeys):
                        key_resp_on.keys = _key_resp_on_allKeys[-1].name  # just the last key pressed
                        key_resp_on.rt = _key_resp_on_allKeys[-1].rt
                        # was this correct?
                        if (key_resp_on.keys == str(position)) or (key_resp_on.keys == position):
                            key_resp_on.corr = 1
                        else:
                            key_resp_on.corr = 0

                # *sound_re* updates

                # if sound_re is starting this frame...
                if sound_re.status == NOT_STARTED and tThisFlip >= 1.0-frameTolerance:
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
                # Run 'Each Frame' code from code_38
                if fixation_re.status == STARTED and not stimulus_pulse_1_started:
                    win.callOnFlip(send_trigger, 30)
                    lsl_outlet.push_sample(['RE_FIXATION_PRE'])
                    stimulus_pulse_1_start_time = globalClock.getTime()
                    stimulus_pulse_1_started = True

                if stimulus_pulse_1_started and not stimulus_pulse_1_ended:
                    if globalClock.getTime() - stimulus_pulse_1_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_1_ended = True
                # Run 'Each Frame' code from code_37
                if word_re.status == STARTED and not stimulus_pulse_2_started:
                    # Determine word type for LSL marker based on ques_trig value
                    if ques_trig == 20:
                        lsl_marker = f'RE_OBJECT_WORD_PRE_{word}'
                    elif ques_trig == 21:
                        lsl_marker = f'RE_SCENE_WORD_PRE_{word}'
                    else:  # ques_trig == 22 (new word)
                        lsl_marker = f'RE_NEW_WORD_PRE_{word}'
                    win.callOnFlip(send_trigger, ques_trig)
                    lsl_outlet.push_sample([lsl_marker])
                    stimulus_pulse_2_start_time = globalClock.getTime()
                    stimulus_pulse_2_started = True

                if stimulus_pulse_2_started and not stimulus_pulse_2_ended:
                    if globalClock.getTime() - stimulus_pulse_2_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_2_ended = True
                # Run 'Each Frame' code from code_39
                if key_resp_on.keys== 'left' and not stimulus_pulse_left_started:
                    if key_resp_on.corr == 1:
                        win.callOnFlip(send_trigger, 222)
                        lsl_outlet.push_sample(['RE_ON_RESP_LEFT_CORRECT_PRE'])
                    else:
                        win.callOnFlip(send_trigger, 221)
                        lsl_outlet.push_sample(['RE_ON_RESP_LEFT_INCORRECT_PRE'])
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
                # Run 'Each Frame' code from code_40
                if key_resp_on.keys =='right' and not stimulus_pulse_right_started:
                    if key_resp_on.corr == 1:
                        win.callOnFlip(send_trigger, 224)
                        lsl_outlet.push_sample(['RE_ON_RESP_RIGHT_CORRECT_PRE'])
                    else:
                        win.callOnFlip(send_trigger, 223)
                        lsl_outlet.push_sample(['RE_ON_RESP_RIGHT_INCORRECT_PRE'])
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
                    if not retrieval_timeout_triggered and tThisFlipGlobal > key_resp_on.tStartRefresh + 10.0 - frameTolerance:
                        retrieval_timeout_triggered = True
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
                        lsl_outlet.push_sample(['RE_ON_RESP_TIMEOUT_PRE'])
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
                        # Mark timeout text as FINISHED so component loop doesn't reset continueRoutine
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
            if retrieval_timeout_triggered:
                thisExp.timestampOnFlip(win, 'timeout_text_on.stopped')
            # check responses
            if key_resp_on.keys in ['', [], None]:  # No response was made
                key_resp_on.keys = None
                # was no response the correct answer?!
                if str(position).lower() == 'none':
                   key_resp_on.corr = 1;  # correct non-response
                else:
                   key_resp_on.corr = 0;  # failed to respond (incorrectly)
            # store data for trials_6 (TrialHandler)
            trials_6.addData('key_resp_on.keys',key_resp_on.keys)
            trials_6.addData('key_resp_on.corr', key_resp_on.corr)
            if key_resp_on.keys != None:  # we had a response
                trials_6.addData('key_resp_on.rt', key_resp_on.rt)
            sound_re.pause()  # ensure sound has stopped at end of Routine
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
            _key_resp_so_allKeys = []
            # Run 'Begin Routine' code from code_51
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

            # Run 'Begin Routine' code from code_42
            #Mark the stimulus onset triggers as "not sent"
            #at the start of the trial
            stimulus_pulse_sce_started = False
            stimulus_pulse_sce_ended = False

            pause_sce_ended = False

            stimulus_pulse_sce_start_time = False
            stimulus_pulse_sce_zero_start_time = False
            # Run 'Begin Routine' code from code_45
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
                # Add empty values for consistent columns when routine is skipped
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
            # Initialize timeout columns for Retrieval_2 (will be updated if timeout occurs)
            if said_old:
                thisExp.addData('timeout_text_so.started', None)
                thisExp.addData('timeout_text_so.stopped', None)

            # --- Run Routine "Retrieval_2" ---
            # if trial has changed, end Routine now
            if isinstance(trials_6, data.TrialHandler2) and thisTrial_6.thisN != trials_6.thisTrial.thisN:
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
                    _key_resp_so_allKeys.extend(theseKeys)
                    if len(_key_resp_so_allKeys):
                        key_resp_so.keys = _key_resp_so_allKeys[-1].name  # just the last key pressed
                        key_resp_so.rt = _key_resp_so_allKeys[-1].rt
                        # was this correct?
                        if (key_resp_so.keys == str(corrImage)) or (key_resp_so.keys == corrImage):
                            key_resp_so.corr = 1
                        else:
                            key_resp_so.corr = 0
                        # a response ends the routine
                        continueRoutine = False
                # Run 'Each Frame' code from code_51
                ##STIMULUS TRIGGERS##
                if word_re_2.status == STARTED and not stimulus_pulse_22_started:
                    # Determine word type for LSL marker based on ques_trig_sceobj value
                    if ques_trig_sceobj == 26:
                        lsl_marker = f'RE_OBJECT_WORD_2_PRE_{word}'
                    elif ques_trig_sceobj == 27:
                        lsl_marker = f'RE_SCENE_WORD_2_PRE_{word}'
                    else:  # ques_trig_sceobj == 45 (new word)
                        lsl_marker = f'RE_NEW_WORD_2_PRE_{word}'
                    win.callOnFlip(send_trigger, ques_trig_sceobj)
                    lsl_outlet.push_sample([lsl_marker])
                    stimulus_pulse_22_start_time = globalClock.getTime()
                    stimulus_pulse_22_started = True

                if stimulus_pulse_22_started and not stimulus_pulse_22_ended:
                    if globalClock.getTime() - stimulus_pulse_22_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_22_ended = True
                # Run 'Each Frame' code from code_42
                if key_resp_so.keys== 'left' and not stimulus_pulse_sce_started:
                    if key_resp_so.corr == 1:
                        win.callOnFlip(send_trigger, 226)
                        lsl_outlet.push_sample(['RE_SCENE_RESP_CORRECT_PRE'])
                    else:
                        win.callOnFlip(send_trigger, 225)
                        lsl_outlet.push_sample(['RE_SCENE_RESP_INCORRECT_PRE'])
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
                # Run 'Each Frame' code from code_45
                if key_resp_so.keys =='right' and not stimulus_pulse_obj_started:
                    if key_resp_so.corr == 1:
                        win.callOnFlip(send_trigger, 228)
                        lsl_outlet.push_sample(['RE_OBJECT_RESP_CORRECT_PRE'])
                    else:
                        win.callOnFlip(send_trigger, 227)
                        lsl_outlet.push_sample(['RE_OBJECT_RESP_INCORRECT_PRE'])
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
                        lsl_outlet.push_sample(['RE_SO_RESP_TIMEOUT_PRE'])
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
                        # Mark timeout text as FINISHED so component loop doesn't reset continueRoutine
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
                # Add empty values for key_resp_so columns when routine is skipped
                trials_6.addData('key_resp_so.keys', None)
                trials_6.addData('key_resp_so.corr', None)
                trials_6.addData('key_resp_so.rt', None)
            # check responses
            if key_resp_so.keys in ['', [], None]:  # No response was made
                key_resp_so.keys = None
                # was no response the correct answer?!
                if str(corrImage).lower() == 'none':
                   key_resp_so.corr = 1;  # correct non-response
                else:
                   key_resp_so.corr = 0;  # failed to respond (incorrectly)
            # store data for trials_6 (TrialHandler)

            if key_resp_so.keys != None:
                trials_6.addData('key_resp_so.keys', key_resp_so.keys)
                trials_6.addData('key_resp_so.corr', key_resp_so.corr)
                trials_6.addData('key_resp_so.rt', key_resp_so.rt)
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
            # Run 'Begin Routine' code from code_46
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

            # Run 'Begin Routine' code from code_8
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
            _key_resp_slider_allKeys = []
            # store start times for Confidence (only if routine runs)
            if said_old:
                Confidence.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
                Confidence.tStart = globalClock.getTime(format='float')
                Confidence.status = STARTED
                thisExp.addData('Confidence.started', Confidence.tStart)
                # Initialize timeout columns for Confidence
                thisExp.addData('timeout_text_slider.started', None)
                thisExp.addData('timeout_text_slider.stopped', None)
            else:
                # Add empty value for consistent columns when routine is skipped
                thisExp.addData('Confidence.started', None)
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
            if isinstance(trials_6, data.TrialHandler2) and thisTrial_6.thisN != trials_6.thisTrial.thisN:
                continueRoutine = False
            Confidence.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                # Run 'Each Frame' code from code_46
                if text_slider.status == STARTED and not stimulus_pulse_confi_started:
                    win.callOnFlip(send_trigger, 50)
                    lsl_outlet.push_sample(['CONFIDENCE_ONSET_PRE'])
                    stimulus_pulse_confi_start_time = globalClock.getTime()
                    stimulus_pulse_confi_started = True

                if stimulus_pulse_confi_started and not stimulus_pulse_confi_ended:
                    if globalClock.getTime() - stimulus_pulse_confi_start_time >= 0.005:
                        win.callOnFlip(send_trigger, 0)
                        stimulus_pulse_confi_ended = True
                # Run 'Each Frame' code from code_8
                # Only process slider keys if timeout hasn't triggered
                # (otherwise event.getKeys would consume space and break timeout continuation)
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
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_1_PRE'])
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
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_2_PRE'])
                                stimulus_pulse_2_start_time = globalClock.getTime()
                                stimulus_pulse_2_started = True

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
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_3_PRE'])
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
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_4_PRE'])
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
                                lsl_outlet.push_sample(['CONFIDENCE_RESP_5_PRE'])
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
                    _key_resp_slider_allKeys.extend(theseKeys)
                    if len(_key_resp_slider_allKeys):
                        key_resp_slider.keys = _key_resp_slider_allKeys[-1].name  # just the last key pressed
                        key_resp_slider.rt = _key_resp_slider_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False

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
                        lsl_outlet.push_sample(['CONFIDENCE_RESP_TIMEOUT_PRE'])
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
                        # Mark timeout text as FINISHED so component loop doesn't reset continueRoutine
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
            # store stop times for Confidence (only if routine ran)
            if said_old:
                Confidence.tStop = globalClock.getTime(format='float')
                Confidence.tStopRefresh = tThisFlipGlobal
                thisExp.addData('Confidence.stopped', Confidence.tStop)
                # Handle timeout_text_slider: add stopped timestamp if it was shown
                if conf_timed_out:
                    thisExp.timestampOnFlip(win, 'timeout_text_slider.stopped')
            else:
                # Add empty value for consistent columns when routine is skipped
                thisExp.addData('Confidence.stopped', None)
            # check responses
            if key_resp_slider.keys in ['', [], None]:  # No response was made
                key_resp_slider.keys = None
            trials_6.addData('slider.response', slider.getRating())
            trials_6.addData('slider_response', slider_response)
            trials_6.addData('slider_response.rt', slider_response_rt)
            trials_6.addData('slider.rt', slider.getRT())
            trials_6.addData('key_resp_slider.keys', key_resp_slider.keys)
            # Always add rt and duration columns for consistency
            if key_resp_slider.keys is not None:
                trials_6.addData('key_resp_slider.rt', key_resp_slider.rt)
            else:
                trials_6.addData('key_resp_slider.rt', None)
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

            # store start times for Record (only if routine runs)
            if said_old:
                Record.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
                Record.tStart = globalClock.getTime(format='float')
                Record.status = STARTED
                thisExp.addData('Record.started', Record.tStart)
            else:
                # Add empty value for consistent columns when routine is skipped
                thisExp.addData('Record.started', None)
            Record.maxDuration = None
            # keep track of which components have finished
            Record_descriptionComponents = Record.components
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
            if isinstance(trials_6, data.TrialHandler2) and thisTrial_6.thisN != trials_6.thisTrial.thisN:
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
                    lsl_outlet.push_sample(['RECORD_ONSET_PRE'])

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
                    win.timeOnFlip(timeout_text_record, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'timeout_text_record.started')
                    # update status
                    timeout_text_record.status = STARTED
                    timeout_text_record.setAutoDraw(True)
                    # Send trigger for Record timeout onset
                    win.callOnFlip(send_trigger, 29)
                    lsl_outlet.push_sample(['RECORD_RESP_TIMEOUT_PRE'])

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
                        lsl_outlet.push_sample(['RECORD_RESP_END_PRE'])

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
            # store stop times for Record (only if routine ran)
            if said_old:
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
                # Handle timeout_text_record: add stopped timestamp if it was shown, or None values if it wasn't
                if timeout_text_record.status == STARTED:
                    # timeout_text_record was shown (participant timed out)
                    # Use timestampOnFlip for proper timing alignment with started
                    thisExp.timestampOnFlip(win, 'timeout_text_record.stopped')
                elif timeout_text_record.status == NOT_STARTED:
                    # timeout_text_record was never shown (participant pressed space before timeout)
                    thisExp.addData('timeout_text_record.started', None)
                    thisExp.addData('timeout_text_record.stopped', None)
            else:
                # Add empty values for consistent columns when routine is skipped
                thisExp.addData('Record.stopped', None)

            # Save the recording
            if mic_record.status == STARTED:
                mic_record.stop()
            desc_filepath = ''
            descClip = None

            if said_old and Record.status == STARTED:
                # BIDS-compliant filename: sub-{subject}_task-wi_{session}_{time}_{phase}_{word}.wav
                desc_filename = f"sub-{expInfo['participant']}_task-wi_{session}_{time}_encoding_retrieval_{word}.wav"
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
            trials_6.addData('description_recording_file', desc_recording_file)
            trials_6.addData('description_transcription', desc_transcription)

            # the Routine "Record" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()


            thisExp.nextEntry()

        # completed 1.0 repeats of 'trials_6'

        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()

        # --- Prepare to start Routine "Break" ---
        # if running in a Session with a Liaison client, send data up to now
        if thisSession is not None:
            thisSession.sendExperimentData()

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
        # Run 'Begin Routine' code from code_10
        if block_counter==1:
          text_break.setText('You have completed the test section for block 1. You can now take a short break. Please do not take longer than 1 minute for this break. \n\n Press space to continue when ready')
        elif block_counter ==2:
           text_break.setText('You have completed the test section for block 2. You can now take a short break. Please do not take longer than 1 minute for this break. \n\n Press space to continue when ready')
        elif block_counter ==3:
            text_break.setText('You have completed the test section for block 3. \n\n Press space to continue')
#        elif block_counter==4:
#           text_break.setText('You have completed the test section for block 4. Press space to continue.')
        # Run 'Begin Routine' code from code_48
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
        if isinstance(trials_7, data.TrialHandler2) and thisTrial_7.thisN != trials_7.thisTrial.thisN:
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
            # Run 'Each Frame' code from code_48
            if text_break.status == STARTED and not stimulus_pulse_breakb_started:
                win.callOnFlip(send_trigger, 42)
                lsl_outlet.push_sample([f'BREAK_BLOCK_PRE_{block_counter}'])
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
        trials_7.addData('key_resp_break.keys',key_resp_break.keys)
        if key_resp_break.keys != None:  # we had a response
            trials_7.addData('key_resp_break.rt', key_resp_break.rt)
        # the Routine "Break" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
    # completed 1.0 repeats of 'trials_7'


    # --- Prepare to start Routine "Instruct_end_re_pre" ---
    # create an object to store info about Routine Instruct_end_re_pre
    Instruct_end_re_pre = data.Routine(
        name='Instruct_end_re_pre',
        components=[text_end_re, key_resp_end_re],
    )
    Instruct_end_re_pre.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_end_re
    key_resp_end_re.keys = []
    key_resp_end_re.rt = []
    _key_resp_end_re_allKeys = []
    # Run 'Begin Routine' code from code_50
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_end_started = False
    stimulus_pulse_end_ended = False

    # store start times for Instruct_end_re_pre
    Instruct_end_re_pre.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_end_re_pre.tStart = globalClock.getTime(format='float')
    Instruct_end_re_pre.status = STARTED
    thisExp.addData('Instruct_end_re_pre.started', Instruct_end_re_pre.tStart)
    Instruct_end_re_pre.maxDuration = None
    # keep track of which components have finished
    EndComponents = Instruct_end_re_pre.components
    for thisComponent in Instruct_end_re_pre.components:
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

    # --- Run Routine "Instruct_end_re_pre" ---
    Instruct_end_re_pre.forceEnded = routineForceEnded = not continueRoutine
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
        # Run 'Each Frame' code from code_50
        if text_end_re.status == STARTED and not stimulus_pulse_end_started:
            win.callOnFlip(send_trigger, 43)
            lsl_outlet.push_sample(['RE_END_PRE'])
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
            Instruct_end_re_pre.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_end_re_pre.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_end_re_pre" ---
    for thisComponent in Instruct_end_re_pre.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_end_re_pre
    Instruct_end_re_pre.tStop = globalClock.getTime(format='float')
    Instruct_end_re_pre.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_end_re_pre.stopped', Instruct_end_re_pre.tStop)
    # check responses
    if key_resp_end_re.keys in ['', [], None]:  # No response was made
        key_resp_end_re.keys = None
    thisExp.addData('key_resp_end_re.keys',key_resp_end_re.keys)
    if key_resp_end_re.keys != None:  # we had a response
        thisExp.addData('key_resp_end_re.rt', key_resp_end_re.rt)
    # Add experiment end time to expInfo before saving last entry
    expInfo['expEnd'] = data.getDateStr(format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6)
    thisExp.nextEntry()
    # the Routine "Instruct_end_re_pre" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # Save xlsx after expEnd is set (so expEnd is included in the file)
    # trials_6 (retrieval)
    if trials_6.trialList in ([], [None], None):
        params = []
    else:
        params = trials_6.trialList[0].keys()
    trials_6.saveAsExcel(excelFileName, sheetName='trials_6',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])

    # Run 'Instruct_end_re_pre Experiment' code from code_11
    #Close the connection to the serial port
    port.close()

    # Save all microphone recordings
    # Tags are BIDS-compliant: sub-{subject}_task-wi_{session}_{time}_{phase}_{word}
    for tag in mic_record.clips:
        for i, clip in enumerate(mic_record.clips[tag]):
            # The tag is the filename without extension
            desc_filename = f"{tag}.wav"
            # if there's more than 1 clip with this tag, append a counter for all beyond the first
            if i > 0:
                desc_filename = f"{tag}_{i}.wav"
            clip.save(os.path.join(descRecFolder, desc_filename))

    # mark experiment as finished
    endExperiment(thisExp, win=win)


def endExperiment(thisExp, win=None):
    """
    Instruct_end_re_pre this experiment, performing final shut down operations.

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
    thisExp = setupData(expInfo=expInfo)
    timestamp = data.getDateStr(format="%Y%m%d_%H%M%S")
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

    # BIDS-compatible filenames
    bids_basename = f"sub-{subject}_task-wi_{session}_{time}_encoding_retrieval"

    logFileName = os.path.join(beh_dir, f"{bids_basename}.log")
    excelFileName = os.path.join(beh_dir, f"{bids_basename}.xlsx")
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
