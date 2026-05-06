#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WI Task - Familiarisation (PRE-SLEEP)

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
from psychopy import locale_setup, prefs, plugins, sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware, core
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER, priority)
from psychopy.hardware import keyboard
from psychopy.hardware.microphone import MicrophoneDevice
from psychopy.tools import environmenttools
from psychopy.sound import microphone
import psychopy.iohub as io

# PsychoPy preferences
prefs.hardware['audioLib'] = 'sounddevice'
prefs.hardware['audioLatencyMode'] = '3'

# --- Serial port initialization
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
lsl_info = StreamInfo('WI_Trigger', 'Markers', 1, 0, 'string', 'wi_task')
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
    parser = argparse.ArgumentParser(description='WI Task - Familiarisation')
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

# home directory
# Script location and project root
script_dir = os.path.dirname(os.path.abspath(__file__))  # tasks/ folder
project_root = os.path.dirname(script_dir)  # WI_task/ folder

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

desc_mic_p = sound.microphone.Microphone(
    device=get_default_mic_device(),
    channels=1,
    sampleRateHz=48000,
    maxRecordingSize=500000.0,  # ~10 seconds at 48000 Hz
)

try:
    desc_mic_p.start()
    core.wait(0.05)  # Brief pause to let PTB initialize
    desc_mic_p.stop()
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
expName = f'{_args.session}_PRE-SLEEP_familiarisation'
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
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    # define subject number for BIDS naming
    subject = expInfo['participant']

    # Create BIDS-compatible folder structure:
    # data/sub-{subject}/ses-{num}/beh/ (for .xlsx, .csv, .psydat, .log)
    # data/sub-{subject}/ses-{num}/beh/audio/ (for .wav recordings)
    subject_dir = os.path.join(data_dir, f'sub-{subject}')
    session_dir = os.path.join(subject_dir, session)
    beh_dir = os.path.join(session_dir, 'beh')

    # Create directories if they don't exist
    if not os.path.exists(beh_dir):
        os.makedirs(beh_dir)

    # BIDS-compatible filename: sub-{subject}_task-wi_ses-{num}_{time}_{phase}
    filename = f"sub-{subject}_task-wi_{session}_{time}_familiarisation"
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

    # Make folder to store recordings from mic
    # BIDS-compliant: data/sub-{subject}/ses-{num}/
    subject = expInfo['participant']
    # Audio recordings folder: data/sub-{subject}/ses-{num}/beh/audio/
    audio_dir = os.path.join(data_dir, f'sub-{subject}', session, 'beh', 'audio')
    if not os.path.isdir(audio_dir):
        os.makedirs(audio_dir)
    descRecFolder = audio_dir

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

    # --- Initialize components for Routine "Instruct_welc" ---
    ins_welc = visual.TextStim(win=win, name='ins_welc',
        text='Welcome to this word-image task! This is a memory task where you will be asked to form an association between an image and a word by imagining a story to connect them. \n\nPlease read all instructions carefully and ask the experimenter if you have questions. \n\n Press space to continue.',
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

    # Test beep tone (use SoundDeviceSound on all platforms)
    test_sound = SoundDeviceSound(value='A', secs=0.5, volume=0.5)
    test_sound.setSound('A')  # Initialize the tone

    # State tracking for sound/mic check
    sound_tested = False
    mic_tested = False
    mic_check_passed = False
    mic_recording = False
    mic_failed = False  # Track if last mic test failed
    mic_record_start_time = None  # For non-blocking recording
    mic_data_buffer = None  # Store recording data

    # Keyboard for sound/mic tests (separate from main key_resp_ins_audio)
    test_keys = keyboard.Keyboard(backend=_kb_backend)

    # --- Initialize components for Routine "Instruct_task" ---
    ins_task = visual.TextStim(win=win, name='ins_task',
        text='The pre-sleep session of this task has 3 parts.\n\nBefore the task begins, you will be able to go through one practice run to make sure you understand each part.\n\n\n\nPress space to continue to the practice.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_task = keyboard.Keyboard(backend=_kb_backend)

    # --- Initialize components for Routine "Instruct_famil_p" ---
    ins_famil_p = visual.TextStim(win=win, name='ins_famil_p',
        text='You will now be shown a series of scenes and objects. \n\nTry and notice the characteristics of each image that stand out to you and familiarise yourself with them. \n\nDescriptive words below the image are there to help you remember what you see but you do not need to memorise them. \n\n\n\nPress space to start.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_famil_p = keyboard.Keyboard(backend=_kb_backend)
    title_ins_famil_p = visual.TextBox2(
         win, text='Practice - Familiarisation', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=1.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_ins_famil_p',
         depth=-2, autoLog=True,
    )

    # --- Initialize components for Routine "Famil_p" ---
    image_famil_p = visual.ImageStim(
        win=win,
        name='image_famil_p',
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=0.0)

    # Description ins_end_p displayed below each image_famil during practice familiarisation
    desc_famil_p = visual.TextStim(win=win, name='desc_famil_p',
        text='',
        font='Arial',
        pos=(0, -0.32), draggable=False, height=0.05, wrapWidth=0.8, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-1.0)
    fixation_famil_p = visual.ShapeStim(
        win=win, name='fixation_famil_p', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=-1.0, interpolate=True, autoDraw=False)

    # --- Initialize components for Routine "Instruct_en_p" ---
    ins_en_p = visual.TextStim(win=win, name='ins_en_p',
        text="You will now be shown the images again. Each image will be paired with a word, which you will both see and hear. Try and imagine a story connecting the image and the word to help you remember the pair. \n\n\n\nPress space to start.",
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_en_p = keyboard.Keyboard(backend=_kb_backend)
    title_ins_en_p = visual.TextBox2(
         win, text='Practice - Encoding', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=3.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.5, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_ins_en_p',
         depth=-2, autoLog=True,
    )

    # --- Initialize components for Routine "Encoding_p" ---
    fixation_en_p = visual.ShapeStim(
        win=win, name='fixation_en_p', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True, autoDraw=False)
    word_en_p = visual.TextStim(win=win, name='word_en_p',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-3.0);
    sound_en_p = devices['sounds']['sound_1']
    sound_en_p.setVolume(1.0)
    image_en_p = visual.ImageStim(
        win=win,
        name='image_en_p',
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-5.0)

    # --- Initialize components for Routine "Instruct_re_p" ---
    ins_re_p = visual.TextStim(win=win, name='ins_re_p',
        text='You will now see and hear a series of words. For each word, use the left and right arrow keys to select whether it is "old" or "new." \n\nIf you have heard/seen the word before, select "old." If you have not heard/seen the word before, select "new." If the word was "old," you will be asked whether it was paired with a scene or an object.  \n\nYou will then rate your confidence in your answer on a scale of 1 to 5 and record a short description of the image you remember.\n\n\n\nPress space to start.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_re_p = keyboard.Keyboard(backend=_kb_backend)
    title_re_p = visual.TextBox2(
         win, text='Practice - Testing', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=3.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_re_p',
         depth=-2, autoLog=True,
    )

    # --- Initialize components for Routine "Retrieval_p" ---
    fixation_re_p = visual.ShapeStim(
        win=win, name='fixation_re_p', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True, autoDraw=False)
    word_re_p = visual.TextStim(win=win, name='word_re_p',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-1.0);
    sound_re_p = devices['sounds']['sound_2']
    sound_re_p.setVolume(1.0)
    old_text_p = visual.TextStim(win=win, name='old_text_p',
        text='',
        font='Arial',
        pos=(0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-3.0);
    new_text_p = visual.TextStim(win=win, name='new_text_p',
        text='',
        font='Arial',
        pos=(-0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-4.0);
    key_resp_on_p = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Retrieval_p (Old/New selection)
    timeout_text_on_p = visual.TextStim(win=win, name='timeout_text_on_p',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for Routine "Retrieval_2_p" ---
    word_re_2_p = visual.TextStim(win=win, name='word_re_2_p',
        text='',
        font='Arial',
        pos=(0, 0.35), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-1.0);
    object_text_p = visual.TextStim(win=win, name='object_text_p',
        text='',
        font='Arial',
        pos=(0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-2.0);
    scene_text_p = visual.TextStim(win=win, name='scene_text_p',
        text='',
        font='Arial',
        pos=(-0.35, 0), draggable=False, height=0.075, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-3.0);
    key_resp_so_p = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Retrieval_2_p (Scene/Object selection)
    timeout_text_so_p = visual.TextStim(win=win, name='timeout_text_so_p',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for Routine "Confidence_p" ---
    slider_p = visual.Slider(win=win, name='slider_p',
        startValue=None, size=(1.0, 0.1), pos=(0, 0), units=win.units,
        labels=[1,2,3,4,5], ticks=(1, 2, 3, 4, 5), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor='LightGray', markerColor='Red', lineColor='White', colorSpace='rgb',
        font='Open Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    text_slider_p = visual.TextStim(win=win, name='text_slider_p',
        text='',
        font='Arial',
        pos=(0, 0.30), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-2.0);
    key_resp_slider_p = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Confidence_p (shown when 10s limit reached)
    timeout_text_slider_p = visual.TextStim(win=win, name='timeout_text_slider_p',
        text='Response timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for Routine "Instruct_record_p" ---
    ins_record_p = visual.TextStim(win=win, name='ins_record_p',
        text='On the next screen, you will record a description of the image you remember out loud into the microphone. Please speak loudly and clearly. You may cite any details you remember (example: "It was a tree in autumn with many branches and red leaves"). \n\nIf you do not remember the image, you can say you do not remember. \n\n\n\nPress space to start recording.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_record_p = keyboard.Keyboard(backend=_kb_backend)
    title_ins_record_p = visual.TextBox2(
         win, text='Practice - Record description', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=3.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_ins_record_p',
         depth=-2, autoLog=True,
    )

    # --- Initialize components for Routine "Record_p" ---
    title_record_p = visual.TextBox2(
         win, text='Record description', placeholder='Type here...', font='Arial',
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
         name='title_record_p',
         depth=-1, autoLog=True,
    )

    text_record_p = visual.TextStim(win=win, name='text_record_p',
        text='Speak now. \n\n\n\n Press space to end the recording.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_record_p = keyboard.Keyboard(backend=_kb_backend)

    # Timeout message for Record_p (shown when 10s limit reached)
    timeout_text_record_p = visual.TextStim(win=win, name='timeout_text_record_p',
        text='Recording timed out. Press space to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for Routine "Instruct_end_practice" ---
    ins_end_p = visual.TextStim(win=win, name='ins_end_p',
        text='You have completed the practice for all three parts of this task. The real task will begin after you are given instructions by the experimenter. Please inform them now that you have completed the practice task.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_response_ins_end_p = keyboard.Keyboard(backend=_kb_backend)

    # --- Initialize components for Routine "Instruct_famil" ---
    ins_famil = visual.TextStim(win=win, name='ins_famil',
        text='You will now be shown all of the scenes and objects for this session. \n\nTry and notice the characteristics of each image that stand out to you and familiarise yourself with them. Some descriptive words will be displayed below each image to help you but you do not need to memorise them.\n\n\n\nPress space to start.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_ins_famil = keyboard.Keyboard(backend=_kb_backend)
    title_ins_famil = visual.TextBox2(
         win, text='Real - Familiarisation', placeholder='Type here...', font='Arial',
         ori=0.0, pos=(0, 0.42), draggable=False,      letterHeight=0.05,
         borderWidth=3.0,
         color='white', colorSpace='rgb',
         opacity=None,
         bold=True, italic=False,
         lineSpacing=1.0, speechPoint=None,
         padding=0.0, alignment='center',
         anchor='center', overflow='visible',
         fillColor=None, borderColor=None,
         flipHoriz=False, flipVert=False, languageStyle='LTR',
         editable=False,
         name='title_ins_famil',
         depth=-2, autoLog=True,
    )

    # --- Initialize components for Routine "Familiarisation" ---
    fixation_famil = visual.ShapeStim(
        win=win, name='fixation_famil', vertices='cross',
        size=(0.15, 0.15),
        ori=1.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True, autoDraw=False)
    image_famil = visual.ImageStim(
        win=win,
        name='image_famil',
        image=None, mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.5, 0.5),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)

    # Description ins_end_p displayed below each image_famil during familiarisation
    desc_famil = visual.TextStim(win=win, name='desc_famil',
        text='',
        font='Arial',
        pos=(0, -0.32), draggable=False, height=0.05, wrapWidth=0.8, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=-2.0)

    # --- Initialize components for Routine "Instruct_end_famil" ---
    text_end_famil = visual.TextStim(win=win, name='text_end_famil',
        text='You have completed part 1: familiarisation. The encoding and retrieval parts will continue after a short break.\n\n\n\nPlease press space to end the task and inform the experimenter you have finished.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    key_resp_end_famil = keyboard.Keyboard(backend=_kb_backend)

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
    Instruct_1Components = Instruct_welc.components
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
        ##STIMULUS TRIGGERS##
        #Check to see if the stimulus is presented this frame
        #and send the trigger if it is
        if ins_welc.status == STARTED and not stimulus_pulse_start_started: #If the stimulus component has started and the trigger has not yet been sent. Change 'stimulus' to match the name of the component you want the trigger to be sent at the same time as
            win.callOnFlip(send_trigger, 1)
            lsl_outlet.push_sample(['FAM_WELC_INSTRUCT'])
            stimulus_pulse_start_start_time = globalClock.getTime()
            stimulus_pulse_start_started = True #The trigger has now been sent, so we set this to true to avoid a trigger being sent on each frame

        #If it's time to end the pulse, reset the value to "0"
        #so that we don't continue sending triggers on every frame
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
    _key_resp_allKeys = []
    # Run 'Begin Routine' code from code_24
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
    # store start times for Instruct_audio
    Instruct_audio.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_audio.tStart = globalClock.getTime(format='float')
    Instruct_audio.status = STARTED
    thisExp.addData('Instruct_audio.started', Instruct_audio.tStart)
    Instruct_audio.maxDuration = None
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
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_audio* updates

        # if ins_audio is starting this frame...
        if ins_audio.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_audio.frameNStart = frameN  # exact frame index
            ins_audio.tStart = t  # local t and not account for scr refresh
            ins_audio.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_audio, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_audio.started')
            # update status
            ins_audio.status = STARTED
            ins_audio.setAutoDraw(True)

        # if ins_audio is active this frame...
        if ins_audio.status == STARTED:
            # update params
            pass

        # *key_resp_ins_audio* updates
        waitOnFlip = False

        # if key_resp_ins_audio is starting this frame...
        if key_resp_ins_audio.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_audio.frameNStart = frameN  # exact frame index
            key_resp_ins_audio.tStart = t  # local t and not account for scr refresh
            key_resp_ins_audio.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_audio, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_audio.started')
            # update status
            key_resp_ins_audio.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_audio.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_audio.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_audio.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_audio.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_allKeys.extend(theseKeys)
            if len(_key_resp_allKeys):
                key_resp_ins_audio.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                key_resp_ins_audio.rt = _key_resp_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # Run 'Each Frame' code from code_24
        if ins_audio.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 2)
            lsl_outlet.push_sample(['FAM_AUDIO_CHECK'])
            stimulus_pulse_inst_start_time = globalClock.getTime()
            stimulus_pulse_inst_started = True

        if stimulus_pulse_inst_started and not stimulus_pulse_inst_ended:
            if globalClock.getTime() - stimulus_pulse_inst_start_time >= 0.005:
                win.callOnFlip(send_trigger, 0)
                stimulus_pulse_inst_ended = True

        # --- Sound/Microphone check and device selector ---
        # Draw icons and slider_p when instruction ins_end_p is shown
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
                    mic_check_passed = False  # Reset for retry
                    mic_record_start_time = globalClock.getTime()
                    # Start recording using PsychoPy's microphone (already has PTB stream open)
                    desc_mic_p.start()

            # Update test sound volume from slider_p
            current_vol = volume_slider.getRating()
            if current_vol is not None:
                test_sound.setVolume(current_vol)

            # Show status messages for mic test (only draw when needed)
            if mic_recording:
                mic_recording_msg.draw()
            elif mic_failed:
                mic_retry_msg.draw()
            elif mic_check_passed:
                check_mic.draw()
                mic_ok_label.draw()

            # Check if mic recording is complete (non-blocking)
            if mic_recording and mic_record_start_time is not None:
                # Poll the microphone to prevent buffer overflow
                desc_mic_p.poll()
                if globalClock.getTime() - mic_record_start_time >= 2.0:
                    # Recording finished, check amplitude
                    import numpy as np
                    try:
                        # Stop PsychoPy microphone recording
                        result = desc_mic_p.stop()
                        # Handle different return types from stop()
                        audio_data = None
                        
                        # On Linux with PTB, audio is in the 'recording' list
                        if sys.platform == 'linux' and hasattr(desc_mic_p, 'recording') and len(desc_mic_p.recording) > 0:
                            last_clip = desc_mic_p.recording[-1]
                            if hasattr(last_clip, 'samples'):
                                audio_data = last_clip.samples
                            elif hasattr(last_clip, 'data'):
                                audio_data = last_clip.data
                        # Try result.data first (AudioClip object on Mac/Windows)
                        elif hasattr(result, 'data'):
                            audio_data = result.data
                        # Try tuple (data, rate)
                        elif isinstance(result, tuple) and len(result) > 0:
                            audio_data = result[0]
                        # Try getAudioData method
                        elif hasattr(result, 'getAudioData'):
                            audio_data = result.getAudioData()
                        # Try clips list as fallback
                        elif hasattr(desc_mic_p, 'clips') and len(desc_mic_p.clips) > 0:
                            last_clip = desc_mic_p.clips[-1]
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
                            print(f"[Mic test] Max amplitude: {max_amplitude:.4f}")
                            if max_amplitude > 0.03:
                                mic_check_passed = True
                                mic_tested = True
                            else:
                                mic_failed = True
                        else:
                            mic_failed = True
                    except Exception as e:
                        print(f"Mic test error: {e}")
                        mic_failed = True
                    mic_recording = False
                    mic_record_start_time = None
                    # Note: Don't clear clips on Linux as it may affect PTB state
                    if sys.platform != 'linux' and hasattr(desc_mic_p, 'clips'):
                        desc_mic_p.clips = {}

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
            Instruct_audio.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_audio.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_audio" ---
    for thisComponent in Instruct_audio.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_audio
    Instruct_audio.tStop = globalClock.getTime(format='float')
    Instruct_audio.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_audio.stopped', Instruct_audio.tStop)
    # check responses
    if key_resp_ins_audio.keys in ['', [], None]:  # No response was made
        key_resp_ins_audio.keys = None
    thisExp.addData('key_resp_ins_audio.keys',key_resp_ins_audio.keys)
    if key_resp_ins_audio.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_audio.rt', key_resp_ins_audio.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_audio" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # --- Prepare to start Routine "Instruct_task" ---
    # create an object to store info about Routine Instruct_task
    Instruct_task = data.Routine(
        name='Instruct_task',
        components=[ins_task, key_resp_ins_task],
    )
    Instruct_task.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_task
    key_resp_ins_task.keys = []
    key_resp_ins_task.rt = []
    _key_resp_ins_task_allKeys = []
    # Run 'Begin Routine' code from code_29
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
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
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1

    # ------- Run Routine "Instruct_task" -------
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_task* updates
        if ins_task.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_task.frameNStart = frameN  # exact frame index
            ins_task.tStart = t  # local t and not global t
            # update status
            ins_task.setAutoDraw(True)

        # *key_resp_ins_task* updates
        waitOnFlip = False
        if key_resp_ins_task.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_task.frameNStart = frameN  # exact frame index
            key_resp_ins_task.tStart = t  # local t and not global t
            # update status
            key_resp_ins_task.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_task.clock.reset)  # t=0 on screen flip
            win.callOnFlip(key_resp_ins_task.clearEvents, eventType='keyboard')
        if key_resp_ins_task.status == STARTED:
            theseKeys = key_resp_ins_task.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_ins_task_allKeys.extend(theseKeys)
            if len(_key_resp_ins_task_allKeys):
                key_resp_ins_task.keys = _key_resp_ins_task_allKeys[-1].name  # just the last key pressed
                key_resp_ins_task.rt = _key_resp_ins_task_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # Run 'Each Frame' code from code_30
        if ins_task.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 3)
            lsl_outlet.push_sample(['FAM_TASK_INSTRUCT'])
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
            pauseExperiment(thisExp, win=win)
            # re-run the routine from the beginning
            Instruct_task.status = NOT_STARTED
            continueRoutine = True
            # reset component parameters
            ins_task.setAutoDraw(False)
            key_resp_ins_task.status = NOT_STARTED
            key_resp_ins_task.keys = []
            key_resp_ins_task.rt = []
            _key_resp_ins_task_allKeys = []
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            continue

        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineTimer.reset()
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_task.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if we're pausing or halting the routine
            win.flip()

    # ------- Ending Routine "Instruct_task" -------
    for thisComponent in Instruct_task.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_task
    Instruct_task.tStop = globalClock.getTime(format='float')
    Instruct_task.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_task.stopped', Instruct_task.tStop)
    # check responses
    if key_resp_ins_task.keys in ['', [], None]:  # No response was made
        key_resp_ins_task.keys = None
    thisExp.addData('key_resp_ins_task.keys',key_resp_ins_task.keys)
    if key_resp_ins_task.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_task.rt', key_resp_ins_task.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_task" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # --- Prepare to start Routine "Instruct_famil_p" ---
    # create an object to store info about Routine Instruct_famil_p
    Instruct_famil_p = data.Routine(
        name='Instruct_famil_p',
        components=[ins_famil_p, key_resp_ins_famil_p, title_ins_famil_p],
    )
    Instruct_famil_p.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_famil_p
    key_resp_ins_famil_p.keys = []
    key_resp_ins_famil_p.rt = []
    _key_resp_2_allKeys = []
    title_ins_famil_p.reset()
    # Run 'Begin Routine' code from code_25
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
    # store start times for Instruct_famil_p
    Instruct_famil_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_famil_p.tStart = globalClock.getTime(format='float')
    Instruct_famil_p.status = STARTED
    thisExp.addData('Instruct_famil_p.started', Instruct_famil_p.tStart)
    Instruct_famil_p.maxDuration = None
    # keep track of which components have finished
    Instruct_famil_pComponents = Instruct_famil_p.components
    for thisComponent in Instruct_famil_p.components:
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

    # --- Run Routine "Instruct_famil_p" ---
    Instruct_famil_p.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_famil_p* updates

        # if ins_famil_p is starting this frame...
        if ins_famil_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_famil_p.frameNStart = frameN  # exact frame index
            ins_famil_p.tStart = t  # local t and not account for scr refresh
            ins_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_famil_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_famil_p.started')
            # update status
            ins_famil_p.status = STARTED
            ins_famil_p.setAutoDraw(True)

        # if ins_famil_p is active this frame...
        if ins_famil_p.status == STARTED:
            # update params
            pass

        # *key_resp_ins_famil_p* updates
        waitOnFlip = False

        # if key_resp_ins_famil_p is starting this frame...
        if key_resp_ins_famil_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_famil_p.frameNStart = frameN  # exact frame index
            key_resp_ins_famil_p.tStart = t  # local t and not account for scr refresh
            key_resp_ins_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_famil_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_famil_p.started')
            # update status
            key_resp_ins_famil_p.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_famil_p.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_famil_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_famil_p.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_famil_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_2_allKeys.extend(theseKeys)
            if len(_key_resp_2_allKeys):
                key_resp_ins_famil_p.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                key_resp_ins_famil_p.rt = _key_resp_2_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False

        # *title_ins_famil_p* updates

        # if title_ins_famil_p is starting this frame...
        if title_ins_famil_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            title_ins_famil_p.frameNStart = frameN  # exact frame index
            title_ins_famil_p.tStart = t  # local t and not account for scr refresh
            title_ins_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(title_ins_famil_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'title_ins_famil_p.started')
            # update status
            title_ins_famil_p.status = STARTED
            title_ins_famil_p.setAutoDraw(True)

        # if title_ins_famil_p is active this frame...
        if title_ins_famil_p.status == STARTED:
            # update params
            pass
        # Run 'Each Frame' code from code_25
        if ins_famil_p.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 4)
            lsl_outlet.push_sample(['FAM_FAM_PRACTICE_INSTRUCT'])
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
            Instruct_famil_p.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_famil_p.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_famil_p" ---
    for thisComponent in Instruct_famil_p.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_famil_p
    Instruct_famil_p.tStop = globalClock.getTime(format='float')
    Instruct_famil_p.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_famil_p.stopped', Instruct_famil_p.tStop)
    # check responses
    if key_resp_ins_famil_p.keys in ['', [], None]:  # No response was made
        key_resp_ins_famil_p.keys = None
    thisExp.addData('key_resp_ins_famil_p.keys',key_resp_ins_famil_p.keys)
    if key_resp_ins_famil_p.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_famil_p.rt', key_resp_ins_famil_p.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_famil_p" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(practice_dir, 'L_Familiarisation_practice_test.xlsx')
    else:
        conditionsFile = os.path.join(practice_dir, 'L_Familiarisation_practice.xlsx')
    trials = data.TrialHandler2(
        name='trials',
        nReps=1.0,
        method='random',
        extraInfo=expInfo,
        originPath=-1,
        trialList=data.importConditions(conditionsFile),
        seed=None,
    )
    thisExp.addLoop(trials)  # add the loop to the experiment
    thisTrial = trials.trialList[0]  # so we can initialise stimuli with some values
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

        # --- Prepare to start Routine "Famil_p" ---
        # create an object to store info about Routine Famil_p
        Famil_p = data.Routine(
            name='Famil_p',
            components=[image_famil_p, desc_famil_p, fixation_famil_p],
        )
        Famil_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat

        # images
        imagePath = findImagePath(images)
        image_famil_p.setImage(imagePath)

        # description ins_end_p from spreadsheet
        if 'description' in thisTrial and thisTrial['description']:
            desc_famil_p.setText(thisTrial['description'])
        else:
            desc_famil_p.setText('')
        fixation_famil_p.setOri(0.0)
        # store start times for Famil_p
        Famil_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Famil_p.tStart = globalClock.getTime(format='float')
        Famil_p.status = STARTED
        thisExp.addData('Famil_p.started', Famil_p.tStart)
        Famil_p.maxDuration = None
        # keep track of which components have finished
        Famil_pComponents = Famil_p.components
        for thisComponent in Famil_p.components:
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

        # --- Run Routine "Famil_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials, data.TrialHandler2) and thisTrial.thisN != trials.thisTrial.thisN:
            continueRoutine = False
        Famil_p.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *image_famil_p* updates

            # if image_famil_p is starting this frame...
            if image_famil_p.status == NOT_STARTED and fixation_famil_p.status==FINISHED:
                # keep track of start time/frame for later
                image_famil_p.frameNStart = frameN  # exact frame index
                image_famil_p.tStart = t  # local t and not account for scr refresh
                image_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(image_famil_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'image_famil_p.started')
                # update status
                image_famil_p.status = STARTED
                image_famil_p.setAutoDraw(True)

            # if image_famil_p is active this frame...
            if image_famil_p.status == STARTED:
                # update params
                pass

            # if image_famil_p is stopping this frame...
            if image_famil_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                _famil_p_duration = 1.0 if test else 2.0
                if tThisFlipGlobal > image_famil_p.tStartRefresh + _famil_p_duration-frameTolerance:
                    # keep track of stop time/frame for later
                    image_famil_p.tStop = t  # not accounting for scr refresh
                    image_famil_p.tStopRefresh = tThisFlipGlobal  # on global time
                    image_famil_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_famil_p.stopped')
                    # update status
                    image_famil_p.status = FINISHED
                    image_famil_p.setAutoDraw(False)

            # *desc_famil_p* updates - description ins_end_p below image_famil
            # if desc_famil_p is starting this frame...
            if desc_famil_p.status == NOT_STARTED and fixation_famil_p.status==FINISHED:
                # keep track of start time/frame for later
                desc_famil_p.frameNStart = frameN  # exact frame index
                desc_famil_p.tStart = t  # local t and not account for scr refresh
                desc_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(desc_famil_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'desc_famil_p.started')
                # update status
                desc_famil_p.status = STARTED
                desc_famil_p.setAutoDraw(True)

            # if desc_famil_p is active this frame...
            if desc_famil_p.status == STARTED:
                # update params
                pass

            # if desc_famil_p is stopping this frame...
            if desc_famil_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                _famil_p_duration = 1.0 if test else 2.0
                if tThisFlipGlobal > desc_famil_p.tStartRefresh + _famil_p_duration-frameTolerance:
                    # keep track of stop time/frame for later
                    desc_famil_p.tStop = t  # not accounting for scr refresh
                    desc_famil_p.tStopRefresh = tThisFlipGlobal  # on global time
                    desc_famil_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'desc_famil_p.stopped')
                    # update status
                    desc_famil_p.status = FINISHED
                    desc_famil_p.setAutoDraw(False)

            # *fixation_famil_p* updates

            # if fixation_famil_p is starting this frame...
            if fixation_famil_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                fixation_famil_p.frameNStart = frameN  # exact frame index
                fixation_famil_p.tStart = t  # local t and not account for scr refresh
                fixation_famil_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(fixation_famil_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'fixation_famil_p.started')
                # update status
                fixation_famil_p.status = STARTED
                fixation_famil_p.setAutoDraw(True)

            # if fixation_famil_p is active this frame...
            if fixation_famil_p.status == STARTED:
                # update params
                pass

            # if fixation_famil_p is stopping this frame...
            if fixation_famil_p.status == STARTED:
                # is it time to stop? (based on local clock)
                if tThisFlip > 1-frameTolerance:
                    # keep track of stop time/frame for later
                    fixation_famil_p.tStop = t  # not accounting for scr refresh
                    fixation_famil_p.tStopRefresh = tThisFlipGlobal  # on global time
                    fixation_famil_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_famil_p.stopped')
                    # update status
                    fixation_famil_p.status = FINISHED
                    fixation_famil_p.setAutoDraw(False)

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
                Famil_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Famil_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Famil_p" ---
        for thisComponent in Famil_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Famil_p
        Famil_p.tStop = globalClock.getTime(format='float')
        Famil_p.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Famil_p.stopped', Famil_p.tStop)
        # the Routine "Famil_p" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()

    # completed 1.0 repeats of 'trials'

    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    # --- Prepare to start Routine "Instruct_en_p" ---
    # create an object to store info about Routine Instruct_en_p
    Instruct_en_p = data.Routine(
        name='Instruct_en_p',
        components=[ins_en_p, key_resp_ins_en_p, title_ins_en_p],
    )
    Instruct_en_p.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_en_p
    key_resp_ins_en_p.keys = []
    key_resp_ins_en_p.rt = []
    _key_resp_3_allKeys = []
    title_ins_en_p.reset()
    # Run 'Begin Routine' code from code_26
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
    # store start times for Instruct_en_p
    Instruct_en_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_en_p.tStart = globalClock.getTime(format='float')
    Instruct_en_p.status = STARTED
    thisExp.addData('Instruct_en_p.started', Instruct_en_p.tStart)
    Instruct_en_p.maxDuration = None
    # keep track of which components have finished
    Instruct_en_pComponents = Instruct_en_p.components
    for thisComponent in Instruct_en_p.components:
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

    # --- Run Routine "Instruct_en_p" ---
    Instruct_en_p.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_en_p* updates

        # if ins_en_p is starting this frame...
        if ins_en_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_en_p.frameNStart = frameN  # exact frame index
            ins_en_p.tStart = t  # local t and not account for scr refresh
            ins_en_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_en_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_en_p.started')
            # update status
            ins_en_p.status = STARTED
            ins_en_p.setAutoDraw(True)

        # if ins_en_p is active this frame...
        if ins_en_p.status == STARTED:
            # update params
            pass

        # *key_resp_ins_en_p* updates
        waitOnFlip = False

        # if key_resp_ins_en_p is starting this frame...
        if key_resp_ins_en_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_en_p.frameNStart = frameN  # exact frame index
            key_resp_ins_en_p.tStart = t  # local t and not account for scr refresh
            key_resp_ins_en_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_en_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_en_p.started')
            # update status
            key_resp_ins_en_p.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_en_p.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_en_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_en_p.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_en_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_3_allKeys.extend(theseKeys)
            if len(_key_resp_3_allKeys):
                key_resp_ins_en_p.keys = _key_resp_3_allKeys[-1].name  # just the last key pressed
                key_resp_ins_en_p.rt = _key_resp_3_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False

        # *title_ins_en_p* updates

        # if title_ins_en_p is starting this frame...
        if title_ins_en_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            title_ins_en_p.frameNStart = frameN  # exact frame index
            title_ins_en_p.tStart = t  # local t and not account for scr refresh
            title_ins_en_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(title_ins_en_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'title_ins_en_p.started')
            # update status
            title_ins_en_p.status = STARTED
            title_ins_en_p.setAutoDraw(True)

        # if title_ins_en_p is active this frame...
        if title_ins_en_p.status == STARTED:
            # update params
            pass
        # Run 'Each Frame' code from code_26
        if ins_en_p.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 5)
            lsl_outlet.push_sample(['FAM_ENC_PRACTICE_INSTRUCT'])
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
            Instruct_en_p.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_en_p.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_en_p" ---
    for thisComponent in Instruct_en_p.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_en_p
    Instruct_en_p.tStop = globalClock.getTime(format='float')
    Instruct_en_p.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_en_p.stopped', Instruct_en_p.tStop)
    # check responses
    if key_resp_ins_en_p.keys in ['', [], None]:  # No response was made
        key_resp_ins_en_p.keys = None
    thisExp.addData('key_resp_ins_en_p.keys',key_resp_ins_en_p.keys)
    if key_resp_ins_en_p.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_en_p.rt', key_resp_ins_en_p.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_en_p" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(practice_dir, 'L_Encoding_practice_test.xlsx')
    else:
        conditionsFile = os.path.join(practice_dir, 'L_Encoding_practice.xlsx')
    trials_2 = data.TrialHandler2(
        name='trials_2',
        nReps=1.0,
        method='random',
        extraInfo=expInfo,
        originPath=-1,
        trialList=data.importConditions(conditionsFile),
        seed=None,
    )
    thisExp.addLoop(trials_2)  # add the loop to the experiment
    thisTrial_2 = trials_2.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial_2.rgb)
    if thisTrial_2 != None:
        for paramName in thisTrial_2:
            globals()[paramName] = thisTrial_2[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    for thisTrial_2 in trials_2:
        currentLoop = trials_2
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_2.rgb)
        if thisTrial_2 != None:
            for paramName in thisTrial_2:
                globals()[paramName] = thisTrial_2[paramName]

        # --- Prepare to start Routine "Encoding_p" ---
        # create an object to store info about Routine Encoding_p
        Encoding_p = data.Routine(
            name='Encoding_p',
            components=[fixation_en_p, word_en_p, sound_en_p, image_en_p],
        )
        Encoding_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat

        # words
        word_en_p.setText(word)

        # sounds
        soundfileName = thisTrial_2['soundfile']
        soundfilePath = findSoundPath(soundfile)
        _sound_duration_p = 1.0 if test else 6.0
        sound_en_p.setSound(soundfilePath, secs=_sound_duration_p, hamming=True)
        sound_en_p.setVolume(1.0, log=False)
        sound_en_p.seek(0)

        # images
        imagePath = findImagePath(images)
        image_en_p.setImage(imagePath)

        # store start times for Encoding_p
        Encoding_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Encoding_p.tStart = globalClock.getTime(format='float')
        Encoding_p.status = STARTED
        thisExp.addData('Encoding_p.started', Encoding_p.tStart)
        Encoding_p.maxDuration = None
        # keep track of which components have finished
        Encoding_pComponents = Encoding_p.components
        for thisComponent in Encoding_p.components:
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

        # --- Run Routine "Encoding_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials_2, data.TrialHandler2) and thisTrial_2.thisN != trials_2.thisTrial.thisN:
            continueRoutine = False
        Encoding_p.forceEnded = routineForceEnded = not continueRoutine
        _encoding_p_total_duration = 2.0 if test else 7.0
        _encoding_p_duration = 1.0 if test else 6.0
        while continueRoutine and routineTimer.getTime() < _encoding_p_total_duration:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *fixation_en_p* updates

            # if fixation_en_p is starting this frame...
            if fixation_en_p.status == NOT_STARTED and tThisFlip >= 0.00-frameTolerance:
                # keep track of start time/frame for later
                fixation_en_p.frameNStart = frameN  # exact frame index
                fixation_en_p.tStart = t  # local t and not account for scr refresh
                fixation_en_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(fixation_en_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'fixation_en_p.started')
                # update status
                fixation_en_p.status = STARTED
                fixation_en_p.setAutoDraw(True)

            # if fixation_en_p is active this frame...
            if fixation_en_p.status == STARTED:
                # update params
                pass

            # if fixation_en_p is stopping this frame...
            if fixation_en_p.status == STARTED:
                # is it time to stop? (based on local clock)
                if tThisFlip > 1.00-frameTolerance:
                    # keep track of stop time/frame for later
                    fixation_en_p.tStop = t  # not accounting for scr refresh
                    fixation_en_p.tStopRefresh = tThisFlipGlobal  # on global time
                    fixation_en_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_en_p.stopped')
                    # update status
                    fixation_en_p.status = FINISHED
                    fixation_en_p.setAutoDraw(False)

            # *image_en_p* updates

            # if image_en_p is starting this frame...
            if image_en_p.status == NOT_STARTED and fixation_en_p.status == FINISHED:
                # keep track of start time/frame for later
                image_en_p.frameNStart = frameN  # exact frame index
                image_en_p.tStart = t  # local t and not account for scr refresh
                image_en_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(image_en_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'image_en_p.started')
                # update status
                image_en_p.status = STARTED
                image_en_p.setAutoDraw(True)

            # if image_en_p is active this frame...
            if image_en_p.status == STARTED:
                # update params
                pass

            # if image_en_p is stopping this frame...
            if image_en_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > image_en_p.tStartRefresh + _encoding_p_duration-frameTolerance:
                    # keep track of stop time/frame for later
                    image_en_p.tStop = t  # not accounting for scr refresh
                    image_en_p.tStopRefresh = tThisFlipGlobal  # on global time
                    image_en_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_en_p.stopped')
                    # update status
                    image_en_p.status = FINISHED
                    image_en_p.setAutoDraw(False)

            # *word_en_p* updates

            # if word_en_p is starting this frame...
            if word_en_p.status == NOT_STARTED and image_en_p.status == STARTED:
                # keep track of start time/frame for later
                word_en_p.frameNStart = frameN  # exact frame index
                word_en_p.tStart = t  # local t and not account for scr refresh
                word_en_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(word_en_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'word_en_p.started')
                # update status
                word_en_p.status = STARTED
                word_en_p.setAutoDraw(True)

            # if word_en_p is active this frame...
            if word_en_p.status == STARTED:
                # update params
                pass

            # if word_en_p is stopping this frame...
            if word_en_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > word_en_p.tStartRefresh + _encoding_p_duration-frameTolerance:
                    # keep track of stop time/frame for later
                    word_en_p.tStop = t  # not accounting for scr refresh
                    word_en_p.tStopRefresh = tThisFlipGlobal  # on global time
                    word_en_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'word_en_p.stopped')
                    # update status
                    word_en_p.status = FINISHED
                    word_en_p.setAutoDraw(False)

            # *sound_en_p* updates

            # if sound_en_p is starting this frame...
            if sound_en_p.status == NOT_STARTED and image_en_p.status == STARTED:
                # keep track of start time/frame for later
                sound_en_p.frameNStart = frameN  # exact frame index
                sound_en_p.tStart = t  # local t and not account for scr refresh
                sound_en_p.tStartRefresh = tThisFlipGlobal  # on global time
                # add timestamp to datafile
                thisExp.addData('sound_en_p.started', tThisFlipGlobal)
                # update status
                sound_en_p.status = STARTED
                sound_en_p.play(when=win)  # sync with win flip

            # if sound_en_p is stopping this frame...
            if sound_en_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > sound_en_p.tStartRefresh + _encoding_p_duration-frameTolerance or sound_en_p.isFinished:
                    # keep track of stop time/frame for later
                    sound_en_p.tStop = t  # not accounting for scr refresh
                    sound_en_p.tStopRefresh = tThisFlipGlobal  # on global time
                    sound_en_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'sound_en_p.stopped')
                    # update status
                    sound_en_p.status = FINISHED
                    sound_en_p.stop()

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
                    playbackComponents=[sound_en_p]
                )
                # skip the frame we paused on
                continue

            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                Encoding_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Encoding_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break # at least one component has not yet finished
            if not continueRoutine:
                Encoding_p.forceEnded = True
                routineTimer.reset()
                break

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Encoding_p" ---
        for thisComponent in Encoding_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Encoding_p
        Encoding_p.tStop = globalClock.getTime(format='float')
        Encoding_p.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Encoding_p.stopped', Encoding_p.tStop)
        sound_en_p.pause()  # ensure sound has stopped at end of Routine
        _encoding_p_total_duration_final = 2.0 if test else 7.0
        if Encoding_p.maxDurationReached:
            routineTimer.addTime(-Encoding_p.maxDuration)
        elif Encoding_p.forceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-_encoding_p_total_duration_final)
    thisExp.nextEntry()

    # completed 1.0 repeats of 'trials_2'

    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    # --- Prepare to start Routine "Instruct_re_p" ---
    # create an object to store info about Routine Instruct_re_p
    Instruct_re_p = data.Routine(
        name='Instruct_re_p',
        components=[ins_re_p, key_resp_ins_re_p, title_re_p],
    )
    Instruct_re_p.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_re_p
    key_resp_ins_re_p.keys = []
    key_resp_ins_re_p.rt = []
    _key_resp_4_allKeys = []
    title_re_p.reset()
    # Run 'Begin Routine' code from code_27
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
    # store start times for Instruct_re_p
    Instruct_re_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_re_p.tStart = globalClock.getTime(format='float')
    Instruct_re_p.status = STARTED
    thisExp.addData('Instruct_re_p.started', Instruct_re_p.tStart)
    Instruct_re_p.maxDuration = None
    # keep track of which components have finished
    Instruct_re_pComponents = Instruct_re_p.components
    for thisComponent in Instruct_re_p.components:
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

    # --- Run Routine "Instruct_re_p" ---
    Instruct_re_p.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_re_p* updates

        # if ins_re_p is starting this frame...
        if ins_re_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_re_p.frameNStart = frameN  # exact frame index
            ins_re_p.tStart = t  # local t and not account for scr refresh
            ins_re_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_re_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_re_p.started')
            # update status
            ins_re_p.status = STARTED
            ins_re_p.setAutoDraw(True)

        # if ins_re_p is active this frame...
        if ins_re_p.status == STARTED:
            # update params
            pass

        # *key_resp_ins_re_p* updates
        waitOnFlip = False

        # if key_resp_ins_re_p is starting this frame...
        if key_resp_ins_re_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_re_p.frameNStart = frameN  # exact frame index
            key_resp_ins_re_p.tStart = t  # local t and not account for scr refresh
            key_resp_ins_re_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_re_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_re_p.started')
            # update status
            key_resp_ins_re_p.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_re_p.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_re_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_re_p.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_re_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_ins_re_p.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_ins_re_p.rt = _key_resp_4_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False

        # *title_re_p* updates

        # if title_re_p is starting this frame...
        if title_re_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            title_re_p.frameNStart = frameN  # exact frame index
            title_re_p.tStart = t  # local t and not account for scr refresh
            title_re_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(title_re_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'title_re_p.started')
            # update status
            title_re_p.status = STARTED
            title_re_p.setAutoDraw(True)

        # if title_re_p is active this frame...
        if title_re_p.status == STARTED:
            # update params
            pass
        # Run 'Each Frame' code from code_27
        if ins_re_p.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 6)
            lsl_outlet.push_sample(['FAM_RET_PRACTICE_INSTRUCT'])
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
            Instruct_re_p.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_re_p.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_re_p" ---
    for thisComponent in Instruct_re_p.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_re_p
    Instruct_re_p.tStop = globalClock.getTime(format='float')
    Instruct_re_p.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_re_p.stopped', Instruct_re_p.tStop)
    # check responses
    if key_resp_ins_re_p.keys in ['', [], None]:  # No response was made
        key_resp_ins_re_p.keys = None
    thisExp.addData('key_resp_ins_re_p.keys',key_resp_ins_re_p.keys)
    if key_resp_ins_re_p.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_re_p.rt', key_resp_ins_re_p.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_re_p" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(practice_dir, 'L_Encoding_old_new_practice_test.xlsx')
    else:
        conditionsFile = os.path.join(practice_dir, 'L_Encoding_old_new_practice.xlsx')
    trials_3 = data.TrialHandler2(
        name='trials_3',
        nReps=1.0,
        method='random',
        extraInfo=expInfo,
        originPath=-1,
        trialList=data.importConditions(conditionsFile),
        seed=None,
    )
    thisExp.addLoop(trials_3)  # add the loop to the experiment
    thisTrial_3 = trials_3.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial_3.rgb)
    if thisTrial_3 != None:
        for paramName in thisTrial_3:
            globals()[paramName] = thisTrial_3[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    # Flag to track if record description instruction has been shown
    instruct_record_shown = False

    for thisTrial_3 in trials_3:
        currentLoop = trials_3
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_3.rgb)
        if thisTrial_3 != None:
            for paramName in thisTrial_3:
                globals()[paramName] = thisTrial_3[paramName]

        # --- Prepare to start Routine "Retrieval_p" ---
        # create an object to store info about Routine Retrieval_p
        Retrieval_p = data.Routine(
            name='Retrieval_p',
            components=[fixation_re_p, word_re_p, sound_re_p, old_text_p, new_text_p, key_resp_on_p, timeout_text_on_p],
        )
        Retrieval_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        fixation_re_p.setOri(0.0)

        # words
        word_re_p.setText(word)

        # sounds
        soundfileName = thisTrial_2['soundfile']
        soundfilePath = findSoundPath(soundfile)
        sound_re_p.setSound(soundfilePath, secs=_sound_duration_p, hamming=True)
        sound_re_p.setVolume(1.0, log=False)
        sound_re_p.seek(0)

        old_text_p.setText(right_word)
        new_text_p.setText(left_word)
        # create starting attributes for key_resp_on_p
        key_resp_on_p.keys = []
        key_resp_on_p.rt = []
        _key_resp_5_allKeys = []
        # Timeout tracking for Retrieval_p (Old/New) - practice, no EEG triggers
        on_timed_out_p = False
        # store start times for Retrieval_p
        Retrieval_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Retrieval_p.tStart = globalClock.getTime(format='float')
        Retrieval_p.status = STARTED
        thisExp.addData('Retrieval_p.started', Retrieval_p.tStart)
        Retrieval_p.maxDuration = None
        # keep track of which components have finished
        Retrieval_pComponents = Retrieval_p.components
        for thisComponent in Retrieval_p.components:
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
        # Initialize timeout columns for Retrieval_p
        thisExp.addData('timeout_text_on_p.started', None)
        thisExp.addData('timeout_text_on_p.stopped', None)

        # --- Run Routine "Retrieval_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials_3, data.TrialHandler2) and thisTrial_3.thisN != trials_3.thisTrial.thisN:
            continueRoutine = False
        Retrieval_p.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *fixation_re_p* updates

            # if fixation_re_p is starting this frame...
            if fixation_re_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                fixation_re_p.frameNStart = frameN  # exact frame index
                fixation_re_p.tStart = t  # local t and not account for scr refresh
                fixation_re_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(fixation_re_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'fixation_re_p.started')
                # update status
                fixation_re_p.status = STARTED
                fixation_re_p.setAutoDraw(True)

            # if fixation_re_p is active this frame...
            if fixation_re_p.status == STARTED:
                # update params
                pass

            # if fixation_re_p is stopping this frame...
            if fixation_re_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > fixation_re_p.tStartRefresh + 1.00-frameTolerance:
                    # keep track of stop time/frame for later
                    fixation_re_p.tStop = t  # not accounting for scr refresh
                    fixation_re_p.tStopRefresh = tThisFlipGlobal  # on global time
                    fixation_re_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_re_p.stopped')
                    # update status
                    fixation_re_p.status = FINISHED
                    fixation_re_p.setAutoDraw(False)

            # *word_re_p* updates

            # if word_re_p is starting this frame...
            if word_re_p.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                # keep track of start time/frame for later
                word_re_p.frameNStart = frameN  # exact frame index
                word_re_p.tStart = t  # local t and not account for scr refresh
                word_re_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(word_re_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'word_re_p.started')
                # update status
                word_re_p.status = STARTED
                word_re_p.setAutoDraw(True)

            # if word_re_p is active this frame...
            if word_re_p.status == STARTED:
                # update params
                pass

            # *sound_re_p* updates

            # if sound_re_p is starting this frame...
            if sound_re_p.status == NOT_STARTED and t >= 1.0-frameTolerance:
                # keep track of start time/frame for later
                sound_re_p.frameNStart = frameN  # exact frame index
                sound_re_p.tStart = t  # local t and not account for scr refresh
                sound_re_p.tStartRefresh = tThisFlipGlobal  # on global time
                # add timestamp to datafile
                thisExp.addData('sound_re_p.started', t)
                # update status
                sound_re_p.status = STARTED
                sound_re_p.play()  # start the sound (it finishes automatically)

            # if sound_re_p is stopping this frame...
            if sound_re_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > sound_re_p.tStartRefresh + 4.0-frameTolerance or sound_re_p.isFinished:
                    # keep track of stop time/frame for later
                    sound_re_p.tStop = t  # not accounting for scr refresh
                    sound_re_p.tStopRefresh = tThisFlipGlobal  # on global time
                    sound_re_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.addData('sound_re_p.stopped', t)
                    # update status
                    sound_re_p.status = FINISHED
                    sound_re_p.stop()

            # *old_text_p* updates

            # if old_text_p is starting this frame...
            if old_text_p.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                # keep track of start time/frame for later
                old_text_p.frameNStart = frameN  # exact frame index
                old_text_p.tStart = t  # local t and not account for scr refresh
                old_text_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(old_text_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'old_text_p.started')
                # update status
                old_text_p.status = STARTED
                old_text_p.setAutoDraw(True)

            # if old_text_p is active this frame...
            if old_text_p.status == STARTED:
                # update params
                pass

            # *new_text_p* updates

            # if new_text_p is starting this frame...
            if new_text_p.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                # keep track of start time/frame for later
                new_text_p.frameNStart = frameN  # exact frame index
                new_text_p.tStart = t  # local t and not account for scr refresh
                new_text_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(new_text_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'new_text_p.started')
                # update status
                new_text_p.status = STARTED
                new_text_p.setAutoDraw(True)

            # if new_text_p is active this frame...
            if new_text_p.status == STARTED:
                # update params
                pass

            # *key_resp_on_p* updates
            waitOnFlip = False

            # if key_resp_on_p is starting this frame...
            if key_resp_on_p.status == NOT_STARTED and tThisFlip >= 1.00-frameTolerance:
                # keep track of start time/frame for later
                key_resp_on_p.frameNStart = frameN  # exact frame index
                key_resp_on_p.tStart = t  # local t and not account for scr refresh
                key_resp_on_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_on_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_on_p.started')
                # update status
                key_resp_on_p.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_on_p.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_on_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_on_p.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_on_p.getKeys(keyList=['right','left'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_5_allKeys.extend(theseKeys)
                if len(_key_resp_5_allKeys):
                    key_resp_on_p.keys = _key_resp_5_allKeys[-1].name  # just the last key pressed
                    key_resp_on_p.rt = _key_resp_5_allKeys[-1].rt
                    # was this correct?
                    if (key_resp_on_p.keys == str(position)) or (key_resp_on_p.keys == position):
                        key_resp_on_p.corr = 1
                    else:
                        key_resp_on_p.corr = 0
                    # a response ends the routine
                    continueRoutine = False

            # Run 'Each Frame' code for timeout handling
            # Timeout logic for Retrieval_p (Old/New) - 10 seconds from response start
            # Practice version - no EEG triggers
            if key_resp_on_p.status == STARTED:
                if not on_timed_out_p and tThisFlipGlobal > key_resp_on_p.tStartRefresh + 10.0 - frameTolerance:
                    on_timed_out_p = True
                    # Set response to "none"
                    key_resp_on_p.keys = "none"
                    key_resp_on_p.rt = None
                    key_resp_on_p.corr = None
                    # Hide all other components so timeout appears on clean screen
                    fixation_re_p.setAutoDraw(False)
                    word_re_p.setAutoDraw(False)
                    sound_re_p.pause()
                    old_text_p.setAutoDraw(False)
                    new_text_p.setAutoDraw(False)
                    # Mark components as FINISHED so the component loop doesn't reset continueRoutine
                    fixation_re_p.status = FINISHED
                    word_re_p.status = FINISHED
                    old_text_p.status = FINISHED
                    new_text_p.status = FINISHED
                    key_resp_on_p.status = FINISHED
                    # Show timeout ins_end_p
                    timeout_text_on_p.status = STARTED
                    timeout_text_on_p.setAutoDraw(True)
                    thisExp.timestampOnFlip(win, 'timeout_text_on_p.started')
                    # Clear keyboard buffer so we wait for a NEW space press
                    defaultKeyboard.getKeys(keyList=['space'])  # Use defaultKeyboard for consistent buffer

            # Check for space key after timeout to continue
            if timeout_text_on_p.status == STARTED:
                timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                if len(timeout_keys) > 0:
                    # Mark timeout ins_end_p as FINISHED so component loop doesn't reset continueRoutine
                    timeout_text_on_p.status = FINISHED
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
                    playbackComponents=[sound_re_p]
                )
                # skip the frame we paused on
                continue

            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                Retrieval_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Retrieval_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Retrieval_p" ---
        for thisComponent in Retrieval_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Retrieval_p
        Retrieval_p.tStop = globalClock.getTime(format='float')
        Retrieval_p.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Retrieval_p.stopped', Retrieval_p.tStop)
        # Handle timeout_text_on_p: add stopped timestamp if it was shown
        if on_timed_out_p:
            thisExp.timestampOnFlip(win, 'timeout_text_on_p.stopped')
        sound_re_p.pause()  # ensure sound has stopped at end of Routine
        # check responses
        if key_resp_on_p.keys in ['', [], None]:  # No response was made
            key_resp_on_p.keys = None
            # was no response the correct answer?!
            if str(position).lower() == 'none':
                key_resp_on_p.corr = 1;  # correct non-response
            else:
                key_resp_on_p.corr = 0;  # failed to respond (incorrectly)
        # store data for trials_3 (TrialHandler)
        trials_3.addData('key_resp_on_p.keys',key_resp_on_p.keys)
        trials_3.addData('key_resp_on_p.corr', key_resp_on_p.corr)
        if key_resp_on_p.keys != None:  # we had a response
            trials_3.addData('key_resp_on_p.rt', key_resp_on_p.rt)
        # the Routine "Retrieval_p" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        # --- Prepare to start Routine "Retrieval_2_p" ---
        # create an object to store info about Routine Retrieval_2_p
        Retrieval_2_p = data.Routine(
            name='Retrieval_2_p',
            components=[word_re_2_p, object_text_p, scene_text_p, key_resp_so_p, timeout_text_so_p],
        )
        Retrieval_2_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # Show Object/Scene selection only when "Old" was selected
        said_old_p = False
        if key_resp_on_p.keys == 'left' and left_word == 'Old':
            said_old_p = True
        elif key_resp_on_p.keys == 'right' and right_word == 'Old':
            said_old_p = True

        # Skip Retrieval_2_p if participant did NOT respond "Old"
        if not said_old_p:
            continueRoutine = False

        word_re_2_p.setText(word)
        object_text_p.setText('Object')
        scene_text_p.setText('Scene')
        # create starting attributes for key_resp_so_p
        key_resp_so_p.keys = []
        key_resp_so_p.rt = []
        _key_resp_6_allKeys = []
        # Timeout tracking for Retrieval_2_p (Scene/Object) - practice, no EEG triggers
        so_timed_out_p = False
        # store start times for Retrieval_2_p (only if routine runs)
        if said_old_p:
            Retrieval_2_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Retrieval_2_p.tStart = globalClock.getTime(format='float')
            Retrieval_2_p.status = STARTED
            thisExp.addData('Retrieval_2_p.started', Retrieval_2_p.tStart)
        else:
            # Add empty value for consistent columns when routine is skipped
            thisExp.addData('Retrieval_2_p.started', None)
        Retrieval_2_p.maxDuration = None
        # keep track of which components have finished
        Retrieval_2_pComponents = Retrieval_2_p.components
        for thisComponent in Retrieval_2_p.components:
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
        # Initialize timeout columns for Retrieval_2_p (only if routine runs)
        if said_old_p:
            thisExp.addData('timeout_text_so_p.started', None)
            thisExp.addData('timeout_text_so_p.stopped', None)

        # --- Run Routine "Retrieval_2_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials_3, data.TrialHandler2) and thisTrial_3.thisN != trials_3.thisTrial.thisN:
            continueRoutine = False
        Retrieval_2_p.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # Run 'Each Frame' code from code
            if key_resp_on_p.corr == 1 and old_new == 'New':
                continueRoutine = False

            # *word_re_2_p* updates

            # if word_re_2_p is starting this frame...
            if word_re_2_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                word_re_2_p.frameNStart = frameN  # exact frame index
                word_re_2_p.tStart = t  # local t and not account for scr refresh
                word_re_2_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(word_re_2_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'word_re_2_p.started')
                # update status
                word_re_2_p.status = STARTED
                word_re_2_p.setAutoDraw(True)

            # if word_re_2_p is active this frame...
            if word_re_2_p.status == STARTED:
                # update params
                pass

            # *object_text_p* updates

            # if object_text_p is starting this frame...
            if object_text_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                object_text_p.frameNStart = frameN  # exact frame index
                object_text_p.tStart = t  # local t and not account for scr refresh
                object_text_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(object_text_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'object_text_p.started')
                # update status
                object_text_p.status = STARTED
                object_text_p.setAutoDraw(True)

            # if object_text_p is active this frame...
            if object_text_p.status == STARTED:
                # update params
                pass

            # *scene_text_p* updates

            # if scene_text_p is starting this frame...
            if scene_text_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                scene_text_p.frameNStart = frameN  # exact frame index
                scene_text_p.tStart = t  # local t and not account for scr refresh
                scene_text_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(scene_text_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'scene_text_p.started')
                # update status
                scene_text_p.status = STARTED
                scene_text_p.setAutoDraw(True)

            # if scene_text_p is active this frame...
            if scene_text_p.status == STARTED:
                # update params
                pass

            # *key_resp_so_p* updates
            waitOnFlip = False

            # if key_resp_so_p is starting this frame...
            if key_resp_so_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_so_p.frameNStart = frameN  # exact frame index
                key_resp_so_p.tStart = t  # local t and not account for scr refresh
                key_resp_so_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_so_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_so_p.started')
                # update status
                key_resp_so_p.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_so_p.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_so_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_so_p.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_so_p.getKeys(keyList=['left','right'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_6_allKeys.extend(theseKeys)
                if len(_key_resp_6_allKeys):
                    key_resp_so_p.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                    key_resp_so_p.rt = _key_resp_6_allKeys[-1].rt
                    # was this correct?
                    if (key_resp_so_p.keys == str(corrImage)) or (key_resp_so_p.keys == corrImage):
                        key_resp_so_p.corr = 1
                    else:
                        key_resp_so_p.corr = 0
                    # a response ends the routine
                    continueRoutine = False

            # Run 'Each Frame' code for timeout handling
            # Timeout logic for Retrieval_2_p (Scene/Object) - 10 seconds from routine start
            # Practice version - no EEG triggers
            if said_old_p and key_resp_so_p.status == STARTED:
                if not so_timed_out_p and tThisFlipGlobal > key_resp_so_p.tStartRefresh + 10.0 - frameTolerance:
                    so_timed_out_p = True
                    # Set response to "none"
                    key_resp_so_p.keys = "none"
                    key_resp_so_p.rt = None
                    key_resp_so_p.corr = None
                    # Hide all other components so timeout appears on clean screen
                    word_re_2_p.setAutoDraw(False)
                    object_text_p.setAutoDraw(False)
                    scene_text_p.setAutoDraw(False)
                    # Mark components as FINISHED so the component loop doesn't reset continueRoutine
                    word_re_2_p.status = FINISHED
                    object_text_p.status = FINISHED
                    scene_text_p.status = FINISHED
                    key_resp_so_p.status = FINISHED
                    # Show timeout ins_end_p
                    timeout_text_so_p.status = STARTED
                    timeout_text_so_p.setAutoDraw(True)
                    thisExp.timestampOnFlip(win, 'timeout_text_so_p.started')
                    # Clear keyboard buffer so we wait for a NEW space press
                    defaultKeyboard.getKeys(keyList=['space'])

            # Check for space key after timeout to continue
            if said_old_p and timeout_text_so_p.status == STARTED:
                timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                if len(timeout_keys) > 0:
                    # Mark timeout ins_end_p as FINISHED so component loop doesn't reset continueRoutine
                    timeout_text_so_p.status = FINISHED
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
                Retrieval_2_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Retrieval_2_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Retrieval_2_p" ---
        for thisComponent in Retrieval_2_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Retrieval_2_p (only if routine ran)
        if said_old_p:
            Retrieval_2_p.tStop = globalClock.getTime(format='float')
            Retrieval_2_p.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Retrieval_2_p.stopped', Retrieval_2_p.tStop)
            # Handle timeout_text_so_p: add stopped timestamp if it was shown
            if so_timed_out_p:
                thisExp.timestampOnFlip(win, 'timeout_text_so_p.stopped')
        else:
            # Add empty value for consistent columns when routine is skipped
            thisExp.addData('Retrieval_2_p.stopped', None)
        # check responses
        if key_resp_so_p.keys in ['', [], None]:  # No response was made
            key_resp_so_p.keys = None
            # was no response the correct answer?!
            if str(corrImage).lower() == 'none':
                key_resp_so_p.corr = 1;  # correct non-response
            else:
                key_resp_so_p.corr = 0;  # failed to respond (incorrectly)
        # store data for trials_3 (TrialHandler)
        trials_3.addData('key_resp_so_p.keys',key_resp_so_p.keys)
        trials_3.addData('key_resp_so_p.corr', key_resp_so_p.corr)
        if key_resp_so_p.keys != None:  # we had a response
            trials_3.addData('key_resp_so_p.rt', key_resp_so_p.rt)
        # the Routine "Retrieval_2_p" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        # --- Prepare to start Routine "Confidence_p" ---
        # create an object to store info about Routine Confidence_p
        Confidence_p = data.Routine(
            name='Confidence_p',
            components=[slider_p, text_slider_p, key_resp_slider_p, timeout_text_slider_p],
        )
        Confidence_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # Only show Confidence if participant responded "Old" AND did NOT timeout on Retrieval_2_p
        said_old_p = False
        if key_resp_on_p.keys == 'left' and left_word == 'Old':
            said_old_p = True
        elif key_resp_on_p.keys == 'right' and right_word == 'Old':
            said_old_p = True

        # Skip Confidence_p if participant did NOT respond "Old" OR if Retrieval_2_p timed out
        so_timed_out = (key_resp_so_p.keys == "none")
        if not said_old_p or so_timed_out:
            continueRoutine = False
            # Add empty column values when routine is skipped
            thisExp.addData('timeout_text_slider_p.started', None)
            thisExp.addData('timeout_text_slider_p.stopped', None)

        # Run 'Begin Routine' code from code_2
        slider_response = 0
        slider_response_rt = None

        slider_p.reset()
        event.clearEvents(eventType='keyboard')  # Clear buffered keys from previous routine
        text_slider_p.setText("How confident are you with your answer? Use the number keys to select from 1-5 (1 = least confident, 5 = most confident). \n\n Press 'space' to confirm or another number key if you want to change your selection. ")
        # create starting attributes for key_resp_slider_p
        key_resp_slider_p.keys = []
        key_resp_slider_p.rt = []
        _key_resp_slider_p_allKeys = []
        # Timeout tracking for Confidence_p - practice, no EEG triggers
        conf_timed_out_p = False
        # store start times for Confidence_p
        Confidence_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Confidence_p.tStart = globalClock.getTime(format='float')
        Confidence_p.status = STARTED
        thisExp.addData('Confidence_p.started', Confidence_p.tStart)
        # Initialize timeout columns for Confidence_p (only if routine runs)
        if said_old_p:
            thisExp.addData('timeout_text_slider_p.started', None)
            thisExp.addData('timeout_text_slider_p.stopped', None)
        Confidence_p.maxDuration = None
        # keep track of which components have finished
        Confidence_pComponents = Confidence_p.components
        for thisComponent in Confidence_p.components:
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

        # --- Run Routine "Confidence_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials_3, data.TrialHandler2) and thisTrial_3.thisN != trials_3.thisTrial.thisN:
            continueRoutine = False
        Confidence_p.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            # Run 'Each Frame' code from code_2
            if key_resp_on_p.corr == 1 and old_new == 'New':
                continueRoutine = False

            # Only process slider_p keys if timeout hasn't triggered
            # (otherwise event.getKeys would consume space and break timeout continuation)
            if not conf_timed_out_p:
                keys= event.getKeys ()
                if len(keys):
                    if '1' in keys or 'num_1' in keys:
                        slider_p.markerPos= 1
                        slider_response = slider_p.getMarkerPos()
                        if slider_response_rt is None:
                            slider_response_rt = t
                    elif '2' in keys or 'num_2' in keys:
                        slider_p.markerPos= 2
                        slider_response = slider_p.getMarkerPos()
                        if slider_response_rt is None:
                            slider_response_rt = t
                    elif '3' in keys or 'num_3' in keys:
                        slider_p.markerPos= 3
                        slider_response = slider_p.getMarkerPos()
                        if slider_response_rt is None:
                            slider_response_rt = t
                    elif '4' in keys or 'num_4' in keys:
                        slider_p.markerPos= 4
                        slider_response = slider_p.getMarkerPos()
                        if slider_response_rt is None:
                            slider_response_rt = t
                    elif '5' in keys or 'num_5' in keys:
                        slider_p.markerPos= 5
                        slider_response = slider_p.getMarkerPos()
                        if slider_response_rt is None:
                            slider_response_rt = t

            # *slider_p* updates

            # if slider_p is starting this frame...
            if slider_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                slider_p.frameNStart = frameN  # exact frame index
                slider_p.tStart = t  # local t and not account for scr refresh
                slider_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(slider_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'slider_p.started')
                # update status
                slider_p.status = STARTED
                slider_p.setAutoDraw(True)

            # if slider_p is active this frame...
            if slider_p.status == STARTED:
                # update params
                pass

            # *text_slider_p* updates

            # if text_slider_p is starting this frame...
            if text_slider_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_slider_p.frameNStart = frameN  # exact frame index
                text_slider_p.tStart = t  # local t and not account for scr refresh
                text_slider_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_slider_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_slider_p.started')
                # update status
                text_slider_p.status = STARTED
                text_slider_p.setAutoDraw(True)

            # if text_slider_p is active this frame...
            if text_slider_p.status == STARTED:
                # update params
                pass

            # *key_resp_slider_p* updates
            waitOnFlip = False

            # if key_resp_slider_p is starting this frame...
            if key_resp_slider_p.status == NOT_STARTED and slider_p.getMarkerPos():
                # keep track of start time/frame for later
                key_resp_slider_p.frameNStart = frameN  # exact frame index
                key_resp_slider_p.tStart = t  # local t and not account for scr refresh
                key_resp_slider_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_slider_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_slider_p.started')
                # update status
                key_resp_slider_p.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_slider_p.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_slider_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_slider_p.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_slider_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_slider_p_allKeys.extend(theseKeys)
                if len(_key_resp_slider_p_allKeys):
                    key_resp_slider_p.keys = _key_resp_slider_p_allKeys[-1].name  # just the last key pressed
                    key_resp_slider_p.rt = _key_resp_slider_p_allKeys[-1].rt
                    # a response ends the routine
                    continueRoutine = False

            # Run 'Each Frame' code for timeout handling
            # Timeout logic for Confidence_p - 10 seconds from routine start
            # Practice version - no EEG triggers
            if said_old_p and slider_p.status == STARTED:
                if not conf_timed_out_p and tThisFlipGlobal > slider_p.tStartRefresh + 10.0 - frameTolerance:
                    conf_timed_out_p = True
                    # Set response to "none"
                    slider_response = "none"
                    slider_response_rt = None
                    key_resp_slider_p.keys = "none"
                    key_resp_slider_p.rt = None
                    # Hide all other components so timeout appears on clean screen
                    text_slider_p.setAutoDraw(False)
                    slider_p.setAutoDraw(False)
                    # Mark components as FINISHED so the component loop doesn't reset continueRoutine
                    slider_p.status = FINISHED
                    text_slider_p.status = FINISHED
                    key_resp_slider_p.status = FINISHED
                    # Show timeout ins_end_p
                    timeout_text_slider_p.status = STARTED
                    timeout_text_slider_p.setAutoDraw(True)
                    thisExp.timestampOnFlip(win, 'timeout_text_slider_p.started')
                    # Clear keyboard buffer so we wait for a NEW space press
                    defaultKeyboard.getKeys(keyList=['space'])

            # Check for space key after timeout to continue
            if said_old_p and timeout_text_slider_p.status == STARTED:
                timeout_keys = defaultKeyboard.getKeys(keyList=['space'])
                if len(timeout_keys) > 0:
                    # Mark timeout ins_end_p as FINISHED so component loop doesn't reset continueRoutine
                    timeout_text_slider_p.status = FINISHED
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
                Confidence_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Confidence_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Confidence_p" ---
        for thisComponent in Confidence_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Confidence_p
        Confidence_p.tStop = globalClock.getTime(format='float')
        Confidence_p.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Confidence_p.stopped', Confidence_p.tStop)
        # Handle timeout_text_slider_p: add stopped timestamp if it was shown
        if said_old_p and conf_timed_out_p:
            thisExp.timestampOnFlip(win, 'timeout_text_slider_p.stopped')
        trials_3.addData('slider_p.response', slider_p.getRating())
        trials_3.addData('slider_p.rt', slider_p.getRT())
        trials_3.addData('slider_response', slider_response)
        trials_3.addData('slider_response.rt', slider_response_rt)
        # check responses
        if key_resp_slider_p.keys in ['', [], None]:  # No response was made
            key_resp_slider_p.keys = None
        trials_3.addData('key_resp_slider_p.keys',key_resp_slider_p.keys)
        if key_resp_slider_p.keys != None:  # we had a response
            trials_3.addData('key_resp_slider_p.rt', key_resp_slider_p.rt)
        # the Routine "Confidence_p" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        # --- Prepare to start Routine "Instruct_record_p" ---
        # Show instruction once before first Record_p
        # create an object to store info about Routine Instruct_record_p
        Instruct_record_p = data.Routine(
            name='Instruct_record_p',
            components=[ins_record_p, key_resp_ins_record_p, title_ins_record_p],
        )
        Instruct_record_p.status = NOT_STARTED
        continueRoutine = True
        # Only show if participant said "Old", did NOT timeout on Retrieval_2_p, and instruction hasn't been shown yet
        # Note: so_timed_out is set after Retrieval_2_p ends (checks key_resp_so_p.keys == "none")
        so_timed_out = (key_resp_so_p.keys == "none")
        if said_old_p and not so_timed_out and not instruct_record_shown:
            # update component parameters for each repeat
            # create starting attributes for key_resp_ins_record_p
            key_resp_ins_record_p.keys = []
            key_resp_ins_record_p.rt = []
            _key_resp_ins_record_p_allKeys = []
            title_ins_record_p.reset()
            # store start times for Instruct_record_p
            Instruct_record_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Instruct_record_p.tStart = globalClock.getTime(format='float')
            Instruct_record_p.status = STARTED
            thisExp.addData('Instruct_record_p.started', Instruct_record_p.tStart)
            Instruct_record_p.maxDuration = None
            # keep track of which components have finished
            Instruct_record_pComponents = Instruct_record_p.components
            for thisComponent in Instruct_record_p.components:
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

            # --- Run Routine "Instruct_record_p" ---
            Instruct_record_p.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame

                # *ins_record_p* updates

                # if ins_record_p is starting this frame...
                if ins_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    ins_record_p.frameNStart = frameN  # exact frame index
                    ins_record_p.tStart = t  # local t and not account for scr refresh
                    ins_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(ins_record_p, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'ins_record_p.started')
                    # update status
                    ins_record_p.status = STARTED
                    ins_record_p.setAutoDraw(True)

                # if ins_record_p is active this frame...
                if ins_record_p.status == STARTED:
                    # update params
                    pass

                # *key_resp_ins_record_p* updates
                waitOnFlip = False

                # if key_resp_ins_record_p is starting this frame...
                if key_resp_ins_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_ins_record_p.frameNStart = frameN  # exact frame index
                    key_resp_ins_record_p.tStart = t  # local t and not account for scr refresh
                    key_resp_ins_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_ins_record_p, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_ins_record_p.started')
                    # update status
                    key_resp_ins_record_p.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_ins_record_p.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_ins_record_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_ins_record_p.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_ins_record_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                    _key_resp_ins_record_p_allKeys.extend(theseKeys)
                    if len(_key_resp_ins_record_p_allKeys):
                        key_resp_ins_record_p.keys = _key_resp_ins_record_p_allKeys[-1].name  # just the last key pressed
                        key_resp_ins_record_p.rt = _key_resp_ins_record_p_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False

                # *title_ins_record_p* updates

                # if title_ins_record_p is starting this frame...
                if title_ins_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    title_ins_record_p.frameNStart = frameN  # exact frame index
                    title_ins_record_p.tStart = t  # local t and not account for scr refresh
                    title_ins_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(title_ins_record_p, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'title_ins_record_p.started')
                    # update status
                    title_ins_record_p.status = STARTED
                    title_ins_record_p.setAutoDraw(True)

                # if title_ins_record_p is active this frame...
                if title_ins_record_p.status == STARTED:
                    # update params
                    pass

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
                    Instruct_record_p.forceEnded = routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in Instruct_record_p.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished

                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()

            # --- Ending Routine "Instruct_record_p" ---
            for thisComponent in Instruct_record_p.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Instruct_record_p
            Instruct_record_p.tStop = globalClock.getTime(format='float')
            Instruct_record_p.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Instruct_record_p.stopped', Instruct_record_p.tStop)
            # check responses
            if key_resp_ins_record_p.keys in ['', [], None]:  # No response was made
                key_resp_ins_record_p.keys = None
            thisExp.addData('key_resp_ins_record_p.keys',key_resp_ins_record_p.keys)
            if key_resp_ins_record_p.keys != None:  # we had a response
                thisExp.addData('key_resp_ins_record_p.rt', key_resp_ins_record_p.rt)
            thisExp.nextEntry()
            # the Routine "Instruct_record_p" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            # Mark instruction as shown
            instruct_record_shown = True

        # --- Prepare to start Routine "Record_p" ---
        # create an object to store info about Routine Record_p
        Record_p = data.Routine(
            name='Record_p',
            components=[title_record_p, text_record_p, desc_mic_p, key_resp_ins_record_p, timeout_text_record_p],
        )
        Record_p.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # Determine whether participant selected "Old"
        said_old_p = False
        if key_resp_on_p.keys == 'right' and right_word == 'Old':
            said_old_p = True
        elif key_resp_on_p.keys == 'left' and left_word == 'Old':
            said_old_p = True

        # Only show Record_p if participant responded "Old" AND did NOT timeout on Retrieval_2_p
        so_timed_out = (key_resp_so_p.keys == "none")
        if not said_old_p or so_timed_out:
            continueRoutine = False
            # Add empty column values when routine is skipped
            thisExp.addData('title_record_p.started', None)
            thisExp.addData('title_record_p.stopped', None)
            thisExp.addData('text_record_p.started', None)
            thisExp.addData('text_record_p.stopped', None)
            thisExp.addData('desc_mic_p.started', None)
            thisExp.addData('desc_mic_p.stopped', None)
            thisExp.addData('key_resp_ins_record_p.started', None)
            thisExp.addData('key_resp_ins_record_p.stopped', None)
            thisExp.addData('timeout_text_record_p.started', None)
            thisExp.addData('timeout_text_record_p.stopped', None)

        # Initialize recording filename placeholder
        desc_recording_file_p = ''
        desc_transcription_p = ''
        desc_mic_result = None  # Will store stop() return value on Linux

        # create starting attributes for key_resp_ins_record_p
        key_resp_ins_record_p.keys = []
        key_resp_ins_record_p.rt = []
        _key_resp_ins_record_p_allKeys = []

        # store start times for Record_p
        Record_p.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Record_p.tStart = globalClock.getTime(format='float')
        Record_p.status = STARTED
        thisExp.addData('Record_p.started', Record_p.tStart)
        Record_p.maxDuration = None
        # keep track of which components have finished
        Record_pComponents = Record_p.components
        for thisComponent in Record_p.components:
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

        # --- Run Routine "Record_p" ---
        # if trial has changed, end Routine now
        if isinstance(trials_3, data.TrialHandler2) and thisTrial_3.thisN != trials_3.thisTrial.thisN:
            continueRoutine = False
        Record_p.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *title_record_p* updates

            # if title_record_p is starting this frame...
            if title_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                title_record_p.frameNStart = frameN  # exact frame index
                title_record_p.tStart = t  # local t and not account for scr refresh
                title_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(title_record_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'title_record_p.started')
                # update status
                title_record_p.status = STARTED
                title_record_p.setAutoDraw(True)

            # if title_record_p is active this frame...
            if title_record_p.status == STARTED:
                # update params
                pass

            # if title_record_p is stopping this frame...
            if title_record_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > title_record_p.tStartRefresh + 10.0-frameTolerance:
                    # keep track of stop time/frame for later
                    title_record_p.tStop = t  # not accounting for scr refresh
                    title_record_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'title_record_p.stopped')
                    # update status
                    title_record_p.status = FINISHED
                    title_record_p.setAutoDraw(False)

            # *text_record_p* updates

            # if text_record_p is starting this frame...
            if text_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_record_p.frameNStart = frameN  # exact frame index
                text_record_p.tStart = t  # local t and not account for scr refresh
                text_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_record_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_record_p.started')
                # update status
                text_record_p.status = STARTED
                text_record_p.setAutoDraw(True)

            # if text_record_p is active this frame...
            if text_record_p.status == STARTED:
                # update params
                pass

            # if text_record_p is stopping this frame...
            if text_record_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > text_record_p.tStartRefresh + 10.0-frameTolerance:
                    # keep track of stop time/frame for later
                    text_record_p.tStop = t  # not accounting for scr refresh
                    text_record_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_record_p.stopped')
                    # update status
                    text_record_p.status = FINISHED
                    text_record_p.setAutoDraw(False)

            # *timeout_text_record_p* updates (shown after 10s timeout)
            # if timeout_text_record_p is starting this frame...
            if timeout_text_record_p.status == NOT_STARTED and text_record_p.status == FINISHED:
                # keep track of start time/frame for later
                timeout_text_record_p.frameNStart = frameN  # exact frame index
                timeout_text_record_p.tStart = t  # local t and not account for scr refresh
                timeout_text_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(timeout_text_record_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'timeout_text_record_p.started')
                # update status
                timeout_text_record_p.status = STARTED
                timeout_text_record_p.setAutoDraw(True)

            # *desc_mic_p* updates

            # if desc_mic_p is starting this frame...
            if desc_mic_p.status == NOT_STARTED and t >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                desc_mic_p.frameNStart = frameN  # exact frame index
                desc_mic_p.tStart = t  # local t and not account for scr refresh
                desc_mic_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(desc_mic_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.addData('desc_mic_p.started', t)
                # update status
                desc_mic_p.status = STARTED
                # start recording with desc_mic_p
                desc_mic_p.start()

            # if desc_mic_p is active this frame...
            if desc_mic_p.status == STARTED:
                # update params
                pass
                # update recorded clip for desc_mic_p
                desc_mic_p.poll()

            # if desc_mic_p is stopping this frame...
            if desc_mic_p.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > desc_mic_p.tStartRefresh + 10.0-frameTolerance:
                    # keep track of stop time/frame for later
                    desc_mic_p.tStop = t  # not accounting for scr refresh
                    desc_mic_p.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.addData('desc_mic_p.stopped', t)
                    # update status
                    desc_mic_p.status = FINISHED
                    # stop recording with desc_mic_p
                    # On Linux, stop() returns (timestamp, ...) tuple, audio NOT in clips
                    if sys.platform == 'linux':
                        result = desc_mic_p.stop()
                        desc_mic_result = result
                    else:
                        desc_mic_p.stop()

            # *key_resp_ins_record_p* updates
            waitOnFlip = False

            # if key_resp_ins_record_p is starting this frame...
            if key_resp_ins_record_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_ins_record_p.frameNStart = frameN  # exact frame index
                key_resp_ins_record_p.tStart = t  # local t and not account for scr refresh
                key_resp_ins_record_p.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_ins_record_p, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp_ins_record_p.started')
                # update status
                key_resp_ins_record_p.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_ins_record_p.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_ins_record_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_ins_record_p.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_ins_record_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_ins_record_p_allKeys.extend(theseKeys)
                if len(_key_resp_ins_record_p_allKeys):
                    key_resp_ins_record_p.keys = _key_resp_ins_record_p_allKeys[-1].name  # just the last key pressed
                    key_resp_ins_record_p.rt = _key_resp_ins_record_p_allKeys[-1].rt
                    # a response ends the routine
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
                Record_p.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Record_p.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Record_p" ---
        for thisComponent in Record_p.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Record_p
        Record_p.tStop = globalClock.getTime(format='float')
        Record_p.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Record_p.stopped', Record_p.tStop)

        # Record stop times for components that started but didn't finish naturally
        # (i.e., routine ended early via space press)
        # Use timestampOnFlip for proper timing alignment with started timestamps
        if title_record_p.status == STARTED:
            thisExp.timestampOnFlip(win, 'title_record_p.stopped')
        if text_record_p.status == STARTED:
            thisExp.timestampOnFlip(win, 'text_record_p.stopped')
        if desc_mic_p.status == STARTED:
            thisExp.addData('desc_mic_p.stopped', Record_p.tStop)
        if key_resp_ins_record_p.status == STARTED:
            thisExp.timestampOnFlip(win, 'key_resp_ins_record_p.stopped')
        # Add timeout_text_record_p columns: stopped timestamp if shown, None values if not shown
        if timeout_text_record_p.status == STARTED:
            # timeout_text_record_p was shown (participant timed out)
            # Use timestampOnFlip for proper timing alignment with started
            thisExp.timestampOnFlip(win, 'timeout_text_record_p.stopped')
        elif timeout_text_record_p.status == NOT_STARTED:
            # timeout_text_record_p was never shown (participant pressed space before timeout)
            thisExp.addData('timeout_text_record_p.started', None)
            thisExp.addData('timeout_text_record_p.stopped', None)

        # Save the recording
        desc_mic_result = None
        if desc_mic_p.status == STARTED:
            desc_mic_result = desc_mic_p.stop()
        desc_filepath = ''
        descClip = None

        if said_old_p and Record_p.status == STARTED:
            # BIDS-compliant filename: sub-{subject}_task-wi_{session}_{time}_{phase}_{word}.wav
            desc_filename = f"sub-{expInfo['participant']}_task-wi_{session}_{time}_familiarisation_{word}.wav"
            desc_filepath = os.path.join(descRecFolder, desc_filename)
            
            # On Linux, audio is in the 'recording' list; on Mac/Windows, use bank()
            if sys.platform == 'linux':
                pass  # Audio extracted from recording list below
            else:
                result = desc_mic_p.bank(
                    tag=desc_filename.replace('.wav', ''),
                    transcribe='None',
                    config=None
                )
                if isinstance(result, tuple):
                    descClip = result[0]
                else:
                    descClip = result
            desc_recording_file_p = os.path.join(f'sub-{subject}', session, 'beh', 'audio', desc_filename)
        else:
            desc_recording_file_p = ''
            desc_transcription_p = ''

        # Save audio file
        if desc_filepath:
            if sys.platform == 'linux':
                # Linux/PTB: concatenate all clips from recording list
                audio_data = None
                sample_rate = 48000
                
                if hasattr(desc_mic_p, 'recording') and len(desc_mic_p.recording) > 0:
                    all_audio = []
                    for clip in desc_mic_p.recording:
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
        trials_3.addData('description_recording_file', desc_recording_file_p)
        trials_3.addData('description_transcription', desc_transcription_p)

        # the Routine "Record_p" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()

        thisExp.nextEntry()
    # completed 1.0 repeats of 'trials_3'

    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    # --- Prepare to start Routine "Instruct_end_practice" ---
    # create an object to store info about Routine Instruct_end_practice
    Instruct_end_practice = data.Routine(
        name='Instruct_end_practice',
        components=[ins_end_p, key_response_ins_end_p],
    )
    Instruct_end_practice.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_response_ins_end_p
    key_response_ins_end_p.keys = []
    key_response_ins_end_p.rt = []
    _key_response_ins_end_p_allKeys = []
    # store start times for Instruct_end_practice
    Instruct_end_practice.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_end_practice.tStart = globalClock.getTime(format='float')
    Instruct_end_practice.status = STARTED
    thisExp.addData('Instruct_end_practice.started', Instruct_end_practice.tStart)
    Instruct_end_practice.maxDuration = None
    # keep track of which components have finished
    Instruct_end_practiceComponents = Instruct_end_practice.components
    for thisComponent in Instruct_end_practice.components:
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

    # --- Run Routine "Instruct_end_practice" ---
    Instruct_end_practice.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_end_p* updates

        # if ins_end_p is starting this frame...
        if ins_end_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_end_p.frameNStart = frameN  # exact frame index
            ins_end_p.tStart = t  # local t and not account for scr refresh
            ins_end_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_end_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_end_p.started')
            # update status
            ins_end_p.status = STARTED
            ins_end_p.setAutoDraw(True)

        # if ins_end_p is active this frame...
        if ins_end_p.status == STARTED:
            # update params
            pass

        # *key_response_ins_end_p* updates
        waitOnFlip = False

        # if key_response_ins_end_p is starting this frame...
        if key_response_ins_end_p.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_response_ins_end_p.frameNStart = frameN  # exact frame index
            key_response_ins_end_p.tStart = t  # local t and not account for scr refresh
            key_response_ins_end_p.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_response_ins_end_p, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_response_ins_end_p.started')
            # update status
            key_response_ins_end_p.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_response_ins_end_p.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_response_ins_end_p.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_response_ins_end_p.status == STARTED and not waitOnFlip:
            theseKeys = key_response_ins_end_p.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_response_ins_end_p_allKeys.extend(theseKeys)
            if len(_key_response_ins_end_p_allKeys):
                key_response_ins_end_p.keys = _key_response_ins_end_p_allKeys[-1].name  # just the last key pressed
                key_response_ins_end_p.rt = _key_response_ins_end_p_allKeys[-1].rt
                # a response ends the routine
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
            Instruct_end_practice.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_end_practice.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_end_practice" ---
    for thisComponent in Instruct_end_practice.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_end_practice
    Instruct_end_practice.tStop = globalClock.getTime(format='float')
    Instruct_end_practice.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_end_practice.stopped', Instruct_end_practice.tStop)
    # check responses
    if key_response_ins_end_p.keys in ['', [], None]:  # No response was made
        key_response_ins_end_p.keys = None
    thisExp.addData('key_response_ins_end_p.keys',key_response_ins_end_p.keys)
    if key_response_ins_end_p.keys != None:  # we had a response
        thisExp.addData('key_response_ins_end_p.rt', key_response_ins_end_p.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_end_practice" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # --- Prepare to start Routine "Instruct_famil" ---
    # create an object to store info about Routine Instruct_famil
    Instruct_famil = data.Routine(
        name='Instruct_famil',
        components=[ins_famil, key_resp_ins_famil, title_ins_famil],
    )
    Instruct_famil.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_ins_famil
    key_resp_ins_famil.keys = []
    key_resp_ins_famil.rt = []
    _key_resp_7_allKeys = []
    title_ins_famil.reset()
    # Run 'Begin Routine' code from code_28
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_inst_started = False
    stimulus_pulse_inst_ended = False
    # store start times for Instruct_famil
    Instruct_famil.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_famil.tStart = globalClock.getTime(format='float')
    Instruct_famil.status = STARTED
    thisExp.addData('Instruct_famil.started', Instruct_famil.tStart)
    Instruct_famil.maxDuration = None
    # keep track of which components have finished
    Instruct_familComponents = Instruct_famil.components
    for thisComponent in Instruct_famil.components:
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

    # --- Run Routine "Instruct_famil" ---
    Instruct_famil.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *ins_famil* updates

        # if ins_famil is starting this frame...
        if ins_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            ins_famil.frameNStart = frameN  # exact frame index
            ins_famil.tStart = t  # local t and not account for scr refresh
            ins_famil.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ins_famil, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ins_famil.started')
            # update status
            ins_famil.status = STARTED
            ins_famil.setAutoDraw(True)

        # if ins_famil is active this frame...
        if ins_famil.status == STARTED:
            # update params
            pass

        # *key_resp_ins_famil* updates
        waitOnFlip = False

        # if key_resp_ins_famil is starting this frame...
        if key_resp_ins_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_ins_famil.frameNStart = frameN  # exact frame index
            key_resp_ins_famil.tStart = t  # local t and not account for scr refresh
            key_resp_ins_famil.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_ins_famil, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_ins_famil.started')
            # update status
            key_resp_ins_famil.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_ins_famil.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_ins_famil.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_ins_famil.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_ins_famil.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_7_allKeys.extend(theseKeys)
            if len(_key_resp_7_allKeys):
                key_resp_ins_famil.keys = _key_resp_7_allKeys[-1].name  # just the last key pressed
                key_resp_ins_famil.rt = _key_resp_7_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False

        # *title_ins_famil* updates

        # if title_ins_famil is starting this frame...
        if title_ins_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            title_ins_famil.frameNStart = frameN  # exact frame index
            title_ins_famil.tStart = t  # local t and not account for scr refresh
            title_ins_famil.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(title_ins_famil, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'title_ins_famil.started')
            # update status
            title_ins_famil.status = STARTED
            title_ins_famil.setAutoDraw(True)

        # if title_ins_famil is active this frame...
        if title_ins_famil.status == STARTED:
            # update params
            pass
        # Run 'Each Frame' code from code_28
        if ins_famil.status == STARTED and not stimulus_pulse_inst_started:
            win.callOnFlip(send_trigger, 7)
            lsl_outlet.push_sample(['FAM_FAM_INSTRUCT'])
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
            Instruct_famil.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_famil.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_famil" ---
    for thisComponent in Instruct_famil.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_famil
    Instruct_famil.tStop = globalClock.getTime(format='float')
    Instruct_famil.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_famil.stopped', Instruct_famil.tStop)
    # check responses
    if key_resp_ins_famil.keys in ['', [], None]:  # No response was made
        key_resp_ins_famil.keys = None
    thisExp.addData('key_resp_ins_famil.keys',key_resp_ins_famil.keys)
    if key_resp_ins_famil.keys != None:  # we had a response
        thisExp.addData('key_resp_ins_famil.rt', key_resp_ins_famil.rt)
    thisExp.nextEntry()
    # the Routine "Instruct_famil" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # set up handler to look after randomisation of conditions etc
    if test:
        conditionsFile = os.path.join(session_design_dir, f'L_S{session_num}_Familiarisation_all_test.xlsx')
    else:
        conditionsFile = os.path.join(session_design_dir, f'L_S{session_num}_Familiarisation_all.xlsx')
    trials_4 = data.TrialHandler2(
        name='trials_4',
        nReps=1.0,
        method='random',
        extraInfo=expInfo,
        originPath=-1,
        trialList=data.importConditions(conditionsFile),
        seed=None,
    )
    thisExp.addLoop(trials_4)  # add the loop to the experiment
    thisTrial_4 = trials_4.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial_4.rgb)
    if thisTrial_4 != None:
        for paramName in thisTrial_4:
            globals()[paramName] = thisTrial_4[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    for thisTrial_4 in trials_4:
        currentLoop = trials_4
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrial_4.rgb)
        if thisTrial_4 != None:
            for paramName in thisTrial_4:
                globals()[paramName] = thisTrial_4[paramName]

        # --- Prepare to start Routine "Familiarisation" ---
        # create an object to store info about Routine Familiarisation
        Familiarisation = data.Routine(
            name='Familiarisation',
            components=[fixation_famil, image_famil, desc_famil],
        )
        Familiarisation.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        fixation_famil.setOri(0.0)

        # images
        imagePath = findImagePath(images)
        image_famil.setImage(imagePath)

        # description ins_end_p from spreadsheet
        if 'description' in thisTrial_4 and thisTrial_4['description']:
            desc_famil.setText(thisTrial_4['description'])
        else:
            desc_famil.setText('')
        # Run 'Begin Routine' code from code_13
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_cross_started = False
        stimulus_pulse_cross_ended = False
        # Run 'Begin Routine' code from code_14
        #Mark the stimulus onset triggers as "not sent"
        #at the start of the trial
        stimulus_pulse_famil_started = False
        stimulus_pulse_famil_ended = False
        # store start times for Familiarisation
        Familiarisation.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Familiarisation.tStart = globalClock.getTime(format='float')
        Familiarisation.status = STARTED
        thisExp.addData('Familiarisation.started', Familiarisation.tStart)
        Familiarisation.maxDuration = None
        # keep track of which components have finished
        FamiliarisationComponents = Familiarisation.components
        for thisComponent in Familiarisation.components:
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

        # --- Run Routine "Familiarisation" ---
        # if trial has changed, end Routine now
        if isinstance(trials_4, data.TrialHandler2) and thisTrial_4.thisN != trials_4.thisTrial.thisN:
            continueRoutine = False
        Familiarisation.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame

            # *fixation_famil* updates

            # if fixation_famil is starting this frame...
            if fixation_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                fixation_famil.frameNStart = frameN  # exact frame index
                fixation_famil.tStart = t  # local t and not account for scr refresh
                fixation_famil.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(fixation_famil, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'fixation_famil.started')
                # update status
                fixation_famil.status = STARTED
                fixation_famil.setAutoDraw(True)

            # if fixation_famil is active this frame...
            if fixation_famil.status == STARTED:
                # update params
                pass

            # if fixation_famil is stopping this frame...
            if fixation_famil.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > fixation_famil.tStartRefresh + 1.00-frameTolerance:
                    # keep track of stop time/frame for later
                    fixation_famil.tStop = t  # not accounting for scr refresh
                    fixation_famil.tStopRefresh = tThisFlipGlobal  # on global time
                    fixation_famil.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_famil.stopped')
                    # update status
                    fixation_famil.status = FINISHED
                    fixation_famil.setAutoDraw(False)

            # *image_famil* updates

            # if image_famil is starting this frame...
            if image_famil.status == NOT_STARTED and fixation_famil.status==FINISHED:
                # keep track of start time/frame for later
                image_famil.frameNStart = frameN  # exact frame index
                image_famil.tStart = t  # local t and not account for scr refresh
                image_famil.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(image_famil, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'image_famil.started')
                # update status
                image_famil.status = STARTED
                image_famil.setAutoDraw(True)

            # if image_famil is active this frame...
            if image_famil.status == STARTED:
                # update params
                pass

            # if image_famil is stopping this frame...
            if image_famil.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > image_famil.tStartRefresh + 2.0-frameTolerance:
                    # keep track of stop time/frame for later
                    image_famil.tStop = t  # not accounting for scr refresh
                    image_famil.tStopRefresh = tThisFlipGlobal  # on global time
                    image_famil.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_famil.stopped')
                    # update status
                    image_famil.status = FINISHED
                    image_famil.setAutoDraw(False)

            # *desc_famil* updates - description ins_end_p below image_famil
            # if desc_famil is starting this frame...
            if desc_famil.status == NOT_STARTED and fixation_famil.status==FINISHED:
                # keep track of start time/frame for later
                desc_famil.frameNStart = frameN  # exact frame index
                desc_famil.tStart = t  # local t and not account for scr refresh
                desc_famil.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(desc_famil, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'desc_famil.started')
                # update status
                desc_famil.status = STARTED
                desc_famil.setAutoDraw(True)

            # if desc_famil is active this frame...
            if desc_famil.status == STARTED:
                # update params
                pass

            # if desc_famil is stopping this frame...
            if desc_famil.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > desc_famil.tStartRefresh + 2.0-frameTolerance:
                    # keep track of stop time/frame for later
                    desc_famil.tStop = t  # not accounting for scr refresh
                    desc_famil.tStopRefresh = tThisFlipGlobal  # on global time
                    desc_famil.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'desc_famil.stopped')
                    # update status
                    desc_famil.status = FINISHED
                    desc_famil.setAutoDraw(False)
            # Run 'Each Frame' code from code_13
            if fixation_famil.status == STARTED and not stimulus_pulse_cross_started:
                win.callOnFlip(send_trigger, 10)
                lsl_outlet.push_sample(['FAM_FAM_FIXATION'])
                stimulus_pulse_cross_start_time = globalClock.getTime()
                stimulus_pulse_cross_started = True

            if stimulus_pulse_cross_started and not stimulus_pulse_cross_ended:
                if globalClock.getTime() - stimulus_pulse_cross_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_cross_ended = True
            # Run 'Each Frame' code from code_14
            if image_famil.status == STARTED and not stimulus_pulse_famil_started:
                # Determine image_famil type for LSL marker
                if 'objects' in imagePath:
                    lsl_marker = f'FAM_FAM_OBJECT_{images}'
                else:
                    lsl_marker = f'FAM_FAM_SCENE_{images}'
                win.callOnFlip(send_trigger, eeg_trig)
                lsl_outlet.push_sample([lsl_marker])
                stimulus_pulse_famil_start_time = globalClock.getTime()
                stimulus_pulse_famil_started = True

            if stimulus_pulse_famil_started and not stimulus_pulse_famil_ended:
                if globalClock.getTime() - stimulus_pulse_famil_start_time >= 0.005:
                    win.callOnFlip(send_trigger, 0)
                    stimulus_pulse_famil_ended = True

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
                Familiarisation.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in Familiarisation.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished

            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()

        # --- Ending Routine "Familiarisation" ---
        for thisComponent in Familiarisation.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Familiarisation
        Familiarisation.tStop = globalClock.getTime(format='float')
        Familiarisation.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Familiarisation.stopped', Familiarisation.tStop)
        # the Routine "Familiarisation" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        thisExp.nextEntry()

    # completed 1.0 repeats of 'trials_4'

    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()

    # --- Prepare to start Routine "Instruct_end_famil" ---
    # create an object to store info about Routine Instruct_end_famil
    Instruct_end_famil = data.Routine(
        name='Instruct_end_famil',
        components=[text_end_famil, key_resp_end_famil],
    )
    Instruct_end_famil.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_end_famil
    key_resp_end_famil.keys = []
    key_resp_end_famil.rt = []
    _key_resp_end_famil_allKeys = []
    # Run 'Begin Routine' code from code_50
    #Mark the stimulus onset triggers as "not sent"
    #at the start of the trial
    stimulus_pulse_end_started = False
    stimulus_pulse_end_ended = False

    # store start times for Instruct_end_famil
    Instruct_end_famil.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    Instruct_end_famil.tStart = globalClock.getTime(format='float')
    Instruct_end_famil.status = STARTED
    thisExp.addData('Instruct_end_famil.started', Instruct_end_famil.tStart)
    Instruct_end_famil.maxDuration = None
    # keep track of which components have finished
    EndComponents = Instruct_end_famil.components
    for thisComponent in Instruct_end_famil.components:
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

    # --- Run Routine "Instruct_end_famil" ---
    Instruct_end_famil.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame

        # *text_end_famil* updates

        # if text_end_famil is starting this frame...
        if text_end_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_end_famil.frameNStart = frameN  # exact frame index
            text_end_famil.tStart = t  # local t and not account for scr refresh
            text_end_famil.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_end_famil, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_end_famil.started')
            # update status
            text_end_famil.status = STARTED
            text_end_famil.setAutoDraw(True)

        # if text_end_famil is active this frame...
        if text_end_famil.status == STARTED:
            # update params
            pass

        # *key_resp_end_famil* updates
        waitOnFlip = False

        # if key_resp_end_famil is starting this frame...
        if key_resp_end_famil.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_end_famil.frameNStart = frameN  # exact frame index
            key_resp_end_famil.tStart = t  # local t and not account for scr refresh
            key_resp_end_famil.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_end_famil, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_end_famil.started')
            # update status
            key_resp_end_famil.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_end_famil.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_end_famil.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_end_famil.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_end_famil.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_end_famil_allKeys.extend(theseKeys)
            if len(_key_resp_end_famil_allKeys):
                key_resp_end_famil.keys = _key_resp_end_famil_allKeys[-1].name  # just the last key pressed
                key_resp_end_famil.rt = _key_resp_end_famil_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # Run 'Each Frame' code from code_50
        if text_end_famil.status == STARTED and not stimulus_pulse_end_started:
            win.callOnFlip(send_trigger, 43)
            lsl_outlet.push_sample(['FAM_END'])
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
            Instruct_end_famil.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in Instruct_end_famil.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished

        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()

    # --- Ending Routine "Instruct_end_famil" ---
    for thisComponent in Instruct_end_famil.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for Instruct_end_famil
    Instruct_end_famil.tStop = globalClock.getTime(format='float')
    Instruct_end_famil.tStopRefresh = tThisFlipGlobal
    thisExp.addData('Instruct_end_famil.stopped', Instruct_end_famil.tStop)
    # check responses
    if key_resp_end_famil.keys in ['', [], None]:  # No response was made
        key_resp_end_famil.keys = None
    thisExp.addData('key_resp_end_famil.keys',key_resp_end_famil.keys)
    if key_resp_end_famil.keys != None:  # we had a response
        thisExp.addData('key_resp_end_famil.rt', key_resp_end_famil.rt)
    # Add experiment end time to expInfo before saving last entry
    expInfo['expEnd'] = data.getDateStr(format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6)
    thisExp.nextEntry()
    # the Routine "Instruct_end_famil" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()

    # Save xlsx after expEnd is set (so expEnd is included in the file)
    # trials (practice familiarisation)
    if trials.trialList in ([], [None], None):
        params = []
    else:
        params = trials.trialList[0].keys()
    trials.saveAsExcel(excelFileName, sheetName='trials',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    # trials_2 (practice encoding)
    if trials_2.trialList in ([], [None], None):
        params = []
    else:
        params = trials_2.trialList[0].keys()
    trials_2.saveAsExcel(excelFileName, sheetName='trials_2',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    # trials_3 (practice retrieval)
    if trials_3.trialList in ([], [None], None):
        params = []
    else:
        params = trials_3.trialList[0].keys()
    trials_3.saveAsExcel(excelFileName, sheetName='trials_3',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])
    # trials_4 (real familiarisation)
    if trials_4.trialList in ([], [None], None):
        params = []
    else:
        params = trials_4.trialList[0].keys()
    trials_4.saveAsExcel(excelFileName, sheetName='trials_4',
        stimOut=params,
        dataOut=['n','all_mean','all_std', 'all_raw'])

    # Run 'Instruct_end_famil Experiment' code from code_11
    #Close the connection to the serial port
    port.close()

    # mark experiment as finished
    endExperiment(thisExp, win=win)


def endExperiment(thisExp, win=None):
    """
    Instruct_end_famil this experiment, performing final shut down operations.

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
    bids_basename = f"sub-{subject}_task-wi_{session}_{time}_familiarisation"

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
