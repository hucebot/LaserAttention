#!/usr/bin/env python3
import queue
import rospy
import sounddevice as sd
import soundfile as sf
import webrtcvad
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import resample
from enum import Enum
import webrtcvad
from faster_whisper import WhisperModel
from std_msgs.msg import Bool
from std_srvs.srv import Trigger, TriggerResponse
import time as t
# Constants
MICROPHONE_SR = 16000
TARGET_SR = 16000
INTERVAL_SIZE = 20
SERVICE_NAME = "whisper_asr"
LOG_LEVEL = Enum("LOG_LEVEL", ["DEBUG", "INFO", "WARN", "ERROR", "FATAL"])
SILENCE_THRESHOLD = 0.5



def resample_audio(audio, orig_sr=24000, target_sr=48000):
    num_samples = int(len(audio) * target_sr / orig_sr)
    return resample(audio, num_samples)


class WhisperService:
    def __init__(self):
        rospy.logwarn("Whisper ASR service is starting!")

        # ROS service
        self.asr_service = rospy.Service(
            SERVICE_NAME, Trigger, self.handle_asr_request)

        # Variables
        self.is_speaking = True  # Assume user will start speaking
        self.recording = []

        # Model configuration
        self.model_path = "./models"
        self.device = "cuda"
        self.whisper = WhisperModel(
            "large-v3", device=self.device, compute_type="float", download_root=self.model_path
        )

        rospy.logwarn("Whisper loaded successfully!")

        # subscribe to /streamdeck/speak topic
        self.speak_sub = rospy.Subscriber(
            "/streamdeck/speak", Bool, self.speak_callback, queue_size=1)
        self.is_speaking = False
    


    def speak_callback(self, msg):
        self.is_speaking = msg.data
        rospy.logwarn(f"Speak callback triggered: {self.is_speaking}")

    def asr_callback(self, indata, frames, time, status):
        """Callback for audio input stream."""

        downsample = 1
        # mapping  = [c - 1 for c in channels]
        # [::downsample, mapping]        # possibly downsample, in a naive way
        audio_data = indata
        # normalize from [-1,+1] to [0,1], you might not need it with different microphones/drivers
        audio_data = map(lambda x: (x+1)/2, audio_data)
        # adapt to expected float type
        audio_data = np.fromiter(audio_data, np.float16)

        # uncomment to debug the audio input, or run sounddevice's mic input visualization for that
        # print(f'{sum(audio_data)} \r', end="")
        # print(
            # f'min: {min(audio_data)}, max: {max(audio_data)}, sum: {sum(audio_data)}')

        # is_speech = self.vad.is_speech(audio_data, MICROPHONE_SR)

        if self.is_speaking:
            self.last_speech_time = t.time()
        elif t.time() - self.last_speech_time > SILENCE_THRESHOLD:
            self.self.is_speaking = False      

        self.recording.append(indata.copy())

    def handle_asr_request(self, req):
        """Handles ASR requests via the ROS service."""

        rospy.logwarn("Recording started. !!")
        self.last_speech_time = t.time()
        self.recording = []

    
        # wait for the first is_speaking
        while not self.is_speaking:
            t.sleep(0.1)
        
        # First play the beep sound /beep.mp3
        sd.wait()
        sd.default.device = 9
        audio, sr = sf.read("/sounds/beep.mp3")
        audio = resample_audio(audio, sr, 48000)
        sd.play(audio, 48000)
        sd.wait()

        # Start recording
        with sd.InputStream(
            device=9,
            dtype=np.float32,
            channels=1,
            samplerate=MICROPHONE_SR,
            blocksize=int(MICROPHONE_SR * INTERVAL_SIZE / 1000),
            callback=self.asr_callback,
        ):
            while self.is_speaking:
                t.sleep(0.1)

        recording = np.concatenate(self.recording, axis=0)
        wavfile.write("recording.wav", MICROPHONE_SR, recording)
        rospy.logwarn("Recording saved to 'recording.wav'.")
        # First play the beep sound /beep.mp3 
        sd.wait()
        sd.default.device = 9
        audio, sr = sf.read("/sounds/beep.mp3")
        audio = resample_audio(audio, sr, 48000)
        sd.play(audio, 48000)
        sd.wait()
        # Transcribe using Whisper
        segments, _ = self.whisper.transcribe(
            "recording.wav", beam_size=5, language="en")
        user_prompt = " ".join(segment.text for segment in segments)
        rospy.logwarn(f"Transcribed text: {user_prompt}")

        return TriggerResponse(success=True, message=user_prompt)


if __name__ == "__main__":
    rospy.init_node(SERVICE_NAME, anonymous=True)
    whisper_service = WhisperService()

    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.logerr("ROS service interrupted.")
