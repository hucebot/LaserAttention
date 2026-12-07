# Third-party libraries

import sounddevice as sd
import soundfile as sf
from kokoro import KPipeline

# ROS
import rospy
from std_msgs.msg import String

# Typing and dataclasses
from typing import List, Dict, Any
from scipy.signal import resample

def resample_audio(audio, orig_sr=24000, target_sr=48000):
    num_samples = int(len(audio) * target_sr / orig_sr)
    return resample(audio, num_samples)


class SpeechGen:
    def __init__(self,) -> None:

        # ROS stuff
        self.init_subscribers()

        # Load the TTS model
        self.load_tts()

    def init_subscribers(self):
        ### SUBSCRIBERS  ###
        self.text_sub = rospy.Subscriber(
            '/tts/text', String, self.speech_gen_callback, queue_size=10)

    def load_tts(self):
        self.pipeline = KPipeline(lang_code="a")

    def speech_gen_callback(self, msg):
        generator = self.pipeline(
            msg.data, voice='am_adam',  # <= change voice here
            speed=1, split_pattern=r'\n+'
        )


        for i, (gs, ps, audio) in enumerate(generator):
                
                sd.wait()
                sd.default.device = 9
                # read the data and the sample rate
                audio = resample_audio(audio)
                sd.play(audio, 48000)
                sd.wait()
                print("Done playing")
            # stream the audio using sounddevice


if __name__ == "__main__":

    rospy.init_node('SpeechGen', anonymous=True)

    speechgen = SpeechGen()

    try:
        rospy.spin()
    except KeyboardInterrupt:
        print("Shutting down")

