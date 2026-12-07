FROM whisper_ros:latest


RUN pip install kokoro>=0.8.4 soundfile

# Set working directory for application code
WORKDIR /home/tts/

COPY speech_gen/ /home/tts/
WORKDIR /home/tts/
RUN chmod +x /home/tts/entrypoint.sh

ENTRYPOINT [ "/home/tts/entrypoint.sh" ]
