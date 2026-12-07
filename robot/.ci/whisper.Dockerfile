FROM --platform=x86_64 nvidia/cuda:12.1.0-cudnn8-devel-ubuntu20.04

# Arguments and environment variables
ARG DEBIAN_FRONTEND=noninteractive
ARG CUDNN_ARCH="linux-x86_64"
ENV TZ="Europe/Paris"
ENV SHELL=/bin/bash
ENV TERM=xterm
ENV PATH="/opt/ros/noetic/bin:${PATH}"

# Set the default shell to bash
SHELL ["/bin/bash", "-c"]

# Working directory for initial setup
WORKDIR /libs

# Install basic dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    software-properties-common && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python 3.10 and set it as the default
RUN apt-get update && apt-get install -y software-properties-common curl && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && \
    apt-get install -y python3.10 python3.10-dev && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3.10 && \
    pip install --upgrade pip setuptools wheel

# fixes issue with cudnn and faster-whisper
RUN apt-get install libcudnn9-cuda-12

# Install Python packages
RUN pip install --no-cache-dir \
    faster-whisper \
    sounddevice \
    soundfile \
    pydub \
    matplotlib \
    scipy

# Install PortAudio
RUN apt-get update && apt-get install -y --no-install-recommends portaudio19-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ROS1 installation setup
WORKDIR /temp
COPY scripts/install_ros1.sh /temp/install_ros1.sh
RUN chmod +x /temp/install_ros1.sh && \
    /temp/install_ros1.sh && \
    cd .. && rm -rf /temp

# ROS workspace setup
WORKDIR /catkin_ws

# Copy local whisper_service under catkin_ws/src
COPY whisper/whisper_service /catkin_ws/src/whisper_service

# catkin_make
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && \
    catkin_make"

# For the entry poinst source the ROS workspace and rosrun whisper_service tts.py
COPY whisper/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

RUN pip install webrtcvad

COPY whisper/beep.mp3 /sounds/beep.mp3

# Set the entrypoint
ENTRYPOINT ["/entrypoint.sh"]
