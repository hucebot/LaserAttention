FROM --platform=x86_64 ubuntu:20.04

# Arguments and environment variables
ARG DEBIAN_FRONTEND=noninteractive
ARG CUDNN_ARCH="linux-x86_64"
ENV TZ="Europe/Paris"
ENV SHELL=/bin/bash
ENV TERM=xterm
ENV PATH="/opt/ros/noetic/bin:${PATH}"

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

# ROS1 installation setup
WORKDIR /temp
RUN apt install gpg-agent -y
COPY scripts/install_ros1.sh /temp/install_ros1.sh
RUN chmod +x /temp/install_ros1.sh && \
    /temp/install_ros1.sh && \
    cd .. && rm -rf /temp


# Install required packages
RUN apt-get update && apt-get install -y libusb-1.0-0 udev

# Install system packages needed for the default LibUSB HIDAPI backend
RUN apt install -y libudev-dev libusb-1.0-0-dev libhidapi-libusb0

# Install system packages needed for the Python Pillow package installation
RUN apt install -y libjpeg-dev zlib1g-dev libopenjp2-7 libtiff5

# Install python library dependencies
RUN pip3 install wheel
RUN pip3 install pillow


# Install the latest version of the StreamDeck library via pip
RUN pip3 install -U Pillow streamdeck

WORKDIR /code
COPY stream_deck_controller /code/stream_deck_controller


# Set the entrypoint
ENTRYPOINT ["/code/stream_deck_controller/entrypoint.sh"]
