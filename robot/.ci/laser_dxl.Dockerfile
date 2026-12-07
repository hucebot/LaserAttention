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

RUN pip install -U Pillow pin meshcat dynamixel_sdk

WORKDIR /code

COPY laser_dxl/scripts/ /code/scripts/
COPY laser_dxl/models/ /code/models/
COPY laser_dxl/entrypoint.sh /code/entrypoint.sh
RUN chmod +x /code/entrypoint.sh

RUN apt-get update
RUN apt-get install ros-noetic-tf -y
# Set the entrypoint
ENTRYPOINT ["/code/entrypoint.sh"]
