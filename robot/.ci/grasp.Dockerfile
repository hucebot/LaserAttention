# Use CUDA image as base
FROM --platform=x86_64 nvidia/cuda:11.2.2-cudnn8-devel-ubuntu20.04

# Set build arguments
ARG CUDNN_ARCH="linux-x86_64"

# Set the default shell to bash
SHELL ["/bin/bash", "-c"]
ENV SHELL=/bin/bash

# Set the timezone
ENV TZ="Europe/Paris"
ARG DEBIAN_FRONTEND=noninteractive
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Install Python 3.8 and essential dependencies
RUN apt-get update && apt-get install -y \
    software-properties-common \
    curl \
    wget \
    bzip2 \
    ca-certificates \
    git \
    libglib2.0-0 \
    libopencv-dev \
    libglu1-mesa \
    libosmesa6 \
    libglew-dev \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    freeglut3-dev \
    mesa-utils \
    xvfb \
    ffmpeg

RUN apt-get install -y python3-distutils \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update \
    && apt-get install -y python3.8 python3.8-dev \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.8 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.8 1 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.8 \
    && pip install --upgrade pip setuptools wheel \
    && apt-get clean

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda-11.2
ENV PATH=$PATH:/usr/local/cuda-11.2/bin/
ENV CUDACXX=/usr/local/cuda-11.2/bin/nvcc

# Install required Python packages
RUN pip install \
    tensorflow==2.5.0 \
    tensorflow-gpu==2.5.0 \
    opencv-python-headless \
    pyyaml==5.4.1 \
    pyrender \
    tqdm \
    configobj \
    numpy==1.19.2

RUN pip install matplotlib==3.3.2

RUN python3 -m pip install vtk &&\
    python3 -m pip install PyQt5 &&\
    python3 -m pip install pyvtk &&\
    python3 -m pip install mayavi


RUN echo "export CUDA_VISIBLE_DEVICES=0" >> ~/.bashrc

# Clone and set up Contact GraspNet
WORKDIR /temp/
RUN git clone https://github.com/dtotsila/contact_graspnet.git
WORKDIR /temp/contact_graspnet/
RUN bash compile_pointnet_tfops.sh


# Install ROS1
COPY scripts/install_ros1.sh /temp/install_ros1.sh
RUN chmod +x /temp/install_ros1.sh && \
    /temp/install_ros1.sh

# Ros packages
RUN apt-get install -y ros-noetic-ros-numpy

COPY contact_graspnet/entrypoint.sh /temp/entrypoint.sh
RUN chmod +x /temp/entrypoint.sh 

# Default shell for the container
ENTRYPOINT ["/temp/entrypoint.sh"]
