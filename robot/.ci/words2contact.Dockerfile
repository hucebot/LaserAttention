FROM --platform=x86_64 nvidia/cuda:12.1.0-cudnn8-devel-ubuntu20.04
ARG CUDNN_ARCH="linux-x86_64"

# Set the default shell to bash
SHELL ["/bin/bash", "-c"]
ENV SHELL=/bin/bash

# Set the timezone
ENV TZ="Europe/Paris"
ARG DEBIAN_FRONTEND=noninteractive
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Install Python 3.10 and set it as the default
RUN apt-get update && apt-get install -y software-properties-common curl && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && \
    apt-get install -y python3.10 python3.10-dev && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3.10 && \
    pip install --upgrade pip setuptools wheel

WORKDIR /deps

# Install required packages
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y \
    git ninja-build cmake build-essential \
    libopenblas-dev clang unzip wget software-properties-common bash-completion \
    libx11-dev python3-tk neovim xorg-dev autoconf libtool ffmpeg portaudio19-dev \
    python3-opencv python3-pyaudio terminator libxext-dev x11proto-gl-dev curl \
    zlib1g-dev libusb-1.0-0-dev freeglut3-dev liblapacke-dev libatlas-base-dev \
    make lsb-release tree sudo gnupg-agent libssl-dev apt-transport-https \
    gnupg2 usbutils mesa-utils mesa-va-drivers vainfo locales iputils-ping \
    libv4l-dev v4l-utils libnuma-dev libnuma1 libgles2-mesa libeigen3-dev \
    ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda-12.1
ENV PATH=$PATH:/usr/local/cuda-12.1/bin/
ENV CUDACXX=/usr/local/cuda-12.1/bin/nvcc

# Install Python dependencies using pip from Python 3.10
RUN pip install --no-cache-dir \
    numpy==1.23 pandas matplotlib scipy torch torchvision \
    git+https://github.com/huggingface/transformers.git@main \
    git+https://github.com/huggingface/peft.git \
    datasets evaluate==0.4.0 rouge_score==0.1.2 sentencepiece accelerate \
    bitsandbytes peft trl openai ftfy

# Install LLAMA CPP Python with CUDA support
RUN CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89" pip install -U llama-cpp-python --force-reinstall --no-cache-dir
# RUN pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
# Fix OpenCV package issue
RUN pip uninstall -y opencv-python-headless && \
    pip install --no-cache-dir --upgrade opencv-python

RUN pip install einops

# Set working directory for application code
WORKDIR /home/words2contact/

# Install ROS1
COPY scripts/install_ros1.sh /temp/install_ros1.sh
RUN chmod +x /temp/install_ros1.sh && \
    /temp/install_ros1.sh && \
    cd .. && \
    rm -rf /temp


RUN pip install psutil --ignore-installed
RUN pip install flash-attn  --use-pep517 --no-build-isolation

WORKDIR /deps/
RUN git clone https://github.com/deepseek-ai/Janus.git
WORKDIR /deps/Janus
RUN pip install -e .

# fix numpy bullshit and netifaces + install cv bridge
RUN pip install --force-reinstall -v "numpy==1.23.0"
RUN pip uninstall -y netifaces && pip install netifaces
RUN apt-get install -y ros-noetic-cv-bridge ros-noetic-ros-numpy python3.10-tk
# RUN pip install pyqt5
# RUN sudo apt-get install qt5-default
RUN pip install --ignore-installed PyYAML blinker
RUN pip install open3d pyransac3d
RUN apt-get install -y python3.10-tk

COPY ./words2contact/ /home/words2contact/words2contact/
COPY ./main.py /home/words2contact/main.py
# COPY ./models/ /home/words2contact/models/
COPY ./prompts/ /home/words2contact/prompts/
COPY ./grammars/ /home/words2contact/grammars/
# COPY ./debug/ /home/words2contact/debug/
WORKDIR /home/words2contact/

RUN chmod +x /home/words2contact/words2contact/entrypoint.sh
# Set default entrypoint
ENTRYPOINT ["/home/words2contact/words2contact/entrypoint.sh"]
