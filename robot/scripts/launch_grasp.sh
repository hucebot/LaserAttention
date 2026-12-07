#!/bin/bash
xhost +
docker run --rm \
    --gpus all \
    -e DISPLAY=$DISPLAY \
    -e XAUTHORITY=$XAUTHORITY \
    -e XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e 'QT_X11_NO_MITSHM=1' \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v /tmp/docker_share:/tmp/docker_share \
    -v $(pwd)/contact_graspnet/checkpoints/contact_graspnet_models:/temp/contact_graspnet/checkpoints \
    -v $(pwd)/contact_graspnet/data/test_data:/temp/contact_graspnet/test_data \
    -v $(pwd)/contact_graspnet/scripts/main.py:/temp/contact_graspnet/contact_graspnet/ros_test.py \
    --ipc host \
    --device /dev/bus/usb \
    --privileged \
    --ulimit rtprio=99 \
    --net host \
    --name graspnet \
    -ti graspnet:latest
