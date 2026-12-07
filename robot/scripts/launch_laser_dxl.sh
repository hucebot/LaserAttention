xhost +
#!/bin/bash
docker run --rm \
    --gpus all \
    -e DISPLAY=$DISPLAY \
    -e XAUTHORITY=$XAUTHORITY \
    -e XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e 'QT_X11_NO_MITSHM=1' \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v /tmp/docker_share:/tmp/docker_share \
    -v /tmp/docker_share:/tmp/docker_share \
    --ipc host \
    --device /dev/bus/usb \
    --privileged \
    --ulimit rtprio=99 \
    --net host \
    --name laser_dxl \
    -ti laser_dxl:latest
