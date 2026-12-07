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
    -v ./words2contact:/home/words2contact/words2contact \
    -v ./words2contact/models:/home/words2contact/models \
    -v ./prompts:/home/words2contact/prompts \
    -v ./debug:/home/words2contact/debug \
    --entrypoint /bin/bash \
    -e OPENAI_KEY=$OPENAI_KEY \
    -e HF_TOKEN=$HF_TOKEN \
    --ipc host \
    --device /dev/bus/usb \
    --privileged \
    --ulimit rtprio=99 \
    --net host \
    --name words2contact \
    -ti words2contact_ros:latest
