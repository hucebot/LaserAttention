docker run \
     --rm \
     --interactive \
     --tty \
     --runtime=nvidia \
     --gpus=all \
     --network=host \
     --device=/dev/snd:/dev/snd \
     --device=/dev/dri:/dev/dri \
     --name whisper_ros \
     --volume $(pwd)/whisper:/catkin_ws/src \
     --volume $(pwd)/models:/catkin_ws/models \
     whisper_ros:latest 