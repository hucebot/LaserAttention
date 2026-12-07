docker run \
     --rm \
     --interactive \
     --tty \
     --runtime=nvidia \
     --gpus=all \
     --network=host \
     --device=/dev/snd:/dev/snd \
     --device=/dev/dri:/dev/dri \
     --name tts_ros \
     --volume $(pwd)/speech_gen:/home/tts \
     tts_ros:latest 