#!/bin/bash
# Build all Docker images. Run from the robot/ directory.
# Order matters: the TTS image is built on top of whisper_ros.

set -e  # Exit immediately if a command exits with a non-zero status

echo "Building all dockers..."

scripts=(
  build_whisper.sh
  build_tts.sh
  build_words2contact.sh
  build_laser_dxl.sh
  build_grasp.sh
  build_streamdeck.sh
)

for s in "${scripts[@]}"; do
  echo "Running $s..."
  if bash "scripts/$s"; then
    echo "$s done."
  else
    echo "Error in scripts/$s." >&2
    exit 1
  fi
done
