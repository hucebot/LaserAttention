#!/bin/bash
docker build -t streamdeck_controller:latest -f .ci/streamdeck_controller.Dockerfile . --progress=plain