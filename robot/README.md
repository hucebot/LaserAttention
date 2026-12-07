# LaserAttention: robot deployment (ROS 1)

The ROS 1 (Noetic) system that runs LaserAttention on the robot. Each component
runs in its own Docker container, and they talk over ROS topics.

| Service (`docker-compose.yml`) | Folder | What it does |
| --- | --- | --- |
| `words2contact` | `words2contact/`, `prompts/`, `grammars/`, `main.py` | Main node: intent extraction, 3D segmentation, spatial reasoning, dialogue with the user |
| `laser_dxl` | `laser_dxl/` | 2-DoF laser pointer (Dynamixel pitch/yaw) aimed at the predicted point; URDF and meshes of the mount |
| `whisper_ros` | `whisper/` | Speech recognition (faster-whisper `large-v3`) |
| `tts_ros` | `speech_gen/` | Text-to-speech for the robot's questions and confirmations |
| `streamdeck_controller` | `stream_deck_controller/` | Push-to-talk and "start" buttons on an Elgato Stream Deck |
| `graspnet` | `contact_graspnet/` | Grasp-pose prediction with Contact-GraspNet |
| `ros_orbbec` | (not included) | RGB-D camera driver |

The folder is named `words2contact` because the robot code grew out of
[Words2Contact](https://github.com/hucebot/words2contact). The prompts it loads
are in `prompts/prompts_pretty_copy.json`, which `utils/json_to_str.py`
generates from `prompts/prompts_pretty.json`.

## What you need

- An x86-64 Linux machine with an NVIDIA GPU, Docker and the NVIDIA Container Toolkit.
- An Orbbec RGB-D camera with a ROS 1 driver, e.g.
  [OrbbecSDK_ROS1](https://github.com/orbbec/OrbbecSDK_ROS1). Our driver image
  (`inria_docker:ros_orbbec` in `docker-compose.yml`) is not public: put your own
  image name there.
- The laser pointer: a laser on two Dynamixel servos, connected on `/dev/ttyUSB0`
  (see `laser_dxl/scripts/configs.py`). The mount's URDF and meshes are in
  `laser_dxl/models/`.
- A microphone and a speaker, and optionally an Elgato Stream Deck.
- A whole-body controller for the robot. It receives the target poses and answers
  the reachability check (topics below). We used
  [SEIKO](https://github.com/hucebot/seiko_controller_code) on TALOS and
  [tiago_wbc_ros2](https://github.com/hucebot/tiago_wbc_ros2) on TIAGo++.
- An OpenAI API key. The main node uses `gpt-4o` and `gpt-4o-mini` by default, or
  a local Llama 3.1 8B GGUF from `models/` (`Conv2Contact(use_gpt=False)`).

## Setup

```bash
cd robot
cp .env.template .env        # then fill in OPENAI_KEY and HF_TOKEN
bash scripts/build_all.sh    # builds all images (whisper first: the TTS image is based on it)
```

Contact-GraspNet checkpoints are not included. Download them from the
[official repository](https://github.com/NVlabs/contact_graspnet) and put
`scene_test_2048_bs3_hor_sigma_001/` in
`contact_graspnet/checkpoints/contact_graspnet_models/`. They are only needed for
grasping tasks.

## Run

```bash
docker compose up
```

The `scripts/launch_*.sh` scripts start each container separately, for debugging.

## ROS interface

Topic and frame names are the ones we used on TALOS (`talos_head_camera`).
Remap them for another robot.

| Direction | Topic | Type |
| --- | --- | --- |
| in | `/talos_head_camera/color/image_raw` | `sensor_msgs/Image` |
| in | `/talos_head_camera/depth_registered/points` | `sensor_msgs/PointCloud2` |
| in | `/streamdeck/init_words_to_contact` | start an interaction |
| in | `/inria_controller/check_reach_result` | `std_msgs/Bool` (from the controller) |
| out | `/words_to_contact/right_hand/pose`, `/words_to_contact/left_hand/pose` | `geometry_msgs/PoseStamped` |
| out | `/words_to_contact/user_confirmed` | `std_msgs/Bool` |
| out | `/debug/marker/projected_target` | `visualization_msgs/Marker` (the laser aims here) |
| out | `/tts/text` | `std_msgs/String` |
