# LaserAttention: Vision-Language Models for Joint Attention in Human-Robot Interaction

<div align="center">

Dionis Totsila<sup>1</sup>, Clemente Donoso Krauss<sup>1</sup>, Quentin Rouxel<sup>2</sup>, Jean-Baptiste Mouret<sup>1,3</sup>, Serena Ivaldi<sup>1</sup>

<sup>1</sup> Inria, Université de Lorraine, CNRS, Nancy, France &nbsp; <sup>2</sup> The Chinese University of Hong Kong &nbsp; <sup>3</sup> Bleu Robotics, Paris, France

<img src="media/logos_team.png" alt="HUCEBOT, Inria, Université de Lorraine, LORIA, CNRS" width="55%">

</div>

![LaserAttention concept figure](media/concept_figure.png)

<div align="center">

![Paper](https://img.shields.io/badge/Paper-IEEE_T--RO_%28coming_soon%29-lightgrey)
[![Pre-print](https://img.shields.io/badge/Pre--print-HAL-blue)](https://hal.science/hal-05766960)
[![Dataset](https://img.shields.io/badge/Dataset-CONTACT60-cyan)](https://doi.org/10.5281/zenodo.23493825)
[![Website](https://img.shields.io/badge/Website-purple)](https://hucebot.github.io/LaserAttention/)
</div>


Official implementation of the paper *"LaserAttention: Vision-language models for joint attention in human-robot interaction"*, accepted in IEEE Transactions on Robotics (T-RO). The paper is on [HAL](https://hal.science/hal-05766960).

This repository contains the foundation-model part of the system (intent extraction, 3D segmentation, spatial reasoning), the baselines we compare against, the system prompts, and the ROS stack that runs on the robot (laser pointer, speech, dialogue). For the whole-body controllers, please visit [SEIKO](https://github.com/hucebot/seiko_controller_code) (TALOS) and [tiago_wbc_ros2](https://github.com/hucebot/tiago_wbc_ros2) (TIAGo++).

For more details, visit the [project website](https://hucebot.github.io/LaserAttention/).

---

## Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Set Up](#set-up)
  - [Quick Start](#quick-start)
  - [Ablations](#ablations)
  - [Baselines](#baselines)
  - [CONTACT60](#contact60)
  - [Command-Line Options](#command-line-options)
- [Qualitative Results](#qualitative-results)
- [Robot Deployment](#robot-deployment)
- [Contact](#contact)
- [Citing LaserAttention](#citing-laserattention)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

![LaserAttention pipeline](media/pipeline_overview.png)

LaserAttention turns a natural-language instruction (*"Place your right hand 10 cm behind the glass"*) into a 3D contact point. A 2-DoF laser pointer on the robot's head projects the point into the shared workspace. The user can then check it and correct it in dialogue before the robot moves.

1. **Intent Extraction.** A VLM grounds the instruction in the robot's camera view. It returns a structured task description: end-effector, target object and contact surface.
2. **3D Segmentation.** Grounding DINO boxes prompt SAM for 2D masks. The masks are lifted into 3D with the depth data, and RANSAC fits a plane to the contact surface.
3. **Spatial Reasoning.** An LLM reads the 3D scene metadata and writes the target as arithmetic expressions (*Arithmetic Parsing Step*). They are evaluated, and the result is projected onto the contact plane (*Geometric Projection Step*). User corrections refine the previous point.
4. **Intent Expression.** The robot points the laser at the predicted point, or points at it with its arm, and waits for the user to confirm or correct it.

---

## Repository Structure

```plaintext
.
├── laserattention/                 # Core source code (no ROS needed)
│   ├── core/                       # Data types shared by all pipelines
│   ├── metrics/                    # MDVR metric (minimum distance to the valid region)
│   ├── models/                     # VLM backends (HF, OpenAI, Gemini), detection (Yello), segmentation (Saygment), RoboPoint
│   ├── pipelines/
│   │   ├── laserattention.py       # LaserAttention (ours)
│   │   ├── words2contact.py        # Words2Contact baseline
│   │   └── robopoint_pipeline.py   # RoboPoint baseline
│   ├── prompts/                    # System prompts and few-shot examples
│   │   ├── prompts_laserattention.json
│   │   └── prompts_words2contact.json
│   └── utils/                      # Geometry, point-cloud and parsing utilities
├── assets/                         # Example scene: RGB image, ground-truth mask, point cloud
├── media/                          # Figures used in this README
├── robot/                          # ROS 1 deployment (see robot/README.md)
│   ├── words2contact/              # Main ROS node: dialogue, perception, reasoning
│   ├── laser_dxl/                  # 2-DoF Dynamixel laser pointer: control, URDF, meshes
│   ├── whisper/                    # Speech recognition
│   ├── speech_gen/                 # Text-to-speech
│   ├── stream_deck_controller/     # Push-to-talk buttons
│   ├── contact_graspnet/           # Grasp-pose prediction
│   ├── prompts/, grammars/         # Prompts used on the robot
│   ├── .ci/, scripts/              # Dockerfiles, build and launch scripts
│   └── docker-compose.yml
├── main.py                         # Entry point: run a pipeline on one RGB-D sample
├── requirements.txt
└── README.md                       # Documentation (this file)
```

---

## Prerequisites
Before starting, ensure you have the following:
- **Python 3.10** and an NVIDIA GPU (recommended)
- A **Gemini API key** (for Gemini models) or an **OpenAI API key** (for GPT models), if you use API models. Open-source models (Gemma 3, Qwen2.5-VL) run locally.
- **Docker** and the NVIDIA Container Toolkit, for the robot stack only

---

## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/hucebot/LaserAttention.git
    cd LaserAttention
    ```

2. Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. (Optional) For the RoboPoint baseline, install [RoboPoint](https://github.com/wentaoyuan/RoboPoint).

---

## Usage

### Set Up
If you plan to use API models, set your key as an environment variable:
```bash
export GEMINI_API_KEY=<your_gemini_api_key>   # Gemini models
export OPENAI_API_KEY=<your_openai_api_key>   # GPT models
```
Hugging Face models are downloaded on first use. Gated ones (e.g. Gemma 3) need `huggingface-cli login`.

### Quick Start
To test LaserAttention on the provided example scene:
```bash
python main.py --pipeline laserattention --vlm_id google/gemma-3-4b-it \
  --prompt "Place your hand just right from the book" --low_vram
```
With Gemini through the API (a model name without `/` is sent to the API):
```bash
python main.py --pipeline laserattention --vlm_id gemini-3-flash \
  --prompt "Place your hand just right from the book"
```
The script prints the predicted 3D point and, if a ground-truth mask is found, the MDVR error. The visualization is saved as `result_<pipeline>_<id>.png`.

### Ablations
`--no-project` turns off the Geometric Projection Step. `--no-parser` turns off the Arithmetic Parsing Step. `--run_ablation` runs all four combinations:
```bash
python main.py --pipeline laserattention --vlm_id google/gemma-3-4b-it --run_ablation
```

### Baselines
```bash
# Words2Contact
python main.py --pipeline words2contact --vlm_id google/gemma-3-4b-it \
  --prompt "Place your hand just right from the book"

# RoboPoint
python main.py --pipeline robopoint --vlm_id wentao-yuan/robopoint-v1-vicuna-v1.5-13b \
  --prompt "Place your hand just right from the book" --cache_dir ./weights/RoboPoint
```

### CONTACT60
The paper evaluates on [CONTACT60](https://doi.org/10.5281/zenodo.23493825). It holds 60 RGB-D scenes with depth-aligned point clouds. Each natural-language instruction comes with a manually annotated mask of the valid contact region. `index.csv` has one row per test case (`id,image,pointcloud,mask,prompt`). To run one test case:
```bash
python main.py --pipeline laserattention --vlm_id google/gemma-3-4b-it \
  --image_path CONTACT60/images/image_0000.png \
  --pcd_path   CONTACT60/pointclouds/pcd_0000.ply \
  --mask_path  CONTACT60/masks/<id>.png \
  --prompt     "<prompt from index.csv>"
```

### Command-Line Options
```plaintext
usage: main.py [-h] [--pipeline {laserattention,words2contact,robopoint}] [--vlm_id VLM_ID]
               [--segmenter_id SEGMENTER_ID] [--yello_id YELLO_ID] [--prompt PROMPT]
               [--image_path IMAGE_PATH] [--pcd_path PCD_PATH] [--mask_path MASK_PATH] [--device DEVICE]
               [--cache_dir CACHE_DIR] [--debug | --no-debug] [--low_vram] [--project | --no-project]
               [--parser | --no-parser] [--run_ablation]

options:
  -h, --help            show this help message and exit
  --pipeline {laserattention,words2contact,robopoint}
                        Pipeline to run (default: laserattention)
  --vlm_id VLM_ID       VLM: Hugging Face ID, or an API model name without '/' (default:
                        google/gemma-3-4b-it)
  --segmenter_id SEGMENTER_ID
                        Segmentation backend (default: GroundedSAM)
  --yello_id YELLO_ID   [Words2Contact] Detection backend (default: GroundingDINO)
  --prompt PROMPT       Natural-language instruction
  --image_path IMAGE_PATH
                        RGB image (default: assets/image_0000.png)
  --pcd_path PCD_PATH   Depth-aligned point cloud, .ply (default: assets/pcd_0000.ply)
  --mask_path MASK_PATH
                        Ground-truth mask (default: mask_<id>.png next to the image)
  --device DEVICE       Torch device (default: cuda)
  --cache_dir CACHE_DIR
                        Where downloaded model weights are stored (default: ./weights/RoboPoint)
  --debug, --no-debug   Save intermediate outputs (--no-debug to disable)
  --low_vram            Aggressively unload models
  --project, --no-project
                        [LaserAttention] Geometric projection onto the contact surface (--no-project to
                        ablate)
  --parser, --no-parser
                        [LaserAttention] Arithmetic parsing of the LLM output (--no-parser to ablate)
  --run_ablation        [LaserAttention] Run all four projection/parser combinations
```

---

## Qualitative Results
Example outputs on the same scene. The green overlay is the ground-truth mask; the red marker is the predicted point.

| **LaserAttention (ours)** | **Words2Contact** | **RoboPoint** |
| :---: | :---: | :---: |
| ![LaserAttention](media/qualitative_laserattention.png) | ![Words2Contact](media/qualitative_words2contact.png) | ![RoboPoint](media/qualitative_robopoint.png) |

---

## Robot Deployment
[`robot/`](robot/README.md) contains the ROS 1 system that runs on the robot:
- the Dynamixel laser pointer;
- speech recognition (Whisper) and text-to-speech;
- the dialogue loop with the user;
- grasp-pose prediction (Contact-GraspNet);
- the Docker setup.

See [robot/README.md](robot/README.md) for the hardware, setup and ROS interface.

---

## Contact
For questions or support, please contact:
- **Dionis Totsila**: [dionis.totsila@inria.fr](mailto:dionis.totsila@inria.fr)

---

## Citing LaserAttention
If you use LaserAttention, our [CONTACT60 dataset](https://doi.org/10.5281/zenodo.23493825) or part of this code in your research, please cite:
```bibtex
@article{totsila2026laserattention,
  author  = {Totsila, Dionis and Donoso Krauss, Clemente and Rouxel, Quentin and Mouret, Jean-Baptiste and Ivaldi, Serena},
  title   = {{LaserAttention}: Vision-language models for joint attention in human-robot interaction},
  journal = {IEEE Transactions on Robotics},
  year    = {2026}
}

@misc{totsila2026contact60,
  author       = {Totsila, Dionis and Donoso Krauss, Clemente and Rouxel, Quentin and Mouret, Jean-Baptiste and Ivaldi, Serena},
  title        = {{CONTACT60}: A benchmark for language-grounded {3D} contact prediction},
  howpublished = {Zenodo},
  year         = {2026},
  doi          = {10.5281/zenodo.23493825}
}
```

---

## License
To be announced.

---

## Acknowledgements
This research was supported by:
- EU Horizon project euROBIN (GA n.101070596)
- France 2030 program through the PEPR O2R projects AS3 and PI3 (ANR-22-EXOD-007, ANR-22-EXOD-004)
- ANR project OSTENSIVE (ANR-24-CE33-6907)
- Inria-AID project ATOR
- CPER CyberEntreprises
- Creativ’Lab platform of Inria/LORIA
- French National Research Agency under France 2030, via the ENACT AI Cluster (ANR-23-IACL-0004)

<div align="center">
    <img src="media/logos_funding.png" alt="Funded by the European Union, euROBIN, PEPR O2R, ANR, ENACT" width="80%">
</div>
