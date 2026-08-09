# Crowd Analytics System

![demo.gif](./demo.gif)

A computer vision project for counting and analyzing crowds in video streams and images. This repository contains the code, models, and utilities used to detect and track people, compute crowd density, and extract useful analytics for safety and planning.

## Table of Contents

- [Features](#features)
- [Demo](#demo)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Run on a video file](#run-on-a-video-file)
  - [Run on a webcam](#run-on-a-webcam)
- [Project Structure](#project-structure)
- [Models and Training](#models-and-training)
- [Evaluation](#evaluation)
- [Tips and Troubleshooting](#tips-and-troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Features

- People detection and counting in images and videos
- Multiple model support (e.g. YOLO, Faster R-CNN, custom models)
- Simple tracking to avoid double counting across frames
- Crowd density heatmaps and analytics
- Export results as CSV, JSON, and annotated video

## Demo

The GIF above (demo.gif) shows a short demonstration of detection and counting on a sample video. To include your own demo, add a GIF named `demo.gif` to the repository root or update the path in this README.

## Getting Started

### Prerequisites

- Python 3.8+
- pip
- (Optional) CUDA-enabled GPU and compatible PyTorch for faster inference

### Installation

1. Clone the repository:

   git clone https://github.com/Furqan-Ahmed2006/Crowd-Analytics-System.git
   cd Crowd-Analytics-System

2. (Optional) Create and activate a virtual environment:

   python -m venv venv
   source venv/bin/activate  # macOS / Linux
   venv\Scripts\activate     # Windows

3. Install dependencies:

   pip install -r requirements.txt

If there is no requirements.txt, install common packages used in this project:

   pip install opencv-python numpy torch torchvision tqdm

## Usage

### Run on a video file

Replace `input.mp4` with your video and `output.mp4` with the desired output file.

   python src/run_detection.py --input input.mp4 --output output.mp4 --model weights/model.pt

Typical arguments:
- --input: input video or image
- --output: annotated output path
- --model: path to model weights
- --conf: confidence threshold (default 0.4)

### Run on a webcam

   python src/run_detection.py --input 0 --output output.mp4 --model weights/model.pt

This will run the detection on your webcam stream and optionally save the annotated video.

## Project Structure

A suggested layout (paths in this repo may differ):

- src/                # main code for detection, tracking, utils
- weights/            # pre-trained model weights
- data/               # sample videos and images
- notebooks/          # exploratory notebooks
- requirements.txt    # Python dependencies
- README.md

## Models and Training

This project supports using pre-trained models for inference and provides scripts to fine-tune or train on custom datasets. Add specifics here for the models you used (architecture, input size, training hyperparameters).

## Evaluation

Provide details on how you evaluated the system, metrics used (precision, recall, mAP, MAE for counting), and example results.

## Tips and Troubleshooting

- If inference is slow, install a CUDA-enabled PyTorch build and run on GPU.
- For repeated false positives, try tuning the confidence threshold or using NMS settings.
- Ensure your input frames are properly resized to the model's expected input size.

## Contributing

Contributions are welcome. Please open issues for bugs or feature requests and submit pull requests for proposed changes.

## License

This project is provided under the MIT License. See LICENSE for details.

## Contact

Created by Furqan-Ahmed2006. For questions or collaboration, open an issue or contact me via my GitHub profile.
