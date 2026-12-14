# Smart Attendance & Classroom Duration Monitoring

Graduation project, B.Sc. Computer Engineering, Al-Baha University.

A real-time computer vision system installed at lecture-hall doors. It recognizes students as they pass,
logs ENTRY and EXIT events, and measures how long each student actually stayed in class.

> Status: in progress. This repository currently holds the early face-verification prototype
> (a Siamese network in TensorFlow/Keras). The full system code will be added here.

## Features

- Face detection (SCRFD) and recognition (ArcFace embeddings) on a live camera feed
- Multi-person tracking with a directional virtual tripwire that logs ENTRY and EXIT events
- Dwell-time logic: time inside and outside, grace periods, and Full / Partial / Absent classification, written as pure, unit-tested code
- Face matching in PostgreSQL with pgvector
- FastAPI backend, Alembic migrations, Docker Compose

## How it works

Camera -> face detection -> face embedding -> match in PostgreSQL (pgvector) -> tracking -> virtual tripwire
-> ENTRY / EXIT events -> dwell-time classification -> FastAPI

## Tech stack

Python · PyTorch · OpenCV · ONNX · FastAPI · PostgreSQL + pgvector · Alembic · Docker Compose · pytest

## In this repository

- `module.ipynb`: early Siamese verification prototype in TensorFlow/Keras. Builds anchor/positive/negative pairs
  (LFW faces as negatives), an embedding CNN with an L1 distance layer, trains with binary cross-entropy,
  checks precision and recall, and runs live webcam verification with OpenCV.
- `imageCollector.ipynb`: collects anchor and positive face images from a webcam.
- `archive.zip`: the Labeled Faces in the Wild (LFW) dataset, stored with Git LFS.

## Roadmap

- Replace the pretrained models with a face detector and a Siamese verification network trained from scratch
  in PyTorch (WIDER FACE, CASIA-WebFace, LFW)
- Benchmark them against the SCRFD and ArcFace baselines

## Getting started

```bash
pip install tensorflow opencv-python numpy matplotlib
jupyter notebook module.ipynb
```

## Author

Abdulaziz, Computer Engineering, Al-Baha University.
