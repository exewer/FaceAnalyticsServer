# Face Analytics Server

![C++17](https://img.shields.io/badge/Language-C%2B%2B17-00599C)
![CMake](https://img.shields.io/badge/Build-CMake-064F8C)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-43853D)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-blue)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57)
![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900)
![Windows](https://img.shields.io/badge/Platform-Windows-0078D6)

A modular C++17 computer vision server demonstrating image processing, ONNX inference, HTTP integration and SQLite persistence.

## Features

- HTTP image upload and directory-based ingestion.
- OpenCV image preprocessing and face detection using YuNet.
- Optional YOLO26 object detection.
- ONNX Runtime inference with a pool of model instances.
- SQLite persistence and annotated image output.
- Browser-based upload interface.

## Architecture

```mermaid
flowchart TD
    A[Folder watcher] --> C[Analytics pipeline]
    B[HTTP server] --> C
    C --> D[Image preprocessing and detection]
    D --> E[ONNX model pool]
    E --> F[SQLite repository]
    E --> G[Annotated images]
```

## Technology stack

C++17 · CMake · OpenCV · ONNX Runtime · SQLite · cpp-httplib · HTML · JavaScript

## Repository structure

```text
src/
  app/          Image analytics pipeline
  core/         Configuration and shared types
  detection/    YuNet and optional YOLO detector
  inference/    ONNX wrappers and model pool
  net/          HTTP service
  storage/      SQLite repository
  utils/        Image and filesystem utilities
web/            Browser interface
models/         Local model assets (not tracked)
third_party/    Third-party dependencies
```

## Build

The original project targets Windows with Visual Studio 2022 and requires OpenCV and ONNX Runtime installed separately. Set their locations through CMake. The bundled SQLite amalgamation and cpp-httplib header are required.

See `CMakeLists.txt` for dependency configuration. Model files must be available locally and compatible with the corresponding inference wrappers. See `models/README.md` for current setup limitations.

## API overview

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Browser interface |
| GET | `/api/health` | Service health |
| POST | `/api/analyze` | Image analysis; multipart field `file` |

## Limitations and responsible use

This is a research / portfolio prototype, not a production service. Model predictions are not verified facts about people. Appearance-based demographic and emotion predictions can be inaccurate and biased and should not be used for identity, eligibility, employment, surveillance or other consequential decisions. Use synthetic or appropriately consented demonstration images. Do not commit uploaded images, face crops, databases or inference results.

The original HTTP service has no authentication and should not be exposed publicly. GPU availability, model compatibility, build and runtime behavior have not been independently validated for this documentation.

## License

Project licensing and redistribution rights for model weights and third-party assets must be confirmed before public release.
