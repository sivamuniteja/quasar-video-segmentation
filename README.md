# QUASAR - Quantum-Inspired Adaptive Segmentation

QUASAR is a high-performance video and image segmentation engine that adapts to resolution and content type. It provides "Perfect Visibility" for both high-resolution drone imagery (VisDrone) and low-resolution surveillance footage (Traffic).

## Features
- **Resolution-Adaptive**: Automatically adjusts parameters based on video size (4K to 360p).
- **Balanced Visibility**: Ensures distinct objects (cars, people) and solid backgrounds (roads, trees).
- **Temporal Stability**: Prevents flickering in videos using a consistency enforcer.
- **Universal Codec**: Outputs H.264/mp4v compatible videos playable on any system.

## Usage

The project has been simplified to a single entry point: **`main.py`**.

### 1. Run the Pipeline
```bash
python3 main.py
```

### 2. Choose Mode
- **Option 1**: Process a folder of images (e.g., VisDrone sequence).
- **Option 2**: Process a single video file.
- **Option 3**: Process a folder of videos recursively (Batch Mode).

## Output
Results are saved in the `output/` directory.
- `output/video_seq/`: Segmented image sequences.
- `output/segmented.mp4`: Single processed video.
- `output/traffic_dataset/`: Batch processed videos.

## Requirements
- Python 3.8+
- OpenCV, NumPy, SciPy, Scikit-learn, Scikit-image
