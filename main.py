"""
QUASAR - Quantum-Inspired Adaptive Segmentation (Video & Image)
Main Entry Point
"""

import warnings
import os

# Suppress warnings BEFORE importing anything else that might trigger them
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

import numpy as np
import cv2
import glob
from pathlib import Path
import re

# Import QUASAR modules
from modules.segmentation import labels_to_colored_mask, robust_color_segmentation, graph_segmentation
from modules.temporal import TemporalConsistencyEnforcer
from modules.postprocessing import postprocess_segmentation


def numerical_sort_key(s):
    """Sort strings by embedded numbers."""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', s)]


def get_balanced_palette():
    """Returns the 15-color 'Balanced Visibility' palette."""
    return [
        (34, 139, 34),    # Forest Green - vegetation
        (60, 60, 60),     # Dark Gray - roads
        (200, 200, 200),  # Light Gray - buildings
        (180, 130, 70),   # Blue - water
        (140, 180, 210),  # Beige - ground
        (80, 80, 180),    # Red/Brown - vehicles
        (255, 255, 255),  # White - markings
        (100, 150, 100),  # Olive
        (30, 30, 30),     # Black
        (128, 0, 128),    # Purple
        (0, 128, 128),    # Teal
        (128, 128, 0),    # Olive
        (0, 165, 255),    # Orange
        (147, 20, 255),   # Deep Pink
        (0, 255, 255),    # Yellow
    ]


def process_images_folder(input_folder, output_folder, n_clusters=15):
    """
    Process a folder of images as a video sequence.
    """
    os.makedirs(output_folder, exist_ok=True)

    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))

    image_files = sorted(image_files, key=numerical_sort_key)

    if not image_files:
        print(f"No images found in {input_folder}")
        return

    print(f"Found {len(image_files)} images (sorted)")

    temporal = TemporalConsistencyEnforcer(alpha=0.7, change_threshold=0.3)

    colors = get_balanced_palette()

    print("\nStarting QUASAR Video Pipeline...")
    print(f"  - Balanced Visibility (Clusters={n_clusters}, Spatial=0.05)")
    print(f"  - Temporal Consistency (Alpha=0.7)")

    for i, img_path in enumerate(image_files):
        print(f"[{i+1}/{len(image_files)}] Processing: {os.path.basename(img_path)}")

        image = cv2.imread(img_path)
        if image is None:
            print(f"  Could not read: {img_path}")
            continue

        labels = robust_color_segmentation(image, n_clusters=n_clusters, spatial_weight=0.05)

        labels = temporal.process_frame(labels)

        labels = postprocess_segmentation(labels, min_region_size=0, use_dbscan=False, remove_small=False)

        colored = labels_to_colored_mask(labels, colors)

        base_name = Path(img_path).stem
        cv2.imwrite(os.path.join(output_folder, f"{base_name}_seg.png"), colored)

        comparison = np.hstack([image, colored])
        cv2.imwrite(os.path.join(output_folder, f"{base_name}_compare.png"), comparison)

    print(f"\nPipeline Complete! Results in: {output_folder}")


def process_video_file(video_path, output_path, n_clusters=15, max_frames=None):
    """
    Process a video file with QUASAR and Resolution-Adaptive Scaling.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nProcessing: {os.path.basename(video_path)}")
    print(f"  Resolution: {width}x{height}, {fps} fps, {total_frames} frames")

    # Adaptive Scaling Calculation
    reference_width = 1360.0
    scale_factor = width / reference_width
    scale_factor = max(0.3, min(1.5, scale_factor))

    adapted_scale = 35.0 * scale_factor
    adapted_min_size = int(20 * scale_factor)

    print(f"  Adaptive Parameters (Factor {scale_factor:.2f}x):")
    print(f"    - Scale: {adapted_scale:.1f} (Base: 35)")
    print(f"    - Min Size: {adapted_min_size} (Base: 20)")

    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))

    temporal = TemporalConsistencyEnforcer(alpha=0.7)
    colors = get_balanced_palette()

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 10 == 0:
            print(f"    Frame {frame_idx}/{total_frames} ({(frame_idx/total_frames)*100:.0f}%)", end='\r')

        if max_frames and frame_idx >= max_frames:
            print(f"\n    [Preview Mode] Stopping at {max_frames} frames.")
            break

        # Segmentation with ADAPTED parameters
        labels = graph_segmentation(frame,
                                    scale=adapted_scale,
                                    sigma=0.5,
                                    min_size=adapted_min_size,
                                    n_clusters=n_clusters,
                                    spatial_weight=0.05)

        # Temporal Consistency
        labels = temporal.process_frame(labels)

        # Visualization
        colored = labels_to_colored_mask(labels, colors)

        # Write to video (Side-by-Side)
        comparison = np.hstack([frame, colored])
        out.write(comparison)

    cap.release()
    out.release()
    print(f"\n  Saved to: {output_path}")


def main():
    print("=" * 60)
    print("QUASAR - Resolution-Adaptive Video Pipeline")
    print("=" * 60)
    print("1. Process Image Sequence (Folder)")
    print("2. Process Video File")
    print("3. Process Folder of Videos (Traffic Dataset)")
    print("4. Run IBM Quantum Connection Demo")

    choice = input("\nEnter choice (1/2/3/4): ").strip()

    n_clusters = 15

    if choice == "1":
        input_folder = input("Input folder path: ").strip()
        output_folder = input("Output folder (default: output/video_seq): ").strip() or "output/video_seq"
        process_images_folder(input_folder, output_folder, n_clusters)

    elif choice == "2":
        video_path = input("Video file path: ").strip()

        if os.path.isdir(video_path):
            print(f"\n[Info] You provided a folder ('{os.path.basename(video_path)}'). Switching to Folder Mode...")
            input_folder = video_path
            output_folder = input("Output folder (default: output/traffic_dataset): ").strip() or "output/traffic_dataset"

            print(f"Scanning {input_folder} for videos...")
            video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
            video_files = []
            for ext in video_extensions:
                video_files.extend(glob.glob(os.path.join(input_folder, '**', ext), recursive=True))
                video_files.extend(glob.glob(os.path.join(input_folder, '**', ext.upper()), recursive=True))

            if not video_files:
                print("No videos found.")
                return

            print(f"Found {len(video_files)} videos. Starting batch processing...")
            for vid in video_files:
                rel_path = os.path.relpath(vid, input_folder)
                out_sub = os.path.join(output_folder, os.path.dirname(rel_path))
                os.makedirs(out_sub, exist_ok=True)
                out_name = f"{Path(vid).stem}_seg.mp4"
                out_path = os.path.join(out_sub, out_name)
                process_video_file(vid, out_path, n_clusters)
            return

        output_path = input("Output file (default: output/segmented.mp4): ").strip() or "output/segmented.mp4"
        process_video_file(video_path, output_path, n_clusters)

    elif choice == "3":
        input_folder = input("Dataset folder path (e.g. datasets/Traffic Video Dataset): ").strip()
        output_folder = input("Output folder (default: output/traffic_dataset): ").strip() or "output/traffic_dataset"

        print(f"Scanning {input_folder} for videos...")
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(input_folder, '**', ext), recursive=True))

        if not video_files:
            print("No videos found.")
            return

        video_files.sort()
        print(f"Found {len(video_files)} videos. Starting batch processing...")
        for vid in video_files:
            rel_path = os.path.relpath(vid, input_folder)
            out_sub = os.path.join(output_folder, os.path.dirname(rel_path))
            os.makedirs(out_sub, exist_ok=True)
            out_name = f"{Path(vid).stem}_seg.mp4"
            out_path = os.path.join(out_sub, out_name)
            process_video_file(vid, out_path, n_clusters)

    elif choice == "4":
        from modules import quantum_connector
        print("\n--- IBM Quantum Connection Demo ---")
        print("This demo runs a Bell State circuit (|00> + |11>).")
        print("To run on real hardware, you need an API Token from https://quantum.ibm.com/")
        
        token = input("Enter IBM Quantum API Token (leave empty for local simulator): ").strip()
        
        counts = quantum_connector.connect_and_run(api_token=token if token else None)
        
        if counts:
            output_plot = "output/quantum_result.png"
            os.makedirs("output", exist_ok=True)
            quantum_connector.plot_results(counts, output_plot)
            print(f"\n[Success] Results plotted to: {output_plot}")
            print("Check the image to see the probability distribution!")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
