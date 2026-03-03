"""
Fast Batch Video Segmentation for Aerial_Small Dataset
Processes all 57 clips by downscaling frames for segmentation, 
then upscaling the colored mask back to original resolution.
Output: side-by-side (original | segmented) video.
"""
import cv2
import numpy as np
import os
import glob
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from modules.segmentation import graph_segmentation, labels_to_colored_mask
from modules.temporal import TemporalConsistencyEnforcer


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


def process_clip_fast(video_path, output_path, n_clusters=15, process_width=480):
    """
    Process a single video clip with downscaled segmentation for speed.
    
    Args:
        video_path: Path to input video
        output_path: Path to output video
        n_clusters: Number of color clusters
        process_width: Width to downscale to for segmentation (smaller = faster)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open {video_path}")
        return False
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate processing dimensions (maintain aspect ratio)
    scale_down = process_width / orig_w
    proc_h = int(orig_h * scale_down)
    proc_w = process_width
    
    # Adaptive segmentation parameters for the downscaled resolution
    ref_width = 1360.0
    scale_factor = max(0.3, min(1.5, proc_w / ref_width))
    adapted_scale = 35.0 * scale_factor
    adapted_min_size = max(5, int(20 * scale_factor))
    
    # Output: side-by-side at original resolution
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w * 2, orig_h))
    
    if not out.isOpened():
        print(f"  ❌ Cannot create output: {output_path}")
        cap.release()
        return False
    
    temporal = TemporalConsistencyEnforcer(alpha=0.7)
    colors = get_balanced_palette()
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Downscale for fast segmentation
        small_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        
        # Segment the small frame
        labels = graph_segmentation(
            small_frame,
            scale=adapted_scale,
            sigma=0.5,
            min_size=adapted_min_size,
            n_clusters=n_clusters,
            spatial_weight=0.05
        )
        
        # Temporal consistency on the small label map
        labels = temporal.process_frame(labels)
        
        # Create colored mask at small size
        colored_small = labels_to_colored_mask(labels, colors)
        
        # Upscale colored mask back to original resolution
        colored = cv2.resize(colored_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        # Side-by-side comparison
        comparison = np.hstack([frame, colored])
        out.write(comparison)
    
    cap.release()
    out.release()
    
    print(f"  ✅ {os.path.basename(output_path)} ({frame_idx} frames)")
    return True


def main():
    input_folder = "datasets/Aerial_Small"
    output_folder = "output/vis_drone_results"
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Find all video files, sorted
    video_files = sorted(glob.glob(os.path.join(input_folder, "*.mp4")))
    
    if not video_files:
        print("No videos found!")
        return
    
    # Check which clips are already done
    already_done = set()
    for f in os.listdir(output_folder):
        if f.endswith("_seg.mp4"):
            # Extract clip name: traffic_clip_01_seg.mp4 -> traffic_clip_01
            stem = f.replace("_seg.mp4", "")
            already_done.add(stem)
    
    remaining = []
    for v in video_files:
        stem = Path(v).stem
        if stem not in already_done:
            remaining.append(v)
    
    total = len(video_files)
    done_count = len(already_done)
    
    print("=" * 60)
    print("QUASAR Fast Batch Segmentation")
    print("=" * 60)
    print(f"Input:  {input_folder} ({total} clips)")
    print(f"Output: {output_folder}")
    print(f"Already done: {done_count}")
    print(f"Remaining: {len(remaining)}")
    print(f"Processing at 480px width for speed")
    print("=" * 60)
    
    for i, vid in enumerate(remaining):
        clip_name = Path(vid).stem
        out_name = f"{clip_name}_seg.mp4"
        out_path = os.path.join(output_folder, out_name)
        
        print(f"\n[{done_count + i + 1}/{total}] Processing: {clip_name}")
        process_clip_fast(vid, out_path)
    
    # Final summary
    final_count = len([f for f in os.listdir(output_folder) if f.endswith("_seg.mp4")])
    print(f"\n{'=' * 60}")
    print(f"DONE! {final_count}/{total} clips segmented.")
    print(f"Output folder: {output_folder}")
    print("=" * 60)


if __name__ == "__main__":
    main()
