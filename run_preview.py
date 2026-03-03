"""
Quick Preview - Process a short preview of a video file.
Usage: python run_preview.py
"""
import os
from main import process_video_file

video_path = "datasets/Real_Traffic/Traffic.mp4"
output_path = "output/traffic_preview.mp4"

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Process only 150 frames (5 seconds at 30fps)
process_video_file(video_path, output_path, n_clusters=15, max_frames=150)
