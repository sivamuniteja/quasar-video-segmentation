"""
Generate Sample - Creates a synthetic demo video for testing.
Usage: python generate_sample.py
"""
import cv2
import numpy as np
import os


def create_demo_video(output_path="datasets/Sample/demo.mp4", duration=5, fps=30):
    """
    Creates a synthetic demo video with moving shapes for testing segmentation.

    Args:
        output_path: Path to save the output video
        duration: Duration of the video in seconds
        fps: Frames per second
    """
    folder = os.path.dirname(output_path)
    os.makedirs(folder, exist_ok=True)

    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"Cannot create video: {output_path}")
        return

    frames = duration * fps

    circle_pos = [100, 180]
    circle_dir = [5, 2]
    rect_pos = [500, 100]

    print(f"Generating synthetic video: {output_path}...")
    for i in range(frames):
        frame = np.full((height, width, 3), (200, 200, 200), dtype=np.uint8)

        cv2.rectangle(frame, (0, 250), (width, 360), (50, 50, 50), -1)

        cv2.circle(frame, (int(circle_pos[0]), int(circle_pos[1])), 30, (0, 0, 255), -1)
        circle_pos[0] += circle_dir[0]
        circle_pos[1] += circle_dir[1]

        if circle_pos[0] < 30 or circle_pos[0] > width - 30:
            circle_dir[0] *= -1
        if circle_pos[1] < 30 or circle_pos[1] > 250 - 30:
            circle_dir[1] *= -1

        cv2.rectangle(frame, (rect_pos[0], rect_pos[1]),
                      (rect_pos[0] + 50, rect_pos[1] + 150), (34, 139, 34), -1)

        out.write(frame)

    out.release()
    print(f"Done! Saved {frames} frames to {output_path}")


if __name__ == "__main__":
    create_demo_video()
