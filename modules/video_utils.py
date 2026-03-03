"""
Video Utilities Module for QUASAR
Handles video I/O, frame extraction, and video reconstruction
"""

import cv2
import numpy as np
import os
from typing import List, Tuple, Optional


class VideoReader:
    """
    Handles reading satellite video files and extracting frames.
    """
    
    def __init__(self, video_path: str):
        """
        Initialize video reader.
        
        Args:
            video_path: Path to the input video file
        """
        self.video_path = video_path
        self.cap = None
        self.fps = 0
        self.frame_count = 0
        self.width = 0
        self.height = 0
        
    def open(self) -> bool:
        """Open the video file and get properties."""
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {self.video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return True
    
    def extract_frames(self, 
                       sample_rate: int = 1, 
                       max_frames: Optional[int] = None) -> List[np.ndarray]:
        """
        Extract frames from video.
        
        Args:
            sample_rate: Extract every nth frame (default: 1 = all frames)
            max_frames: Maximum number of frames to extract (default: None = all)
            
        Returns:
            List of frames as numpy arrays
        """
        if self.cap is None:
            self.open()
            
        frames = []
        frame_idx = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            if frame_idx % sample_rate == 0:
                frames.append(frame)
                
                if max_frames and len(frames) >= max_frames:
                    break
                    
            frame_idx += 1
            
        return frames
    
    def get_properties(self) -> dict:
        """Get video properties."""
        return {
            'fps': self.fps,
            'frame_count': self.frame_count,
            'width': self.width,
            'height': self.height
        }
    
    def close(self):
        """Release video capture."""
        if self.cap:
            self.cap.release()
            
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class VideoWriter:
    """
    Handles writing segmented frames back to video.
    """
    
    def __init__(self, 
                 output_path: str, 
                 fps: float = 30.0, 
                 frame_size: Tuple[int, int] = None):
        """
        Initialize video writer.
        
        Args:
            output_path: Path for output video
            fps: Frames per second
            frame_size: (width, height) tuple
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.writer = None
        
    def open(self, frame_size: Tuple[int, int] = None):
        """Open the video writer."""
        if frame_size:
            self.frame_size = frame_size
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.output_path, 
            fourcc, 
            self.fps, 
            self.frame_size
        )
        
    def write_frame(self, frame: np.ndarray):
        """Write a single frame to video."""
        if self.writer is None:
            self.open((frame.shape[1], frame.shape[0]))
            
        # Convert grayscale to BGR if needed
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            
        # Ensure uint8 type
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
            
        self.writer.write(frame)
        
    def write_frames(self, frames: List[np.ndarray]):
        """Write multiple frames to video."""
        for frame in frames:
            self.write_frame(frame)
            
    def close(self):
        """Release video writer."""
        if self.writer:
            self.writer.release()
            
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_comparison_video(original_frames: List[np.ndarray],
                           segmented_frames: List[np.ndarray],
                           output_path: str,
                           fps: float = 30.0) -> str:
    """
    Create a side-by-side comparison video.
    
    Args:
        original_frames: List of original frames
        segmented_frames: List of segmented frames
        output_path: Path for output comparison video
        fps: Frames per second
        
    Returns:
        Path to the created video
    """
    if len(original_frames) != len(segmented_frames):
        raise ValueError("Original and segmented frame counts must match")
        
    # Get dimensions
    h, w = original_frames[0].shape[:2]
    
    with VideoWriter(output_path, fps, (w * 2, h)) as writer:
        for orig, seg in zip(original_frames, segmented_frames):
            # Convert to BGR if needed
            if len(orig.shape) == 2:
                orig = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
            if len(seg.shape) == 2:
                seg = cv2.cvtColor(seg, cv2.COLOR_GRAY2BGR)
                
            # Normalize segmented frame for visualization
            if seg.dtype != np.uint8:
                seg = (seg * 255).astype(np.uint8) if seg.max() <= 1 else seg.astype(np.uint8)
                
            # Create side-by-side frame
            comparison = np.hstack([orig, seg])
            writer.write_frame(comparison)
            
    return output_path


def create_synthetic_satellite_video(output_path: str,
                                     num_frames: int = 30,
                                     frame_size: Tuple[int, int] = (640, 480)) -> str:
    """
    Create a synthetic satellite-like video for testing.
    
    Args:
        output_path: Path for output video
        num_frames: Number of frames to generate
        frame_size: (width, height) of frames
        
    Returns:
        Path to created video
    """
    w, h = frame_size
    
    with VideoWriter(output_path, fps=15.0, frame_size=frame_size) as writer:
        for i in range(num_frames):
            # Create synthetic satellite-like image
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Background (land/water simulation)
            frame[:, :] = [45, 65, 45]  # Greenish background (land)
            
            # Add water body (moves slightly)
            water_y = h // 3 + int(10 * np.sin(i * 0.2))
            frame[water_y:water_y + h//4, :] = [80, 50, 30]  # Blue-ish water
            
            # Add urban area (static)
            urban_x, urban_y = w // 4, h // 2
            frame[urban_y:urban_y+100, urban_x:urban_x+150] = [100, 100, 110]
            
            # Add moving cloud
            cloud_x = int((w * 0.3) + (i * 5) % (w * 0.5))
            cv2.circle(frame, (cloud_x, 80), 40, (200, 200, 210), -1)
            cv2.circle(frame, (cloud_x + 30, 90), 35, (210, 210, 220), -1)
            
            # Add some noise
            noise = np.random.randint(-10, 10, frame.shape, dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            writer.write_frame(frame)
            
    return output_path
