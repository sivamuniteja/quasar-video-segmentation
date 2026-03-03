"""
Preprocessing Module for QUASAR
Handles grayscale conversion, normalization, and image enhancement
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


def convert_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """
    Convert a color frame to grayscale.
    
    Args:
        frame: Input BGR frame
        
    Returns:
        Grayscale frame
    """
    if len(frame.shape) == 2:
        return frame
    if frame.shape[2] == 1:
        return frame.squeeze()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def normalize_frame(frame: np.ndarray, 
                    method: str = 'minmax') -> np.ndarray:
    """
    Normalize frame values to [0, 1] range.
    
    Args:
        frame: Input frame
        method: 'minmax' or 'zscore'
        
    Returns:
        Normalized frame as float64
    """
    frame = frame.astype(np.float64)
    
    if method == 'minmax':
        min_val = frame.min()
        max_val = frame.max()
        if max_val - min_val > 0:
            return (frame - min_val) / (max_val - min_val)
        return frame
    
    elif method == 'zscore':
        mean = frame.mean()
        std = frame.std()
        if std > 0:
            normalized = (frame - mean) / std
            # Rescale to [0, 1]
            return (normalized - normalized.min()) / (normalized.max() - normalized.min())
        return frame
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def apply_histogram_equalization(frame: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to enhance contrast.
    
    Args:
        frame: Input grayscale frame (uint8)
        
    Returns:
        Equalized frame
    """
    if frame.dtype != np.uint8:
        frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
    return cv2.equalizeHist(frame)


def apply_clahe(frame: np.ndarray, 
                clip_limit: float = 2.0, 
                tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Better for satellite imagery with varying illumination.
    
    Args:
        frame: Input grayscale frame
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        CLAHE enhanced frame
    """
    if frame.dtype != np.uint8:
        frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
        
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(frame)


def denoise_frame(frame: np.ndarray, 
                  method: str = 'gaussian',
                  kernel_size: int = 5) -> np.ndarray:
    """
    Apply denoising to frame.
    
    Args:
        frame: Input frame
        method: 'gaussian', 'median', or 'bilateral'
        kernel_size: Size of the filter kernel
        
    Returns:
        Denoised frame
    """
    if method == 'gaussian':
        return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
    elif method == 'median':
        return cv2.medianBlur(frame, kernel_size)
    elif method == 'bilateral':
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
        return cv2.bilateralFilter(frame, kernel_size, 75, 75)
    else:
        raise ValueError(f"Unknown denoising method: {method}")


def preprocess_frame(frame: np.ndarray,
                     to_grayscale: bool = True,
                     normalize: bool = True,
                     enhance_contrast: bool = False,
                     denoise: bool = False) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single frame.
    
    Args:
        frame: Input frame (BGR or grayscale)
        to_grayscale: Convert to grayscale
        normalize: Normalize to [0, 1]
        enhance_contrast: Apply CLAHE
        denoise: Apply Gaussian denoising
        
    Returns:
        Preprocessed frame
    """
    result = frame.copy()
    
    if to_grayscale:
        result = convert_to_grayscale(result)
        
    if denoise:
        result = denoise_frame(result, method='gaussian', kernel_size=3)
        
    if enhance_contrast:
        result = apply_clahe(result)
        
    if normalize:
        result = normalize_frame(result)
        
    return result


def preprocess_video_frames(frames: List[np.ndarray],
                           to_grayscale: bool = True,
                           normalize: bool = True,
                           enhance_contrast: bool = False,
                           denoise: bool = False) -> List[np.ndarray]:
    """
    Preprocess all frames in a video.
    
    Args:
        frames: List of input frames
        to_grayscale: Convert to grayscale
        normalize: Normalize to [0, 1]
        enhance_contrast: Apply CLAHE
        denoise: Apply denoising
        
    Returns:
        List of preprocessed frames
    """
    return [
        preprocess_frame(frame, to_grayscale, normalize, enhance_contrast, denoise)
        for frame in frames
    ]


def compute_frame_difference(frame1: np.ndarray, 
                             frame2: np.ndarray) -> np.ndarray:
    """
    Compute absolute difference between two frames.
    Useful for temporal analysis.
    
    Args:
        frame1: First frame
        frame2: Second frame
        
    Returns:
        Difference frame
    """
    return np.abs(frame1.astype(np.float64) - frame2.astype(np.float64))


def compute_optical_flow_magnitude(frame1: np.ndarray, 
                                   frame2: np.ndarray) -> np.ndarray:
    """
    Compute optical flow magnitude between consecutive frames.
    
    Args:
        frame1: Previous frame (grayscale uint8)
        frame2: Current frame (grayscale uint8)
        
    Returns:
        Flow magnitude map
    """
    # Ensure uint8 format
    if frame1.dtype != np.uint8:
        frame1 = (frame1 * 255).astype(np.uint8) if frame1.max() <= 1 else frame1.astype(np.uint8)
    if frame2.dtype != np.uint8:
        frame2 = (frame2 * 255).astype(np.uint8) if frame2.max() <= 1 else frame2.astype(np.uint8)
        
    flow = cv2.calcOpticalFlowFarneback(
        frame1, frame2, None, 
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return magnitude
