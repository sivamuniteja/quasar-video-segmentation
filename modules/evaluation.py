"""
Evaluation Module for QUASAR
Performance metrics for satellite video segmentation
"""

import numpy as np
from typing import List, Tuple, Dict
from skimage.metrics import structural_similarity as ssim
import cv2


def compute_psnr(original: np.ndarray, 
                 reconstructed: np.ndarray,
                 max_value: float = 1.0) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).
    
    PSNR = 10 * log10(MAX^2 / MSE)
    
    Higher PSNR indicates better quality.
    
    Args:
        original: Original image
        reconstructed: Reconstructed/segmented image
        max_value: Maximum pixel value
        
    Returns:
        PSNR value in dB
    """
    # Ensure same shape
    if original.shape != reconstructed.shape:
        raise ValueError("Images must have the same shape")
    
    # Normalize if needed
    if original.max() > 1:
        original = original / 255.0
        max_value = 1.0
    if reconstructed.max() > 1:
        reconstructed = reconstructed / 255.0
    
    # Compute MSE
    mse = np.mean((original.astype(float) - reconstructed.astype(float)) ** 2)
    
    if mse == 0:
        return float('inf')
    
    psnr = 10 * np.log10((max_value ** 2) / mse)
    return psnr


def compute_ssim(original: np.ndarray,
                  reconstructed: np.ndarray,
                  win_size: int = 7) -> float:
    """
    Compute Structural Similarity Index (SSIM).
    
    SSIM measures structural similarity between images.
    Range: [-1, 1], where 1 indicates perfect similarity.
    
    Args:
        original: Original image
        reconstructed: Reconstructed/segmented image
        win_size: Window size for SSIM computation
        
    Returns:
        SSIM value
    """
    # Ensure same shape
    if original.shape != reconstructed.shape:
        raise ValueError("Images must have the same shape")
    
    # Convert to uint8 if float
    if original.max() <= 1:
        original = (original * 255).astype(np.uint8)
    if reconstructed.max() <= 1:
        reconstructed = (reconstructed * 255).astype(np.uint8)
    
    # Ensure win_size is odd and smaller than image
    min_dim = min(original.shape[:2])
    if win_size >= min_dim:
        win_size = min_dim - 1
    if win_size % 2 == 0:
        win_size -= 1
    
    return ssim(original, reconstructed, win_size=win_size, data_range=255)


def compute_temporal_stability_index(segmentations: List[np.ndarray]) -> float:
    """
    Compute Temporal Stability Index (TSI).
    
    TSI measures the consistency of segmentation across frames.
    TSI = 1 - mean(frame_difference)
    
    Range: [0, 1], where 1 indicates perfect temporal stability.
    
    Args:
        segmentations: List of segmentation masks
        
    Returns:
        TSI value
    """
    if len(segmentations) < 2:
        return 1.0
    
    differences = []
    
    for i in range(1, len(segmentations)):
        current = segmentations[i]
        previous = segmentations[i - 1]
        
        if current.shape == previous.shape:
            diff = np.sum(current != previous) / current.size
            differences.append(diff)
    
    if not differences:
        return 1.0
    
    mean_difference = np.mean(differences)
    tsi = 1.0 - mean_difference
    
    return tsi


def compute_flicker_index(segmentations: List[np.ndarray]) -> float:
    """
    Compute Flicker Index (FI).
    
    FI measures the degree of temporal flickering in segmentation.
    Lower values indicate less flickering.
    
    Args:
        segmentations: List of segmentation masks
        
    Returns:
        Flicker index value
    """
    if len(segmentations) < 3:
        return 0.0
    
    flicker_scores = []
    
    for i in range(1, len(segmentations) - 1):
        prev_frame = segmentations[i - 1]
        curr_frame = segmentations[i]
        next_frame = segmentations[i + 1]
        
        # Flicker: current differs from both previous and next,
        # but previous and next are similar
        prev_curr_diff = np.sum(prev_frame != curr_frame)
        curr_next_diff = np.sum(curr_frame != next_frame)
        prev_next_diff = np.sum(prev_frame != next_frame)
        
        # If prev-next are similar but current is different from both
        if prev_next_diff < prev_curr_diff and prev_next_diff < curr_next_diff:
            flicker_score = (prev_curr_diff + curr_next_diff - prev_next_diff) / (2 * curr_frame.size)
            flicker_scores.append(flicker_score)
    
    if not flicker_scores:
        return 0.0
    
    return np.mean(flicker_scores)


def compute_segmentation_metrics(labels: np.ndarray,
                                  original_image: np.ndarray) -> Dict[str, float]:
    """
    Compute various segmentation quality metrics.
    
    Args:
        labels: Segmentation label image
        original_image: Original input image
        
    Returns:
        Dictionary of metric names and values
    """
    metrics = {}
    
    # Normalize label image for comparison
    if labels.max() > 0:
        labels_normalized = labels / labels.max()
    else:
        labels_normalized = labels.astype(float)
    
    if original_image.max() > 1:
        original_normalized = original_image / 255.0
    else:
        original_normalized = original_image.astype(float)
    
    # PSNR
    try:
        metrics['psnr'] = compute_psnr(original_normalized, labels_normalized)
    except:
        metrics['psnr'] = 0.0
    
    # SSIM
    try:
        metrics['ssim'] = compute_ssim(
            (original_normalized * 255).astype(np.uint8),
            (labels_normalized * 255).astype(np.uint8)
        )
    except:
        metrics['ssim'] = 0.0
    
    # Intra-class variance
    unique_labels = np.unique(labels)
    intra_variance = 0
    total_pixels = 0
    
    for label in unique_labels:
        class_pixels = original_normalized[labels == label]
        if len(class_pixels) > 0:
            intra_variance += np.var(class_pixels) * len(class_pixels)
            total_pixels += len(class_pixels)
    
    if total_pixels > 0:
        metrics['intra_class_variance'] = intra_variance / total_pixels
    else:
        metrics['intra_class_variance'] = 0.0
    
    # Inter-class separation
    class_means = []
    for label in unique_labels:
        class_pixels = original_normalized[labels == label]
        if len(class_pixels) > 0:
            class_means.append(np.mean(class_pixels))
    
    if len(class_means) > 1:
        metrics['inter_class_separation'] = np.var(class_means)
    else:
        metrics['inter_class_separation'] = 0.0
    
    # Number of segments
    metrics['num_segments'] = len(unique_labels)
    
    return metrics


def compute_video_metrics(original_frames: List[np.ndarray],
                           segmented_frames: List[np.ndarray]) -> Dict[str, float]:
    """
    Compute comprehensive metrics for video segmentation.
    
    Args:
        original_frames: List of original frames
        segmented_frames: List of segmented frames
        
    Returns:
        Dictionary of aggregated metrics
    """
    metrics = {}
    
    # Per-frame metrics
    psnr_values = []
    ssim_values = []
    
    for orig, seg in zip(original_frames, segmented_frames):
        frame_metrics = compute_segmentation_metrics(seg, orig)
        psnr_values.append(frame_metrics['psnr'])
        ssim_values.append(frame_metrics['ssim'])
    
    # Aggregate
    metrics['mean_psnr'] = np.mean([p for p in psnr_values if p != float('inf')])
    metrics['std_psnr'] = np.std([p for p in psnr_values if p != float('inf')])
    metrics['mean_ssim'] = np.mean(ssim_values)
    metrics['std_ssim'] = np.std(ssim_values)
    
    # Temporal metrics
    metrics['temporal_stability_index'] = compute_temporal_stability_index(segmented_frames)
    metrics['flicker_index'] = compute_flicker_index(segmented_frames)
    
    return metrics


def compare_methods(original_frames: List[np.ndarray],
                     results: Dict[str, List[np.ndarray]]) -> Dict[str, Dict[str, float]]:
    """
    Compare different segmentation methods.
    
    Args:
        original_frames: List of original frames
        results: Dictionary mapping method names to segmented frames
        
    Returns:
        Dictionary of metrics for each method
    """
    comparison = {}
    
    for method_name, segmented_frames in results.items():
        comparison[method_name] = compute_video_metrics(
            original_frames, segmented_frames
        )
    
    return comparison


def generate_metrics_report(metrics: Dict[str, Dict[str, float]]) -> str:
    """
    Generate a formatted metrics report.
    
    Args:
        metrics: Dictionary of method names to metrics
        
    Returns:
        Formatted string report
    """
    report = []
    report.append("=" * 60)
    report.append("SEGMENTATION PERFORMANCE METRICS REPORT")
    report.append("=" * 60)
    
    for method_name, method_metrics in metrics.items():
        report.append(f"\nMethod: {method_name}")
        report.append("-" * 40)
        
        for metric_name, value in method_metrics.items():
            if isinstance(value, float):
                report.append(f"  {metric_name}: {value:.4f}")
            else:
                report.append(f"  {metric_name}: {value}")
    
    report.append("\n" + "=" * 60)
    
    return "\n".join(report)
