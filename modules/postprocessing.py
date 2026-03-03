"""
Post-processing Module for QUASAR
DBSCAN clustering for noise removal and spatial continuity
"""

import numpy as np
from sklearn.cluster import DBSCAN
from scipy import ndimage
from typing import Tuple, Optional
import cv2


def dbscan_noise_removal(labels: np.ndarray,
                          eps: float = 3.0,
                          min_samples: int = 50,
                          use_spatial: bool = True) -> np.ndarray:
    """
    Apply DBSCAN to remove noise clusters and improve spatial continuity.
    
    Args:
        labels: Input label image
        eps: Maximum distance between samples for DBSCAN
        min_samples: Minimum samples to form a cluster
        use_spatial: Include spatial coordinates in clustering
        
    Returns:
        Cleaned label image
    """
    h, w = labels.shape
    
    # Create feature vectors
    if use_spatial:
        # Include spatial coordinates
        xx, yy = np.meshgrid(np.arange(w), np.arange(h))
        features = np.stack([
            labels.flatten() * 10,  # Weight labels heavily
            xx.flatten(),
            yy.flatten()
        ], axis=1)
    else:
        features = labels.reshape(-1, 1)
    
    # Apply DBSCAN
    db = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = db.fit_predict(features)
    
    # Reshape back to image
    cluster_image = cluster_labels.reshape(h, w)
    
    # Handle noise points (labeled -1 by DBSCAN)
    noise_mask = cluster_image == -1
    
    if np.any(noise_mask):
        # Replace noise with nearest non-noise label
        from scipy.ndimage import distance_transform_edt
        
        # Find nearest valid label for each noise pixel
        valid_mask = ~noise_mask
        _, nearest_indices = distance_transform_edt(
            noise_mask, 
            return_distances=True, 
            return_indices=True
        )
        
        cleaned = labels.copy()
        noise_points = np.where(noise_mask)
        cleaned[noise_points] = labels[nearest_indices[0][noise_points], 
                                        nearest_indices[1][noise_points]]
        
        return cleaned
    
    return labels


def remove_small_regions(labels: np.ndarray,
                          min_size: int = 100) -> np.ndarray:
    """
    Remove small isolated regions by merging them with neighbors.
    
    Args:
        labels: Input label image
        min_size: Minimum region size in pixels
        
    Returns:
        Label image with small regions removed
    """
    result = labels.copy()
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        # Find connected components for this label
        label_mask = labels == label
        labeled_regions, num_regions = ndimage.label(label_mask)
        
        for region_id in range(1, num_regions + 1):
            region_mask = labeled_regions == region_id
            region_size = np.sum(region_mask)
            
            if region_size < min_size:
                # Find the most common neighboring label
                # Dilate the region to find neighbors
                dilated = ndimage.binary_dilation(region_mask, iterations=2)
                neighbor_mask = dilated & ~region_mask
                
                if np.any(neighbor_mask):
                    neighbor_labels = labels[neighbor_mask]
                    neighbor_labels = neighbor_labels[neighbor_labels != label]
                    
                    if len(neighbor_labels) > 0:
                        # Replace with most common neighbor
                        most_common = np.bincount(neighbor_labels).argmax()
                        result[region_mask] = most_common
    
    return result


def apply_morphological_operations(labels: np.ndarray,
                                    close_size: int = 3,
                                    open_size: int = 3) -> np.ndarray:
    """
    Apply morphological operations for spatial smoothing.
    
    Args:
        labels: Input label image
        close_size: Kernel size for closing operation
        open_size: Kernel size for opening operation
        
    Returns:
        Morphologically processed labels
    """
    result = np.zeros_like(labels)
    unique_labels = np.unique(labels)
    
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_size, close_size)
    )
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (open_size, open_size)
    )
    
    for label in unique_labels:
        mask = (labels == label).astype(np.uint8) * 255
        
        # Closing: fill small holes
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        
        # Opening: remove small protrusions
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
        
        result[opened > 0] = label
    
    return result


def fill_holes(labels: np.ndarray) -> np.ndarray:
    """
    Fill holes within segmented regions.
    
    Args:
        labels: Input label image
        
    Returns:
        Label image with holes filled
    """
    result = labels.copy()
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        mask = labels == label
        filled = ndimage.binary_fill_holes(mask)
        result[filled & ~mask] = label
    
    return result


def smooth_boundaries(labels: np.ndarray,
                       iterations: int = 2) -> np.ndarray:
    """
    Smooth jagged boundaries between regions.
    
    Args:
        labels: Input label image
        iterations: Number of smoothing iterations
        
    Returns:
        Label image with smoothed boundaries
    """
    result = labels.copy()
    
    for _ in range(iterations):
        # For each pixel, check its 3x3 neighborhood
        h, w = result.shape
        new_result = result.copy()
        
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                # Get neighborhood
                neighborhood = result[i-1:i+2, j-1:j+2]
                
                # Find most common label in neighborhood
                labels_counts = np.bincount(neighborhood.flatten())
                most_common = labels_counts.argmax()
                
                # Only change if significantly outnumbered
                current = result[i, j]
                if labels_counts[current] < 3:  # Less than 1/3 of neighbors
                    new_result[i, j] = most_common
        
        result = new_result
    
    return result


def refine_boundaries_with_gradient(labels: np.ndarray,
                                      image: np.ndarray,
                                      gradient_weight: float = 0.5) -> np.ndarray:
    """
    Refine boundaries by aligning with image gradients.
    
    Args:
        labels: Input label image
        image: Original image (for gradient computation)
        gradient_weight: Weight for gradient-based refinement
        
    Returns:
        Gradient-aligned label image
    """
    # Compute image gradient
    if image.max() > 1:
        image = image / 255.0
        
    gx = ndimage.sobel(image, axis=1)
    gy = ndimage.sobel(image, axis=0)
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    
    # Find boundary pixels
    boundary_mask = np.zeros_like(labels, dtype=bool)
    
    for label in np.unique(labels):
        label_mask = labels == label
        eroded = ndimage.binary_erosion(label_mask)
        boundary_mask |= (label_mask & ~eroded)
    
    # For boundary pixels with low gradient, propagate from neighbors
    result = labels.copy()
    
    low_gradient = gradient_magnitude < np.percentile(gradient_magnitude, 25)
    adjust_mask = boundary_mask & low_gradient
    
    if np.any(adjust_mask):
        # Use morphological voting for adjustment
        for i in range(2):
            h, w = result.shape
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if adjust_mask[y, x]:
                        neighborhood = result[y-1:y+2, x-1:x+2]
                        # Weighted by gradient (prefer high gradient neighbors)
                        grad_neighborhood = gradient_magnitude[y-1:y+2, x-1:x+2]
                        
                        # Simple majority vote
                        counts = np.bincount(neighborhood.flatten())
                        result[y, x] = counts.argmax()
    
    return result


def postprocess_segmentation(labels: np.ndarray,
                              image: Optional[np.ndarray] = None,
                              use_dbscan: bool = True,
                              remove_small: bool = True,
                              min_region_size: int = 100,
                              use_morphology: bool = True,
                              use_gradient: bool = False) -> np.ndarray:
    """
    Complete post-processing pipeline.
    
    Args:
        labels: Input segmentation labels
        image: Original image (optional, for gradient-based refinement)
        use_dbscan: Apply DBSCAN noise removal
        remove_small: Remove small isolated regions
        min_region_size: Minimum region size
        use_morphology: Apply morphological operations
        use_gradient: Use gradient-based boundary refinement
        
    Returns:
        Post-processed label image
    """
    result = labels.copy()
    
    if use_dbscan:
        result = dbscan_noise_removal(result)
    
    if remove_small:
        result = remove_small_regions(result, min_region_size)
    
    if use_morphology:
        result = apply_morphological_operations(result)
        result = fill_holes(result)
    
    if use_gradient and image is not None:
        result = refine_boundaries_with_gradient(result, image)
    
    return result
