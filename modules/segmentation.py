"""
Initial Segmentation Module for QUASAR
Handles K-Means clustering and threshold-based segmentation
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from skimage.segmentation import felzenszwalb
from skimage.util import img_as_float


def kmeans_segmentation(frame, n_clusters=4, random_state=42):
    """
    Perform K-Means clustering for initial coarse segmentation.

    Args:
        frame: Input frame (normalized or uint8)
        n_clusters: Number of clusters/segments
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (labels_image, cluster_centers)
    """
    h, w = frame.shape[:2]

    if len(frame.shape) == 2:
        pixels = frame.reshape(-1, 1)
    else:
        pixels = frame.reshape(-1, frame.shape[2])

    pixels = pixels.astype(np.float64)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(pixels)

    labels_image = labels.reshape(h, w)

    return labels_image, kmeans.cluster_centers_


def otsu_threshold_segmentation(frame):
    """
    Apply Otsu's thresholding for binary segmentation.

    Args:
        frame: Input grayscale frame

    Returns:
        Binary segmented image
    """
    if frame.dtype != np.uint8:
        if frame.max() <= 1:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

    _, binary = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def multi_threshold_segmentation(frame, n_thresholds=3):
    """
    Apply multi-level thresholding for segmentation.

    Args:
        frame: Input grayscale frame (normalized to [0, 1])
        n_thresholds: Number of threshold levels

    Returns:
        Segmented image with label values
    """
    if frame.max() > 1:
        frame = frame / 255.0

    thresholds = np.linspace(0, 1, n_thresholds + 1)[1:-1]

    labels = np.zeros_like(frame, dtype=np.uint8)

    for i, thresh in enumerate(thresholds):
        labels[frame > thresh] = i + 1

    return labels


def adaptive_threshold_segmentation(frame, block_size=11, C=2):
    """
    Apply adaptive thresholding for local contrast segmentation.
    Good for satellite images with varying illumination.

    Args:
        frame: Input grayscale frame
        block_size: Size of neighborhood for threshold calculation
        C: Constant subtracted from mean

    Returns:
        Binary segmented image
    """
    if frame.dtype != np.uint8:
        if frame.max() <= 1:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

    return cv2.adaptiveThreshold(
        frame, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, C
    )


def spatial_kmeans_segmentation(frame, n_clusters=4, spatial_weight=0.1):
    """
    K-Means with spatial coordinates for more coherent regions.

    Args:
        frame: Input frame
        n_clusters: Number of clusters
        spatial_weight: Weight for spatial coordinates (0-1)

    Returns:
        Labels image
    """
    h, w = frame.shape[:2]

    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    xx = xx.astype(np.float64) / w
    yy = yy.astype(np.float64) / h

    if frame.max() > 1:
        frame = frame / 255.0

    if len(frame.shape) == 2:
        features = np.stack([
            frame.flatten(),
            xx.flatten() * spatial_weight,
            yy.flatten() * spatial_weight
        ], axis=1)
    else:
        features = np.stack([
            frame[:, :, 0].flatten(),
            frame[:, :, 1].flatten(),
            frame[:, :, 2].flatten(),
            xx.flatten() * spatial_weight,
            yy.flatten() * spatial_weight
        ], axis=1)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)

    return labels.reshape(h, w)


def get_initial_segmentation(frame, method='kmeans', n_clusters=4, **kwargs):
    """
    Get initial coarse segmentation using specified method.

    Args:
        frame: Input preprocessed frame
        method: 'kmeans', 'otsu', 'multi_threshold', 'adaptive', or 'spatial_kmeans'
        n_clusters: Number of clusters (for kmeans methods)
        **kwargs: Additional arguments for specific methods

    Returns:
        Segmentation labels image
    """
    if method == 'kmeans':
        labels, _ = kmeans_segmentation(frame, n_clusters)
        return labels
    elif method == 'otsu':
        return otsu_threshold_segmentation(frame) // 255
    elif method == 'multi_threshold':
        return multi_threshold_segmentation(frame, n_clusters - 1)
    elif method == 'adaptive':
        return adaptive_threshold_segmentation(frame, **kwargs) // 255
    elif method == 'spatial_kmeans':
        return spatial_kmeans_segmentation(frame, n_clusters, **kwargs)
    else:
        raise ValueError(f"Unknown segmentation method: {method}")


def labels_to_colored_mask(labels, colormap=None):
    """
    Convert label image to colored visualization.

    Args:
        labels: Label image
        colormap: Optional list of BGR colors for each label

    Returns:
        Colored mask (BGR)
    """
    unique_labels = np.unique(labels)

    if colormap is None:
        colormap = [
            (34, 139, 34),
            (180, 100, 30),
            (128, 128, 128),
            (60, 180, 230),
            (255, 255, 255),
            (80, 50, 160),
            (0, 200, 255),
            (200, 50, 50),
        ]

    h, w = labels.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)

    for i, label in enumerate(unique_labels):
        mask = labels == label
        colored[mask] = colormap[i % len(colormap)]

    return colored


def graph_segmentation(image, scale=35.0, sigma=0.5, min_size=20,
                       n_clusters=15, spatial_weight=0.05):
    """
    Perform segmentation using Bilateral Filter + Felzenszwalb + Spatially-Aware K-Means.
    Optimized for BALANCED visibility: Distinct cars/particles, coherent trees/buildings.

    Args:
        image: Input image (BGR)
        scale: Controls size of components (35 = balanced detail)
        sigma: Width of Gaussian smoothing kernel
        min_size: Minimum size of components
        n_clusters: Number of final semantic classes (15 = clean palette)
        spatial_weight: Small weight (0.05) to glue coherent objects without merging distinct ones

    Returns:
        Segmentation labels
    """
    h, w = image.shape[:2]

    filtered = cv2.bilateralFilter(image, d=9, sigmaColor=50, sigmaSpace=50)

    image_rgb = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)

    image_float = img_as_float(image_rgb)

    segments = felzenszwalb(image_float, scale=scale, sigma=sigma, min_size=min_size)

    unique_segments = np.unique(segments)
    n_segments = len(unique_segments)

    image_lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)

    segment_features = np.zeros((n_segments, 5), dtype=np.float32)

    for i, seg_label in enumerate(unique_segments):
        mask = segments == seg_label

        mean_color = np.mean(image_lab[mask], axis=0)

        coords = np.argwhere(mask)
        centroid_y = np.mean(coords[:, 0])
        centroid_x = np.mean(coords[:, 1])

        norm_x = (centroid_x / w) * 255.0 * spatial_weight
        norm_y = (centroid_y / h) * 255.0 * spatial_weight

        segment_features[i] = [
            mean_color[0], mean_color[1], mean_color[2],
            norm_x, norm_y
        ]

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    seg_cluster_labels = kmeans.fit_predict(segment_features)

    max_seg_label = np.max(unique_segments)
    lookup = np.zeros(max_seg_label + 1, dtype=int)
    lookup[unique_segments] = seg_cluster_labels

    final_labels = lookup[segments]

    return final_labels


def robust_color_segmentation(image, n_clusters=15, spatial_weight=0.05):
    """
    Perform robust segmentation using Balanced Graph Segmentation.
    Optimized for perfect visibility of particles vs background.

    Args:
        image: Input image (BGR)
        n_clusters: Number of segments (default 15 for visible separation)
        spatial_weight: Small spatial glue (0.05)

    Returns:
        Segmentation labels
    """
    if image is None:
        raise ValueError("Image is None")

    if spatial_weight is None:
        spatial_weight = 0.05

    return graph_segmentation(image, scale=35.0, sigma=0.5, min_size=20,
                              n_clusters=n_clusters, spatial_weight=spatial_weight)
