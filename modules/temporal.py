"""
Temporal Consistency Module for QUASAR
Enforces smooth segmentation transitions across video frames
"""

import numpy as np
from scipy import ndimage


class TemporalConsistencyEnforcer:
    """
    Enforces temporal consistency across video frames.

    Key Features:
    - Frame-to-frame label consistency checking
    - Temporal penalty for abrupt changes
    - Exponential smoothing for label propagation
    - Segment tracking across frames

    Mathematical Foundation:
    - Temporal Penalty: P_temporal = Sum_{t=1}^{N} ||S_t - S_{t-1}||^2
    - Exponential Smoothing: S'_t = alpha * S_t + (1 - alpha) * S_{t-1}
    - Label Propagation: Weighted voting from neighboring frames
    """

    def __init__(self, alpha=0.7, change_threshold=0.3, temporal_window=3):
        """
        Initialize temporal consistency enforcer.

        Args:
            alpha: Smoothing factor (higher = more weight to current frame)
            change_threshold: Maximum allowed change ratio per frame
            temporal_window: Number of previous frames to consider
        """
        self.alpha = alpha
        self.change_threshold = change_threshold
        self.temporal_window = temporal_window

        self.frame_history = []
        self.threshold_history = []

    def compute_frame_difference(self, current, previous):
        """
        Compute normalized difference between two segmentation masks.

        Args:
            current: Current frame segmentation
            previous: Previous frame segmentation

        Returns:
            Difference ratio (0-1)
        """
        if current.shape != previous.shape:
            return 1.0

        different_pixels = np.sum(current != previous)
        total_pixels = current.size

        return different_pixels / total_pixels

    def compute_temporal_penalty(self, current, previous):
        """
        Compute temporal penalty for segmentation change.

        P_temporal = ||S_t - S_{t-1}||^2 / N

        Args:
            current: Current segmentation
            previous: Previous segmentation

        Returns:
            Temporal penalty value
        """
        diff = (current.astype(float) - previous.astype(float)) ** 2
        return np.mean(diff)

    def apply_exponential_smoothing(self, current, previous):
        """
        Apply exponential smoothing between consecutive frames.

        S'_t = alpha * S_t + (1 - alpha) * S_{t-1}

        For label images, we use weighted voting at pixel level.

        Args:
            current: Current frame segmentation
            previous: Previous frame segmentation

        Returns:
            Smoothed segmentation
        """
        if current.shape != previous.shape:
            return current

        n_labels = max(current.max(), previous.max()) + 1

        h, w = current.shape
        label_scores = np.zeros((h, w, n_labels))

        for label in range(n_labels):
            label_scores[:, :, label] += self.alpha * (current == label)

        for label in range(n_labels):
            label_scores[:, :, label] += (1 - self.alpha) * (previous == label)

        smoothed = np.argmax(label_scores, axis=2).astype(current.dtype)

        return smoothed

    def apply_temporal_window_voting(self, current, frame_history):
        """
        Apply weighted voting from multiple previous frames.

        Args:
            current: Current frame segmentation
            frame_history: List of previous segmentations

        Returns:
            Temporally refined segmentation
        """
        if not frame_history:
            return current

        n_labels = current.max() + 1
        h, w = current.shape

        weights = [1.0]

        for i in range(len(frame_history)):
            weights.append(0.5 ** (i + 1))

        total_weight = sum(weights)
        weights = [wt / total_weight for wt in weights]

        label_votes = np.zeros((h, w, n_labels))

        for label in range(n_labels):
            label_votes[:, :, label] += weights[0] * (current == label)

        for i, prev_frame in enumerate(frame_history):
            if prev_frame.shape == current.shape:
                for label in range(n_labels):
                    label_votes[:, :, label] += weights[i + 1] * (prev_frame == label)

        result = np.argmax(label_votes, axis=2).astype(current.dtype)

        return result

    def detect_large_changes(self, current, previous):
        """
        Detect regions with suspiciously large changes.

        Args:
            current: Current segmentation
            previous: Previous segmentation

        Returns:
            Binary mask of changed regions
        """
        if current.shape != previous.shape:
            return np.zeros(current.shape, dtype=np.uint8)

        change_mask = (current != previous).astype(np.uint8)

        labeled, num_features = ndimage.label(change_mask)

        suspicious_mask = np.zeros_like(change_mask)
        total_pixels = current.size

        for i in range(1, num_features + 1):
            region_size = np.sum(labeled == i)
            if region_size / total_pixels > self.change_threshold:
                suspicious_mask[labeled == i] = 1

        return suspicious_mask

    def propagate_labels(self, current, previous, change_mask):
        """
        Propagate labels from previous frame in suspicious change regions.

        Args:
            current: Current segmentation
            previous: Previous segmentation
            change_mask: Binary mask of suspicious changes

        Returns:
            Corrected segmentation
        """
        result = current.copy()
        result[change_mask == 1] = previous[change_mask == 1]
        return result

    def process_frame(self, current_segmentation, current_thresholds=None):
        """
        Process a single frame with temporal consistency.

        Args:
            current_segmentation: Current frame's segmentation
            current_thresholds: Current frame's threshold values (optional)

        Returns:
            Temporally consistent segmentation
        """
        result = current_segmentation.copy()

        if len(self.frame_history) > 0:
            previous = self.frame_history[-1]

            if result.shape != previous.shape:
                self.frame_history = []
            else:
                difference = self.compute_frame_difference(result, previous)

                if difference > self.change_threshold:
                    result = self.apply_exponential_smoothing(result, previous)

                elif difference > 0.1:
                    result = self.apply_temporal_window_voting(
                        result,
                        self.frame_history[-self.temporal_window:]
                    )

        self.frame_history.append(result.copy())
        if len(self.frame_history) > self.temporal_window:
            self.frame_history.pop(0)

        if current_thresholds is not None:
            self.threshold_history.append(current_thresholds.copy())
            if len(self.threshold_history) > self.temporal_window:
                self.threshold_history.pop(0)

        return result

    def smooth_thresholds(self, current_thresholds):
        """
        Apply temporal smoothing to threshold values.

        Args:
            current_thresholds: Current frame's thresholds

        Returns:
            Smoothed thresholds
        """
        if len(self.threshold_history) == 0:
            return current_thresholds

        weights = [1.0]
        for i in range(len(self.threshold_history)):
            weights.append(0.5 ** (i + 1))

        total_weight = sum(weights)
        weights = [wt / total_weight for wt in weights]

        smoothed = current_thresholds * weights[0]

        for i, prev_thresh in enumerate(reversed(self.threshold_history)):
            if len(prev_thresh) == len(current_thresholds):
                smoothed += prev_thresh * weights[i + 1]

        return np.sort(smoothed)

    def reset(self):
        """Reset frame history for new video processing."""
        self.frame_history = []
        self.threshold_history = []


def apply_temporal_consistency(segmentations, alpha=0.7, change_threshold=0.3):
    """
    Apply temporal consistency to a list of segmentation frames.

    Args:
        segmentations: List of segmentation masks
        alpha: Smoothing factor
        change_threshold: Maximum allowed change ratio

    Returns:
        List of temporally consistent segmentations
    """
    enforcer = TemporalConsistencyEnforcer(
        alpha=alpha,
        change_threshold=change_threshold
    )

    consistent_segmentations = []

    for seg in segmentations:
        consistent = enforcer.process_frame(seg)
        consistent_segmentations.append(consistent)

    return consistent_segmentations


def compute_temporal_stability_index(segmentations):
    """
    Compute the Temporal Stability Index (TSI) for a video segmentation.

    TSI = 1 - (1/N) * Sum_{t=1}^{N} ||S_t - S_{t-1}|| / max_diff

    A value of 1.0 indicates perfect temporal stability.

    Args:
        segmentations: List of segmentation masks

    Returns:
        Temporal Stability Index (0-1)
    """
    if len(segmentations) < 2:
        return 1.0

    total_difference = 0
    n_transitions = len(segmentations) - 1

    for i in range(1, len(segmentations)):
        current = segmentations[i]
        previous = segmentations[i - 1]

        diff = np.sum(current != previous) / current.size
        total_difference += diff

    average_difference = total_difference / n_transitions

    return 1.0 - average_difference
