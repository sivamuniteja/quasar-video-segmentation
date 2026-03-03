"""
Simulated Annealing Refinement Module for QUASAR
Refines PSO segmentation results to escape local minima and improve boundaries
"""

import numpy as np
from typing import Callable, Tuple, Optional, List
import math


class SimulatedAnnealing:
    """
    Simulated Annealing for segmentation refinement.
    
    Takes PSO-optimized thresholds as initial solution and refines them
    using the Metropolis criterion to escape local minima.
    
    Mathematical Foundation:
    - Temperature Schedule: T_{k+1} = alpha * T_k
    - Acceptance Probability: P = exp(-deltaE / T)
    - Neighbor Generation: x' = x + epsilon * N(0, 1)
    """
    
    def __init__(self,
                 initial_temp: float = 100.0,
                 final_temp: float = 0.1,
                 cooling_rate: float = 0.95,
                 iterations_per_temp: int = 10,
                 neighbor_scale: float = 0.02):
        """
        Initialize simulated annealing optimizer.
        
        Args:
            initial_temp: Starting temperature
            final_temp: Stopping temperature
            cooling_rate: Temperature decay rate (alpha)
            iterations_per_temp: Number of iterations at each temperature
            neighbor_scale: Scale factor for neighbor generation
        """
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.cooling_rate = cooling_rate
        self.iterations_per_temp = iterations_per_temp
        self.neighbor_scale = neighbor_scale
        
        self.best_solution: Optional[np.ndarray] = None
        self.best_energy: float = float('inf')
        self.energy_history: List[float] = []
        self.temperature_history: List[float] = []
        
    def generate_neighbor(self, 
                          solution: np.ndarray, 
                          temperature: float) -> np.ndarray:
        """
        Generate a neighboring solution.
        
        x' = x + epsilon * N(0, 1)
        
        The perturbation size decreases with temperature.
        
        Args:
            solution: Current solution (threshold values)
            temperature: Current temperature
            
        Returns:
            Neighboring solution
        """
        # Temperature-adaptive perturbation
        adaptive_scale = self.neighbor_scale * (temperature / self.initial_temp)
        
        perturbation = np.random.normal(0, adaptive_scale, solution.shape)
        neighbor = solution + perturbation
        
        # Ensure valid range [0, 1]
        neighbor = np.clip(neighbor, 0.01, 0.99)
        
        # Maintain sorted order for thresholds
        neighbor = np.sort(neighbor)
        
        return neighbor
    
    def acceptance_probability(self, 
                                delta_energy: float, 
                                temperature: float) -> float:
        """
        Calculate Metropolis acceptance probability.
        
        P = exp(-deltaE / T)  if deltaE > 0
        P = 1                  if deltaE <= 0
        
        Args:
            delta_energy: Change in energy (positive = worse)
            temperature: Current temperature
            
        Returns:
            Acceptance probability
        """
        if delta_energy <= 0:
            return 1.0
        return math.exp(-delta_energy / temperature)
    
    def compute_energy(self,
                       thresholds: np.ndarray,
                       image: np.ndarray,
                       histogram: np.ndarray,
                       total_pixels: int) -> float:
        """
        Compute energy (negative of fitness - we want to minimize).
        
        Uses inter-class variance (Otsu criterion) - we want to maximize this,
        so energy = -variance.
        
        Args:
            thresholds: Current threshold values
            image: Input image
            histogram: Image histogram
            total_pixels: Total number of pixels
            
        Returns:
            Energy value (lower is better)
        """
        # Convert thresholds to intensity levels
        thresh_levels = np.clip((thresholds * 255).astype(int), 0, 255)
        thresh_levels = np.sort(thresh_levels)
        
        # Add boundaries
        boundaries = np.concatenate([[0], thresh_levels, [256]])
        
        # Calculate total mean
        total_mean = np.sum(histogram * np.arange(256)) / total_pixels
        
        # Calculate inter-class variance
        inter_class_variance = 0
        
        for i in range(len(boundaries) - 1):
            low, high = boundaries[i], boundaries[i + 1]
            
            class_prob = np.sum(histogram[low:high]) / total_pixels
            
            if class_prob > 0:
                class_mean = np.sum(histogram[low:high] * np.arange(low, high)) / (class_prob * total_pixels)
                inter_class_variance += class_prob * (class_mean - total_mean) ** 2
        
        # Energy is negative variance (we minimize energy = maximize variance)
        return -inter_class_variance
    
    def compute_boundary_energy(self,
                                 thresholds: np.ndarray,
                                 image: np.ndarray,
                                 gradient_magnitude: np.ndarray) -> float:
        """
        Compute energy based on boundary alignment with gradients.
        
        Good thresholds should align with strong edges in the image.
        
        Args:
            thresholds: Threshold values
            image: Normalized image
            gradient_magnitude: Gradient magnitude image
            
        Returns:
            Boundary energy (lower = better alignment)
        """
        thresholds = np.sort(thresholds)
        total_boundary_strength = 0
        
        for thresh in thresholds:
            # Find pixels near this threshold
            near_threshold = np.abs(image - thresh) < 0.05
            
            # Check gradient strength at these locations
            boundary_gradients = gradient_magnitude[near_threshold]
            
            if len(boundary_gradients) > 0:
                total_boundary_strength += np.mean(boundary_gradients)
        
        # Higher gradient at boundaries is better, so return negative
        return -total_boundary_strength
    
    def refine(self,
               initial_solution: np.ndarray,
               image: np.ndarray,
               use_boundary_energy: bool = True) -> Tuple[np.ndarray, float]:
        """
        Refine initial solution using simulated annealing.
        
        Args:
            initial_solution: Initial threshold values (from PSO)
            image: Input image (normalized)
            use_boundary_energy: Include boundary alignment in energy
            
        Returns:
            Tuple of (refined_thresholds, final_energy)
        """
        # Ensure image is normalized
        if image.max() > 1:
            image = image / 255.0
            
        # Prepare histogram
        hist_image = (image * 255).astype(np.uint8)
        histogram = np.histogram(hist_image, bins=256, range=(0, 256))[0].astype(float)
        total_pixels = image.size
        
        # Compute gradient for boundary energy
        gradient_magnitude = None
        if use_boundary_energy:
            # Sobel gradients
            from scipy import ndimage
            gx = ndimage.sobel(image, axis=1)
            gy = ndimage.sobel(image, axis=0)
            gradient_magnitude = np.sqrt(gx**2 + gy**2)
        
        # Initialize
        current_solution = initial_solution.copy()
        current_energy = self.compute_energy(
            current_solution, image, histogram, total_pixels
        )
        
        if use_boundary_energy and gradient_magnitude is not None:
            current_energy += 0.5 * self.compute_boundary_energy(
                current_solution, image, gradient_magnitude
            )
        
        self.best_solution = current_solution.copy()
        self.best_energy = current_energy
        
        self.energy_history = [current_energy]
        self.temperature_history = []
        
        # Annealing loop
        temperature = self.initial_temp
        
        while temperature > self.final_temp:
            self.temperature_history.append(temperature)
            
            for _ in range(self.iterations_per_temp):
                # Generate neighbor
                neighbor = self.generate_neighbor(current_solution, temperature)
                
                # Compute neighbor energy
                neighbor_energy = self.compute_energy(
                    neighbor, image, histogram, total_pixels
                )
                
                if use_boundary_energy and gradient_magnitude is not None:
                    neighbor_energy += 0.5 * self.compute_boundary_energy(
                        neighbor, image, gradient_magnitude
                    )
                
                # Calculate energy difference
                delta_energy = neighbor_energy - current_energy
                
                # Acceptance criterion
                if np.random.random() < self.acceptance_probability(delta_energy, temperature):
                    current_solution = neighbor
                    current_energy = neighbor_energy
                    
                    # Update best
                    if current_energy < self.best_energy:
                        self.best_energy = current_energy
                        self.best_solution = current_solution.copy()
                
                self.energy_history.append(current_energy)
            
            # Cool down
            temperature *= self.cooling_rate
        
        return self.best_solution, self.best_energy
    
    def apply_refined_thresholds(self,
                                  image: np.ndarray,
                                  thresholds: np.ndarray) -> np.ndarray:
        """
        Apply refined thresholds to segment image.
        
        Args:
            image: Input image (normalized)
            thresholds: Refined threshold values
            
        Returns:
            Segmented label image
        """
        if image.max() > 1:
            image = image / 255.0
            
        thresholds = np.sort(thresholds)
        labels = np.zeros_like(image, dtype=np.uint8)
        
        for i, thresh in enumerate(thresholds):
            labels[image >= thresh] = i + 1
            
        return labels


def refine_segmentation(pso_thresholds: np.ndarray,
                        image: np.ndarray,
                        initial_temp: float = 50.0,
                        cooling_rate: float = 0.95,
                        neighbor_scale: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to refine PSO segmentation using simulated annealing.
    
    Args:
        pso_thresholds: Thresholds from PSO optimization
        image: Input image
        initial_temp: Starting temperature
        cooling_rate: Temperature decay rate
        neighbor_scale: Scale for neighbor generation
        
    Returns:
        Tuple of (segmented_labels, refined_thresholds)
    """
    sa = SimulatedAnnealing(
        initial_temp=initial_temp,
        cooling_rate=cooling_rate,
        neighbor_scale=neighbor_scale
    )
    
    refined_thresholds, _ = sa.refine(pso_thresholds, image)
    labels = sa.apply_refined_thresholds(image, refined_thresholds)
    
    return labels, refined_thresholds
