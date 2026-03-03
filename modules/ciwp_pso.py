"""
Chaos-Inertia-Weight Particle Swarm Optimization (CIWP-PSO) Module for QUASAR
Quantum-inspired optimization for satellite image segmentation
"""

import numpy as np
from typing import Callable, Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class Particle:
    """Represents a particle in the swarm."""
    position: np.ndarray
    velocity: np.ndarray
    best_position: np.ndarray
    best_fitness: float


class CIWP_PSO:
    """
    Chaos-Inertia-Weight Particle Swarm Optimization.
    
    Key Features:
    - Chaos-based particle initialization using logistic map
    - Adaptive inertia weight for exploration-exploitation balance
    - Fitness function based on segmentation quality metrics
    
    Mathematical Foundation:
    - Logistic Map: x_{n+1} = 4 * x_n * (1 - x_n)
    - Inertia Weight: w = w_max - (w_max - w_min) * (t / T_max)
    - Velocity Update: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
    - Position Update: x = x + v
    """
    
    def __init__(self,
                 n_particles: int = 30,
                 n_clusters: int = 4,
                 max_iterations: int = 100,
                 w_max: float = 0.9,
                 w_min: float = 0.4,
                 c1: float = 2.0,
                 c2: float = 2.0,
                 v_max: float = 0.5,
                 chaos_iterations: int = 100):
        """
        Initialize CIWP-PSO optimizer.
        
        Args:
            n_particles: Number of particles in swarm
            n_clusters: Number of segmentation clusters (thresholds = n_clusters - 1)
            max_iterations: Maximum optimization iterations
            w_max: Maximum inertia weight
            w_min: Minimum inertia weight
            c1: Cognitive coefficient (personal best attraction)
            c2: Social coefficient (global best attraction)
            v_max: Maximum velocity
            chaos_iterations: Iterations for chaos sequence generation
        """
        self.n_particles = n_particles
        self.n_clusters = n_clusters
        self.n_thresholds = n_clusters - 1  # Number of threshold values to optimize
        self.max_iterations = max_iterations
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
        self.chaos_iterations = chaos_iterations
        
        self.particles: List[Particle] = []
        self.global_best_position: Optional[np.ndarray] = None
        self.global_best_fitness: float = float('-inf')
        self.fitness_history: List[float] = []
        
    def logistic_map(self, x: float, n: int) -> np.ndarray:
        """
        Generate chaotic sequence using logistic map.
        
        The logistic map equation: x_{n+1} = 4 * x_n * (1 - x_n)
        
        Args:
            x: Initial value (0 < x < 1, x != 0.25, 0.5, 0.75)
            n: Length of sequence
            
        Returns:
            Chaotic sequence of length n
        """
        sequence = np.zeros(n)
        sequence[0] = x
        for i in range(1, n):
            sequence[i] = 4 * sequence[i-1] * (1 - sequence[i-1])
        return sequence
    
    def chaos_initialization(self) -> List[np.ndarray]:
        """
        Initialize particle positions using chaotic sequences.
        
        This provides better coverage of the search space compared
        to uniform random initialization.
        
        Returns:
            List of initial positions for all particles
        """
        positions = []
        
        for i in range(self.n_particles):
            # Generate initial seed for each particle
            seed = 0.1 + 0.8 * (i / self.n_particles)  # Spread seeds across (0.1, 0.9)
            if seed in [0.25, 0.5, 0.75]:
                seed += 0.01
                
            # Generate chaotic sequence
            chaos_seq = self.logistic_map(seed, self.chaos_iterations + self.n_thresholds)
            
            # Use last n_thresholds values as initial position
            position = np.sort(chaos_seq[-self.n_thresholds:])
            positions.append(position)
            
        return positions
    
    def get_inertia_weight(self, iteration: int) -> float:
        """
        Calculate adaptive inertia weight.
        
        w = w_max - (w_max - w_min) * (t / T_max)
        
        High w early -> exploration
        Low w later -> exploitation
        
        Args:
            iteration: Current iteration number
            
        Returns:
            Inertia weight for current iteration
        """
        return self.w_max - (self.w_max - self.w_min) * (iteration / self.max_iterations)
    
    def compute_fitness(self, 
                        thresholds: np.ndarray, 
                        image: np.ndarray,
                        histogram: np.ndarray,
                        total_pixels: int) -> float:
        """
        Compute fitness based on Otsu's multi-threshold criterion.
        
        Maximizes inter-class variance (between-class variance).
        
        Fitness = Sum of (n_k / N) * (mu_k - mu_total)^2
        
        Where:
        - n_k: Number of pixels in class k
        - N: Total pixels
        - mu_k: Mean intensity of class k
        - mu_total: Total mean intensity
        
        Args:
            thresholds: Array of threshold values (0-1 range)
            image: Input image (normalized)
            histogram: Image histogram
            total_pixels: Total number of pixels
            
        Returns:
            Fitness value (higher is better)
        """
        # Convert thresholds to intensity levels (0-255)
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
            
            # Class probability
            class_prob = np.sum(histogram[low:high]) / total_pixels
            
            if class_prob > 0:
                # Class mean
                class_mean = np.sum(histogram[low:high] * np.arange(low, high)) / (class_prob * total_pixels)
                
                # Add to inter-class variance
                inter_class_variance += class_prob * (class_mean - total_mean) ** 2
                
        return inter_class_variance
    
    def compute_segmentation_fitness(self,
                                     thresholds: np.ndarray,
                                     image: np.ndarray) -> float:
        """
        Alternative fitness function using intra-class variance minimization
        and inter-class separation maximization.
        
        Args:
            thresholds: Threshold values (0-1)
            image: Normalized image
            
        Returns:
            Fitness value
        """
        # Segment image based on thresholds
        thresholds = np.sort(thresholds)
        labels = np.zeros_like(image, dtype=int)
        
        for i, thresh in enumerate(thresholds):
            labels[image >= thresh] = i + 1
            
        # Compute intra-class variance (minimize)
        intra_variance = 0
        class_means = []
        
        for label in range(self.n_clusters):
            class_pixels = image[labels == label]
            if len(class_pixels) > 0:
                class_mean = np.mean(class_pixels)
                class_means.append(class_mean)
                intra_variance += np.var(class_pixels) * len(class_pixels)
                
        intra_variance /= image.size
        
        # Compute inter-class separation (maximize)
        if len(class_means) > 1:
            class_means = np.array(class_means)
            inter_separation = np.var(class_means)
        else:
            inter_separation = 0
            
        # Fitness: maximize inter-class separation, minimize intra-class variance
        # Use ratio to balance both objectives
        if intra_variance > 0:
            fitness = inter_separation / (intra_variance + 1e-10)
        else:
            fitness = inter_separation
            
        return fitness
    
    def velocity_update(self, 
                        particle: Particle, 
                        w: float) -> np.ndarray:
        """
        Update particle velocity.
        
        v_{id}^{t+1} = w * v_{id}^t 
                     + c1 * r1 * (p_{id} - x_{id}^t)
                     + c2 * r2 * (g_d - x_{id}^t)
        
        Args:
            particle: Current particle
            w: Current inertia weight
            
        Returns:
            Updated velocity
        """
        r1, r2 = np.random.random(2)
        
        cognitive = self.c1 * r1 * (particle.best_position - particle.position)
        social = self.c2 * r2 * (self.global_best_position - particle.position)
        
        new_velocity = w * particle.velocity + cognitive + social
        
        # Clamp velocity
        new_velocity = np.clip(new_velocity, -self.v_max, self.v_max)
        
        return new_velocity
    
    def position_update(self, 
                        position: np.ndarray, 
                        velocity: np.ndarray) -> np.ndarray:
        """
        Update particle position.
        
        x_{id}^{t+1} = x_{id}^t + v_{id}^{t+1}
        
        Args:
            position: Current position
            velocity: Updated velocity
            
        Returns:
            New position (clamped and sorted)
        """
        new_position = position + velocity
        
        # Clamp to valid range [0, 1]
        new_position = np.clip(new_position, 0.01, 0.99)
        
        # Sort thresholds to maintain order
        new_position = np.sort(new_position)
        
        return new_position
    
    def optimize(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Run CIWP-PSO optimization on an image.
        
        Args:
            image: Input image (normalized to [0, 1])
            
        Returns:
            Tuple of (optimal_thresholds, best_fitness)
        """
        # Ensure image is normalized
        if image.max() > 1:
            image = image / 255.0
            
        # Prepare histogram for fitness computation
        hist_image = (image * 255).astype(np.uint8)
        histogram = np.histogram(hist_image, bins=256, range=(0, 256))[0].astype(float)
        total_pixels = image.size
        
        # Initialize particles using chaos
        initial_positions = self.chaos_initialization()
        
        self.particles = []
        self.global_best_fitness = float('-inf')
        self.fitness_history = []
        
        for pos in initial_positions:
            velocity = np.random.uniform(-0.1, 0.1, self.n_thresholds)
            fitness = self.compute_fitness(pos, image, histogram, total_pixels)
            
            particle = Particle(
                position=pos.copy(),
                velocity=velocity,
                best_position=pos.copy(),
                best_fitness=fitness
            )
            self.particles.append(particle)
            
            if fitness > self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = pos.copy()
        
        # Main optimization loop
        for iteration in range(self.max_iterations):
            w = self.get_inertia_weight(iteration)
            
            for particle in self.particles:
                # Update velocity
                particle.velocity = self.velocity_update(particle, w)
                
                # Update position
                particle.position = self.position_update(particle.position, particle.velocity)
                
                # Evaluate fitness
                fitness = self.compute_fitness(
                    particle.position, image, histogram, total_pixels
                )
                
                # Update personal best
                if fitness > particle.best_fitness:
                    particle.best_fitness = fitness
                    particle.best_position = particle.position.copy()
                    
                # Update global best
                if fitness > self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = particle.position.copy()
            
            self.fitness_history.append(self.global_best_fitness)
            
        return self.global_best_position, self.global_best_fitness
    
    def apply_thresholds(self, 
                         image: np.ndarray, 
                         thresholds: np.ndarray) -> np.ndarray:
        """
        Apply optimized thresholds to segment image.
        
        Args:
            image: Input image (normalized)
            thresholds: Optimized threshold values
            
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


def optimize_frame_segmentation(frame: np.ndarray,
                                 n_clusters: int = 4,
                                 n_particles: int = 30,
                                 max_iterations: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to optimize segmentation for a single frame.
    
    Args:
        frame: Input frame (grayscale, normalized or uint8)
        n_clusters: Number of segmentation classes
        n_particles: Number of PSO particles
        max_iterations: Maximum optimization iterations
        
    Returns:
        Tuple of (segmented_labels, optimal_thresholds)
    """
    optimizer = CIWP_PSO(
        n_particles=n_particles,
        n_clusters=n_clusters,
        max_iterations=max_iterations
    )
    
    optimal_thresholds, _ = optimizer.optimize(frame)
    labels = optimizer.apply_thresholds(frame, optimal_thresholds)
    
    return labels, optimal_thresholds
