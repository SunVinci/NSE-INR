"""
Curriculum Learning Scheduler for Hash-encoded INR

Provides percentage-based progressive activation of hash encoding levels.
This design is epoch-count agnostic and works well for hyperparameter tuning.

Three-stage curriculum learning:
  Stage 1 (Stabilization): Train with minimal levels for stable foundation
  Stage 2 (Transition): Gradually activate all levels
  Stage 3 (Fine-tuning): Train with all levels for final optimization
"""

import torch
import torch.nn as nn
import numpy as np


class CurriculumScheduler:
    """
    Three-stage percentage-based curriculum scheduler for progressive hash encoding activation

    This scheduler divides training into three stages:
    1. Stabilization stage: Train with minimal levels (e.g., 1-3 levels)
    2. Transition stage: Gradually activate all levels (smooth progression)
    3. Fine-tuning stage: Train with all levels fully activated

    Args:
        total_levels: Total number of hash encoding levels (L)
        stabilization_end_percent: End of stabilization stage (default: 20)
        transition_end_percent: End of transition stage (default: 70)
        schedule_type: Type of activation schedule ('linear', 'exponential', 'cosine')
        min_active_levels: Number of levels active during stabilization (default: 1)

    Example:
        # Three-stage curriculum: 0-20% stabilize, 20-70% transition, 70-100% fine-tune
        scheduler = CurriculumScheduler(
            total_levels=12,
            stabilization_end_percent=20,
            transition_end_percent=70,
            schedule_type='linear',
            min_active_levels=1
        )

        # During training
        for epoch in range(total_epochs):
            progress = epoch / total_epochs * 100
            level_weights = scheduler.get_level_weights(progress)
    """

    def __init__(
        self,
        total_levels,
        stabilization_end_percent=20,
        transition_end_percent=70,
        schedule_type='linear',
        min_active_levels=1
    ):
        self.total_levels = total_levels
        self.stabilization_end = stabilization_end_percent
        self.transition_end = transition_end_percent
        self.schedule_type = schedule_type
        self.min_active_levels = min_active_levels

        # Validate parameters
        assert 0 < stabilization_end_percent < transition_end_percent <= 100, \
            f"Invalid stage percentages: stabilization_end={stabilization_end_percent}, " \
            f"transition_end={transition_end_percent}"
        assert 1 <= min_active_levels <= total_levels, \
            f"min_active_levels must be in [1, {total_levels}]"

    def get_level_weights(self, progress_percent):
        """
        Get soft weights for each hash encoding level based on training progress

        Args:
            progress_percent: Training progress in percentage (0-100)

        Returns:
            weights: Tensor of shape (total_levels,) with values in [0, 1]
        """
        # Determine which stage we're in
        if progress_percent <= self.stabilization_end:
            # Stage 1: Stabilization - only min_active_levels are active
            active_levels = float(self.min_active_levels)

        elif progress_percent <= self.transition_end:
            # Stage 2: Transition - gradually activate from min to all levels
            # Normalize progress within transition stage
            transition_progress = (progress_percent - self.stabilization_end) / \
                                 (self.transition_end - self.stabilization_end)

            # Apply schedule function
            if self.schedule_type == 'linear':
                schedule_value = transition_progress
            elif self.schedule_type == 'exponential':
                # Exponential: slow start, fast end
                schedule_value = transition_progress ** 2
            elif self.schedule_type == 'cosine':
                # Cosine: smooth acceleration and deceleration
                schedule_value = (1 - np.cos(transition_progress * np.pi)) / 2
            else:
                raise ValueError(f"Unknown schedule_type: {self.schedule_type}")

            # Map to active levels
            active_levels = self.min_active_levels + \
                           (self.total_levels - self.min_active_levels) * schedule_value

        else:
            # Stage 3: Fine-tuning - all levels are active
            active_levels = float(self.total_levels)

        # Create soft weights for each level
        weights = torch.zeros(self.total_levels)

        for level in range(self.total_levels):
            if level < int(active_levels):
                # Fully active
                weights[level] = 1.0
            elif level == int(active_levels):
                # Partially active (smooth transition)
                weights[level] = active_levels - int(active_levels)
            else:
                # Not yet active
                weights[level] = 0.0

        return weights

    def get_active_level_count(self, progress_percent):
        """
        Get the number of active levels (for logging/visualization)

        Args:
            progress_percent: Training progress in percentage (0-100)

        Returns:
            active_count: Number of active levels (float)
        """
        weights = self.get_level_weights(progress_percent)
        return weights.sum().item()

    def get_current_stage(self, progress_percent):
        """
        Get the current training stage

        Args:
            progress_percent: Training progress in percentage (0-100)

        Returns:
            stage_name: 'stabilization', 'transition', or 'fine-tuning'
        """
        if progress_percent <= self.stabilization_end:
            return 'stabilization'
        elif progress_percent <= self.transition_end:
            return 'transition'
        else:
            return 'fine-tuning'

    def get_config(self):
        """Get scheduler configuration as dictionary"""
        return {
            'total_levels': self.total_levels,
            'stabilization_end_percent': self.stabilization_end,
            'transition_end_percent': self.transition_end,
            'schedule_type': self.schedule_type,
            'min_active_levels': self.min_active_levels
        }


class ProgressiveHashINR_MRI(nn.Module):
    """
    Hash-encoded INR with three-stage curriculum learning support

    This is a wrapper around HashINR_MRI that adds progressive activation
    of hash encoding levels during training.

    Three-stage training:
    1. Stabilization: Train with minimal levels for stable foundation
    2. Transition: Gradually activate all levels
    3. Fine-tuning: Train with all levels for final optimization

    Usage:
        # Create model with curriculum scheduler
        model = ProgressiveHashINR_MRI(
            L=12, F=8, log2T=20, N_min=4, b=1.5,
            enable_curriculum=True,
            stabilization_end_percent=20,
            transition_end_percent=70,
            curriculum_schedule='linear'
        )

        # During training
        for epoch in range(total_epochs):
            progress = epoch / total_epochs * 100
            model.set_curriculum_progress(progress)

            # Forward pass will use progressive activation
            output = model(coords)
    """

    def __init__(
        self,
        # Hash encoding parameters
        L=12, F=8, log2T=20, N_min=4, b=1.5,
        # MLP parameters
        n_hidden_layers=3,
        n_hidden_features=64,
        # Multi-decoder parameters
        n_decoders=1,
        # Other parameters
        n_frames=20,
        output_scale=0.1,
        # Curriculum learning parameters
        enable_curriculum=True,
        stabilization_end_percent=20,
        transition_end_percent=70,
        curriculum_schedule='linear',
        curriculum_min_levels=1
    ):
        super().__init__()

        # Import here to avoid circular dependency
        from models.hash_inr_mri import HashINR_MRI

        # Create base model
        self.base_model = HashINR_MRI(
            L=L, F=F, log2T=log2T, N_min=N_min, b=b,
            n_hidden_layers=n_hidden_layers,
            n_hidden_features=n_hidden_features,
            n_decoders=n_decoders,
            n_frames=n_frames,
            output_scale=output_scale
        )

        # Curriculum learning setup
        self.enable_curriculum = enable_curriculum

        if enable_curriculum:
            self.curriculum_scheduler = CurriculumScheduler(
                total_levels=L,
                stabilization_end_percent=stabilization_end_percent,
                transition_end_percent=transition_end_percent,
                schedule_type=curriculum_schedule,
                min_active_levels=curriculum_min_levels
            )
        else:
            self.curriculum_scheduler = None

        # Current level weights (will be updated during training)
        self.register_buffer('level_weights', torch.ones(L))

        # Store parameters
        self.L = L
        self.F = F
        self.n_decoders = self.base_model.n_decoders  # Forward n_decoders attribute

    def set_curriculum_progress(self, progress_percent):
        """
        Update curriculum progress

        Args:
            progress_percent: Training progress in percentage (0-100)
        """
        if self.enable_curriculum and self.curriculum_scheduler is not None:
            weights = self.curriculum_scheduler.get_level_weights(progress_percent)
            self.level_weights = weights.to(self.level_weights.device)

    def forward(self, coords):
        """
        Forward pass with progressive hash encoding activation

        Args:
            coords: Input coordinates (N, 3)

        Returns:
            If n_decoders=1: output (N, 2)
            If n_decoders>1: output (n_decoders, N, 2)
        """
        coords = coords.float().contiguous()

        # Get hash encoding
        encoded = self.base_model.encoding(coords)  # (N, L*F)

        # Apply level weights if curriculum learning is enabled
        if self.enable_curriculum and self.training:
            # Reshape to (N, L, F)
            encoded_reshaped = encoded.view(-1, self.L, self.F)

            # Apply weights: (N, L, F) * (L, 1) -> (N, L, F)
            level_weights_expanded = self.level_weights.view(1, self.L, 1)
            encoded_weighted = encoded_reshaped * level_weights_expanded

            # Reshape back to (N, L*F)
            encoded = encoded_weighted.view(-1, self.L * self.F)

        # Pass through MLP decoder(s)
        if self.n_decoders == 1:
            # Single decoder
            output = self.base_model.network(encoded)
            output = output * self.base_model.output_scale
        else:
            # Multiple decoders
            outputs = torch.stack([
                decoder(encoded) * self.base_model.output_scale
                for decoder in self.base_model.decoders
            ], dim=0)  # (n_decoders, N, 2)
            output = outputs

        return output

    def get_complex_output(self, coords):
        """Get complex-valued output"""
        output = self.forward(coords)
        real = output[:, 0]
        imag = output[:, 1]
        return torch.complex(real, imag)

    def get_curriculum_info(self):
        """Get current curriculum learning status"""
        if not self.enable_curriculum:
            return {'enabled': False}

        active_levels = self.level_weights.sum().item()
        return {
            'enabled': True,
            'active_levels': active_levels,
            'total_levels': self.L,
            'level_weights': self.level_weights.cpu().numpy().tolist(),
            'scheduler_config': self.curriculum_scheduler.get_config()
        }

    def get_parameters_count(self):
        """Get total number of trainable parameters"""
        return self.base_model.get_parameters_count()

    def get_hash_config_summary(self):
        """Get hash encoding configuration summary"""
        return self.base_model.get_hash_config_summary()
