"""
Loss Functions for INR-based MRI Reconstruction

This module contains various loss functions for training INR models:
- Data consistency losses (k-space domain)
- Regularization losses (image domain)
"""

import torch
import torch.nn as nn


class DataConsistencyLoss(nn.Module):
    """
    Data consistency loss in k-space domain

    Computes the difference between predicted and target k-space values
    with various normalization strategies.
    """

    def __init__(self, epsilon=1e-8, huber_delta=1.0):
        """
        Pointwise relative Huber loss for k-space data consistency

        Args:
            epsilon: Small constant to avoid division by zero
            huber_delta: Threshold for Huber loss (delta parameter)
        """
        super().__init__()
        self.epsilon = epsilon
        self.huber_delta = huber_delta

    def forward(self, predicted_kspace, target_kspace):
        """
        Compute pointwise relative Huber loss

        Args:
            predicted_kspace: Predicted k-space values (C, N) or list of (C, N) for multiple frames
            target_kspace: Target k-space values (C, N) or list of (C, N) for multiple frames

        Returns:
            loss: Scalar loss value
        """
        # Handle single frame or multiple frames
        if isinstance(predicted_kspace, list):
            # Multiple frames
            total_loss = 0.0
            for pred, target in zip(predicted_kspace, target_kspace):
                total_loss += self._compute_single_frame_loss(pred, target)
            return total_loss / len(predicted_kspace)
        else:
            # Single frame
            return self._compute_single_frame_loss(predicted_kspace, target_kspace)

    def _compute_single_frame_loss(self, predicted_kspace, target_kspace):
        """
        Compute pointwise relative Huber loss for a single frame

        Formula:
            normalized_error = |pred - target| / sqrt(|target|² + eps)
            huber(x) = 0.5 * x²                    if |x| <= delta
                     = delta * (|x| - 0.5*delta)   if |x| > delta

        Args:
            predicted_kspace: (C, N) complex tensor
            target_kspace: (C, N) complex tensor

        Returns:
            loss: Scalar loss value
        """
        # Compute normalized error magnitude
        error_magnitude = torch.abs(predicted_kspace - target_kspace)
        target_magnitude = torch.sqrt(torch.abs(target_kspace) ** 2 + self.epsilon)
        normalized_error = error_magnitude / target_magnitude

        # Apply Huber loss
        # For |x| <= delta: 0.5 * x²
        # For |x| > delta: delta * (|x| - 0.5*delta)
        abs_error = torch.abs(normalized_error)
        quadratic_mask = abs_error <= self.huber_delta

        # Quadratic part: 0.5 * x²
        quadratic_loss = 0.5 * normalized_error ** 2

        # Linear part: delta * (|x| - 0.5*delta)
        linear_loss = self.huber_delta * (abs_error - 0.5 * self.huber_delta)

        # Combine using mask
        huber_loss = torch.where(quadratic_mask, quadratic_loss, linear_loss)

        return torch.mean(huber_loss)


class TotalVariationLoss(nn.Module):
    """
    Total Variation (TV) regularization for spatial smoothness

    Encourages smooth images by penalizing differences between adjacent pixels.
    """

    def __init__(self):
        super().__init__()

    def forward(self, images):
        """
        Compute TV loss

        Args:
            images: Complex image tensor (T, H, W) or (B, T, H, W)

        Returns:
            loss: Scalar TV loss
        """
        # Get magnitude
        img_magnitude = torch.abs(images)

        # Handle batch dimension
        if img_magnitude.ndim == 4:
            # (B, T, H, W)
            tv_h = torch.abs(img_magnitude[:, :, 1:, :] - img_magnitude[:, :, :-1, :]).mean()
            tv_w = torch.abs(img_magnitude[:, :, :, 1:] - img_magnitude[:, :, :, :-1]).mean()
        elif img_magnitude.ndim == 3:
            # (T, H, W)
            tv_h = torch.abs(img_magnitude[:, 1:, :] - img_magnitude[:, :-1, :]).mean()
            tv_w = torch.abs(img_magnitude[:, :, 1:] - img_magnitude[:, :, :-1]).mean()
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {img_magnitude.shape}")

        return tv_h + tv_w


class TemporalSmoothnessLoss(nn.Module):
    """
    Temporal smoothness regularization

    Encourages smooth temporal evolution by penalizing differences between adjacent frames.
    """

    def __init__(self):
        super().__init__()

    def forward(self, images):
        """
        Compute temporal smoothness loss

        Args:
            images: Complex image tensor (T, H, W) or (B, T, H, W)

        Returns:
            loss: Scalar temporal smoothness loss
        """
        # Get magnitude
        img_magnitude = torch.abs(images)

        # Handle batch dimension
        if img_magnitude.ndim == 4:
            # (B, T, H, W)
            temporal_diff = torch.abs(img_magnitude[:, 1:, :, :] - img_magnitude[:, :-1, :, :]).mean()
        elif img_magnitude.ndim == 3:
            # (T, H, W)
            temporal_diff = torch.abs(img_magnitude[1:, :, :] - img_magnitude[:-1, :, :]).mean()
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {img_magnitude.shape}")

        return temporal_diff


class TemporalLowRankLoss(nn.Module):
    """
    Temporal low-rank regularization using nuclear norm

    Encourages low-rank structure in temporal dimension by penalizing
    the sum of singular values. This is useful for dynamic MRI where
    temporal frames often have redundant information.
    """

    def __init__(self):
        super().__init__()

    def forward(self, images):
        """
        Compute temporal low-rank loss (nuclear norm)

        Args:
            images: Complex image tensor (T, H, W) or (B, T, H, W)

        Returns:
            loss: Nuclear norm of temporal matrix
        """
        # Get magnitude
        img_magnitude = torch.abs(images)

        # Handle batch dimension
        if img_magnitude.ndim == 4:
            # (B, T, H, W) - process each batch item
            batch_loss = 0.0
            for b in range(img_magnitude.shape[0]):
                T, H, W = img_magnitude[b].shape
                temporal_matrix = img_magnitude[b].reshape(T, H * W)
                batch_loss += self._svdvals_safe(temporal_matrix).sum()
            return batch_loss / img_magnitude.shape[0]
        elif img_magnitude.ndim == 3:
            # (T, H, W)
            T, H, W = img_magnitude.shape
            temporal_matrix = img_magnitude.reshape(T, H * W)
            return self._svdvals_safe(temporal_matrix).sum()
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {img_magnitude.shape}")

    @staticmethod
    def _svdvals_safe(matrix):
        """
        Compute singular values with a CPU fallback when the CUDA cusolver
        fails to converge (error code 25, ill-conditioned matrix).
        If the matrix contains non-finite values, return zeros instead.
        """
        # Guard against NaN/Inf from early training instability
        if not torch.isfinite(matrix).all():
            return torch.zeros(min(matrix.shape), device=matrix.device,
                               dtype=matrix.dtype)
        try:
            return torch.linalg.svdvals(matrix)
        except torch._C._LinAlgError:
            # Fall back to CPU — slower but numerically robust
            try:
                return torch.linalg.svdvals(matrix.cpu()).to(matrix.device)
            except torch._C._LinAlgError:
                return torch.zeros(min(matrix.shape), device=matrix.device,
                                   dtype=matrix.dtype)


class NullSpaceDiversityLoss(nn.Module):
    """
    Null-space diversity regularization for multi-decoder ensemble

    Encourages different decoders to produce diverse outputs while maintaining
    data consistency. This is achieved by maximizing the variance/distance
    between decoder outputs in the null space of the data consistency constraint.

    The loss penalizes similarity between decoder outputs, encouraging them to
    explore different solutions in the under-determined inverse problem.
    """

    def __init__(self, diversity_type='variance'):
        """
        Args:
            diversity_type: Type of diversity measure
                - 'variance': Maximize variance across decoders (default)
                - 'pairwise': Minimize pairwise similarity
                - 'determinant': Maximize determinant of output covariance
        """
        super().__init__()
        self.diversity_type = diversity_type

    def forward(self, decoder_outputs):
        """
        Compute diversity loss for multiple decoder outputs

        Args:
            decoder_outputs: Tensor of shape (n_decoders, N, 2) or (n_decoders, T, H, W)
                Multiple outputs from different decoder heads

        Returns:
            loss: Diversity loss (negative, to be minimized)
                  Lower loss = higher diversity
        """
        n_decoders = decoder_outputs.shape[0]

        if n_decoders <= 1:
            # No diversity loss for single decoder
            return torch.tensor(0.0, device=decoder_outputs.device)

        if self.diversity_type == 'variance':
            # Maximize variance across decoders
            # Variance = E[(x - mean)²]
            # We want to maximize this, so penalize LOW variance
            mean_output = decoder_outputs.mean(dim=0, keepdim=True)  # (1, ...)
            variance = torch.mean((decoder_outputs - mean_output) ** 2)
            # Return negative log variance (more stable than inverse)
            # log(variance) is negative when variance < 1
            # -log(variance) penalizes small variance
            return -torch.log(variance + 1e-8)

        elif self.diversity_type == 'pairwise':
            # Minimize pairwise cosine similarity
            # Flatten outputs for each decoder
            flat_outputs = decoder_outputs.reshape(n_decoders, -1)  # (n_decoders, N*2)

            # Normalize to unit vectors
            flat_outputs_norm = flat_outputs / (torch.norm(flat_outputs, dim=1, keepdim=True) + 1e-8)

            # Compute pairwise cosine similarity
            similarity_matrix = torch.mm(flat_outputs_norm, flat_outputs_norm.t())  # (n_decoders, n_decoders)

            # Sum of off-diagonal elements (exclude self-similarity)
            mask = ~torch.eye(n_decoders, dtype=torch.bool, device=decoder_outputs.device)
            pairwise_similarity = similarity_matrix[mask].mean()

            # Return positive similarity (minimizing this increases diversity)
            return pairwise_similarity

        elif self.diversity_type == 'determinant':
            # Maximize determinant of covariance matrix
            # This encourages outputs to span a larger volume in output space
            flat_outputs = decoder_outputs.reshape(n_decoders, -1)  # (n_decoders, N*2)

            # Center the outputs
            mean_output = flat_outputs.mean(dim=0, keepdim=True)
            centered_outputs = flat_outputs - mean_output

            # Compute covariance matrix (n_decoders x n_decoders)
            cov_matrix = torch.mm(centered_outputs, centered_outputs.t()) / centered_outputs.shape[1]

            # Add small regularization for numerical stability
            cov_matrix = cov_matrix + 1e-6 * torch.eye(n_decoders, device=decoder_outputs.device)

            # Compute log determinant (more stable than determinant)
            sign, logdet = torch.linalg.slogdet(cov_matrix)

            # Return negative log determinant (minimizing this maximizes diversity)
            return -logdet

        else:
            raise ValueError(f"Unknown diversity_type: {self.diversity_type}")


class CombinedLoss(nn.Module):
    """
    Combined loss function for INR-based MRI reconstruction

    Uses pointwise relative Huber loss for data consistency with optional regularization.
    """

    def __init__(self,
                 tv_weight=0.0,
                 temporal_weight=0.0,
                 low_rank_weight=0.0,
                 diversity_weight=0.0,
                 diversity_type='variance',
                 epsilon=1e-8,
                 huber_delta=1.0):
        """
        Args:
            tv_weight: Weight for Total Variation regularization (0 = disabled)
            temporal_weight: Weight for temporal smoothness regularization (0 = disabled)
            low_rank_weight: Weight for temporal low-rank regularization (0 = disabled)
            diversity_weight: Weight for null-space diversity regularization (0 = disabled)
            diversity_type: Type of diversity measure ('variance', 'pairwise', 'determinant')
            epsilon: Small constant for numerical stability
            huber_delta: Threshold for Huber loss
        """
        super().__init__()

        self.data_loss = DataConsistencyLoss(epsilon=epsilon, huber_delta=huber_delta)
        self.tv_loss = TotalVariationLoss() if tv_weight > 0 else None
        self.temporal_loss = TemporalSmoothnessLoss() if temporal_weight > 0 else None
        self.low_rank_loss = TemporalLowRankLoss() if low_rank_weight > 0 else None
        self.diversity_loss = NullSpaceDiversityLoss(diversity_type=diversity_type) if diversity_weight > 0 else None

        self.tv_weight = tv_weight
        self.temporal_weight = temporal_weight
        self.low_rank_weight = low_rank_weight
        self.diversity_weight = diversity_weight

    def forward(self, predicted_kspace, target_kspace, images, decoder_outputs=None):
        """
        Compute combined loss

        Args:
            predicted_kspace: Predicted k-space values (list of (C, N) tensors)
            target_kspace: Target k-space values (list of (C, N) tensors)
            images: Reconstructed images (T, H, W) complex tensor
            decoder_outputs: Optional tensor of shape (n_decoders, N, 2) for diversity loss

        Returns:
            loss: Total loss
            loss_dict: Dictionary with individual loss components
        """
        # Data consistency loss
        data_loss = self.data_loss(predicted_kspace, target_kspace)

        # Start with data loss
        total_loss = data_loss
        loss_dict = {'data_loss': data_loss.item()}

        # Add TV regularization if enabled
        if self.tv_loss is not None and self.tv_weight > 0:
            tv_loss = self.tv_loss(images)
            total_loss = total_loss + self.tv_weight * tv_loss
            loss_dict['tv_loss'] = tv_loss.item()

        # Add temporal smoothness if enabled
        if self.temporal_loss is not None and self.temporal_weight > 0:
            temporal_loss = self.temporal_loss(images)
            total_loss = total_loss + self.temporal_weight * temporal_loss
            loss_dict['temporal_loss'] = temporal_loss.item()

        # Add low-rank regularization if enabled
        if self.low_rank_loss is not None and self.low_rank_weight > 0:
            low_rank_loss = self.low_rank_loss(images)
            total_loss = total_loss + self.low_rank_weight * low_rank_loss
            loss_dict['low_rank_loss'] = low_rank_loss.item()

        # Add diversity regularization if enabled (for multi-decoder)
        if self.diversity_loss is not None and self.diversity_weight > 0 and decoder_outputs is not None:
            diversity_loss = self.diversity_loss(decoder_outputs)
            total_loss = total_loss + self.diversity_weight * diversity_loss
            loss_dict['diversity_loss'] = diversity_loss.item()

        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict


# Convenience function for backward compatibility
def compute_data_consistency_loss(predicted_kspace_list, target_kspace_list,
                                   epsilon=1e-8, huber_delta=1.0):
    """
    Compute pointwise relative Huber loss for multiple frames

    Args:
        predicted_kspace_list: List of predicted k-space tensors [(C, N), ...]
        target_kspace_list: List of target k-space tensors [(C, N), ...]
        epsilon: Small constant for numerical stability
        huber_delta: Threshold for Huber loss

    Returns:
        loss: Average loss across all frames
    """
    loss_fn = DataConsistencyLoss(epsilon=epsilon, huber_delta=huber_delta)
    return loss_fn(predicted_kspace_list, target_kspace_list)
