"""
NUFFT Operator for Radial MRI Reconstruction
Uses torchkbnufft for non-uniform FFT operations

Forward operator: Image space -> k-space (radial sampling)
"""

import torch
import torch.nn as nn
import numpy as np
from torchkbnufft import KbNufft


class RadialNUFFTOperator(nn.Module):
    """
    Non-uniform FFT operator for radial k-space sampling

    This operator converts between:
    - Image space: (batch, coils, height, width) complex images
    - k-space: (batch, coils, n_samples) complex radial samples

    Args:
        im_size: Tuple of (height, width) for image dimensions
        n_coils: Number of coils (default: 1 for single coil)
        device: Device to run computations on
    """

    def __init__(self, im_size, n_coils=1, device='cuda', readout_length=None):
        super().__init__()

        self.im_size = im_size  # (height, width)
        self.n_coils = n_coils
        self.device = device

        # Store readout length for trajectory normalization
        # If not provided, assume it equals image size (square images)
        self.readout_length = readout_length if readout_length is not None else im_size[0]

        # Create NUFFT operator
        # im_size should be (height, width)
        self.nufft_op = KbNufft(im_size=im_size).to(device)

        # Normalization factor for NUFFT operator
        # We use a simple 1/N normalization where N is the number of image pixels
        # This ensures the forward NUFFT has similar scale to standard FFT
        self.norm_factor = 1.0 / np.sqrt(np.prod(im_size))

        # Placeholder for k-space trajectory
        self.ktraj = None  # Will be set via set_trajectory()

        # Placeholder for coil sensitivity maps
        self.coil_sens = None  # Will be set via set_coil_sensitivity()

    def set_trajectory(self, kspace_coords, angles=None):
        """
        Set the k-space sampling trajectory

        Args:
            kspace_coords: (N, 2) numpy array with (kx, ky) coordinates
                          Expected in frequency units: [-R/2, R/2] where R is readout length
            angles: Optional (frames, spokes) numpy array with radial angles
                   (for reference, not directly used in this method)
        """
        # Convert to torch tensor
        kx = torch.from_numpy(kspace_coords[:, 0]).float()
        ky = torch.from_numpy(kspace_coords[:, 1]).float()

        # torchkbnufft expects trajectory in [-pi, pi] range
        # For radial MRI: k-space coords are typically in range [-R/2, R/2]
        # where R is the readout length (number of samples per spoke)
        # Correct normalization: k_normalized = k * (2π / R)

        # CRITICAL FIX: Use readout_length for trajectory normalization
        # The trajectory is generated based on readout length R, not image size
        # This ensures consistency between trajectory generation and NUFFT operator
        kx = kx * (2 * np.pi / self.readout_length)
        ky = ky * (2 * np.pi / self.readout_length)

        # Stack to (2, n_samples) and move to device
        # torchkbnufft expects [dim0, dim1] where dim0 corresponds to image height, dim1 to width
        # Since image is (height, width) and trajectory is (kx, ky), we need [ky, kx] for proper mapping
        # However, if the trajectory generation uses (kx, ky) convention, we should use [kx, ky]
        self.ktraj = torch.stack([kx, ky], dim=0).to(self.device)  # Changed to (kx, ky) order
        self.n_samples = kspace_coords.shape[0]

    def set_coil_sensitivity(self, coil_sens):
        """
        Set coil sensitivity maps for single-coil to multi-coil expansion

        Args:
            coil_sens: Coil sensitivity maps
                      - Numpy array: (n_coils, height, width) complex
                      - Torch tensor: (n_coils, height, width) complex

        Notes:
            - Coil sensitivity maps enable single-coil input with multi-coil output
            - When set, forward() accepts (batch, height, width) or (height, width)
            - Output will be (batch, n_coils, n_samples) or (n_coils, n_samples)
        """
        # Convert to torch tensor if numpy
        if isinstance(coil_sens, np.ndarray):
            coil_sens = torch.from_numpy(coil_sens)

        # Validate shape
        if coil_sens.ndim != 3:
            raise ValueError(f"Coil sensitivity maps must be 3D (n_coils, height, width), got shape {coil_sens.shape}")

        n_coils, h, w = coil_sens.shape

        # Validate against image size
        if (h, w) != self.im_size:
            raise ValueError(f"Coil sensitivity map size {(h, w)} does not match operator image size {self.im_size}")

        # Validate against n_coils
        if n_coils != self.n_coils:
            raise ValueError(f"Number of coils in sensitivity maps ({n_coils}) does not match operator n_coils ({self.n_coils})")

        # Store on device
        self.coil_sens = coil_sens.to(self.device)

    def forward(self, image):
        """
        Forward NUFFT: Image space -> k-space

        Supports two modes:
        1. Multi-coil input (no coil sensitivity): (batch, coils, H, W) -> (batch, coils, n_samples)
        2. Single-coil input (with coil sensitivity): (batch, H, W) -> (batch, coils, n_samples)

        Args:
            image: Complex image tensor
                   - Multi-coil mode: (batch, coils, height, width) or (coils, height, width)
                   - Single-coil mode: (batch, height, width) or (height, width)

        Returns:
            kspace: Complex k-space samples at trajectory points
                   Shape: (batch, coils, n_samples) or (coils, n_samples) or (n_samples,)
        """
        if self.ktraj is None:
            raise ValueError("K-space trajectory not set. Call set_trajectory() first.")

        # Handle different input shapes
        original_shape = image.shape
        needs_reshape = False
        single_coil_mode = False

        # Ensure image is on correct device
        image = image.to(self.device)

        # Determine input mode and reshape to (batch, coils, height, width)
        if len(image.shape) == 2:  # (height, width) - single coil
            if self.coil_sens is None:
                raise ValueError("Single-coil input requires coil sensitivity maps. Call set_coil_sensitivity() first.")
            image = image.unsqueeze(0).unsqueeze(0)  # (1, 1, height, width)
            needs_reshape = True
            single_coil_mode = True

        elif len(image.shape) == 3:
            # Could be (batch, height, width) or (coils, height, width)
            # Determine by checking if coil_sens is set
            if self.coil_sens is not None:
                # Single-coil mode: (batch, height, width)
                image = image.unsqueeze(1)  # (batch, 1, height, width)
                single_coil_mode = True
            else:
                # Multi-coil mode: (coils, height, width)
                image = image.unsqueeze(0)  # (1, coils, height, width)
            needs_reshape = True

        elif len(image.shape) == 4:
            # (batch, coils, height, width) or (batch, 1, height, width)
            if image.shape[1] == 1 and self.coil_sens is not None:
                single_coil_mode = True
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")

        # Apply coil sensitivity expansion if in single-coil mode
        if single_coil_mode:
            # image shape: (batch, 1, height, width)
            # coil_sens shape: (n_coils, height, width)
            # Expand: (batch, 1, H, W) * (1, n_coils, H, W) -> (batch, n_coils, H, W)
            single_coil_image = image.squeeze(1)  # (batch, height, width)

            # Broadcast multiplication: (batch, H, W) * (n_coils, H, W) -> (batch, n_coils, H, W)
            multicoil_image = single_coil_image.unsqueeze(1) * self.coil_sens.unsqueeze(0)
            image = multicoil_image

        # Apply NUFFT
        # ktraj shape: (2, n_samples)
        # image shape: (batch, coils, height, width)
        # output shape: (batch, coils, n_samples)
        kspace = self.nufft_op(image, self.ktraj)

        # Apply normalization for orthogonal scaling
        kspace = kspace * self.norm_factor

        # Reshape back if needed
        if needs_reshape:
            if len(original_shape) == 2:
                kspace = kspace.squeeze(0).squeeze(0)  # (n_samples,)
            elif len(original_shape) == 3:
                kspace = kspace.squeeze(0)  # (coils, n_samples)

        return kspace



