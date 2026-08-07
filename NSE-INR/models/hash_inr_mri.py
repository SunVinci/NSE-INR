"""
Hash-encoded INR for MRI Reconstruction with Radial Sampling
Uses tiny-cuda-nn for efficient hash encoding and MLP
Input: (x, y, t) coordinates in image space
Output: Complex-valued image domain values
Training: Uses k-space radial sampling data
"""

import torch
import torch.nn as nn
import tinycudann as tcnn


class HashINR_MRI(nn.Module):
    """
    Hash-encoded Implicit Neural Representation for MRI reconstruction

    This model learns the image representation in image space (x, y, t),
    but is trained using k-space radial sampling data.

    Hash Encoding Parameters (5 core parameters):
        L (n_levels): Number of multi-resolution levels (default: 16)
        F (n_features_per_level): Feature dimension per level (default: 2)
        log2T (log2_hashmap_size): Log2 of hash table size (default: 19)
        N_min (base_resolution): Minimum resolution (coarsest level) (default: 16)
        b (per_level_scale): Growth factor between levels (default: computed from N_max)

        Alternative: N_max (finest_resolution) can be specified instead of b

    MLP Parameters:
        n_hidden_layers: Number of hidden layers in MLP (default: 3)
        n_hidden_features: Hidden layer width (default: 64)

    Other Parameters:
        n_frames: Number of time frames (default: 20)
        output_scale: Output scaling factor (default: 0.1)
    """

    def __init__(
        self,
        # Hash encoding: 5 core parameters (using standard notation)
        L=None,                      # Number of levels (alias for n_levels)
        F=None,                      # Features per level (alias for n_features_per_level)
        log2T=None,                  # Log2 hash table size (alias for log2_hashmap_size)
        N_min=None,                  # Minimum resolution (alias for base_resolution)
        b=None,                      # Growth factor (alias for per_level_scale)
        N_max=None,                  # Maximum resolution (alias for finest_resolution)

        # Backward compatibility: old parameter names
        n_levels=16,
        n_features_per_level=2,
        log2_hashmap_size=19,
        base_resolution=16,
        finest_resolution=512,
        per_level_scale=None,

        # MLP parameters
        n_hidden_layers=3,
        n_hidden_features=64,

        # Multi-decoder parameters (for uncertainty estimation)
        n_decoders=1,            # Number of decoder heads (1=standard, >1=multi-decoder)

        # Other parameters
        n_frames=20,
        output_scale=0.1,
    ):
        super().__init__()

        # Parameter resolution: prefer new notation (L, F, log2T, N_min, b)
        # If new notation is provided, use it; otherwise fall back to old notation
        L = L if L is not None else n_levels
        F = F if F is not None else n_features_per_level
        log2T = log2T if log2T is not None else log2_hashmap_size
        N_min = N_min if N_min is not None else base_resolution

        # Handle growth factor b
        # Priority: b > per_level_scale > computed from N_max/finest_resolution
        if b is not None:
            # Directly specified growth factor
            growth_factor = b
            N_max_computed = N_min * (b ** (L - 1))
        elif per_level_scale is not None:
            # Old parameter name
            growth_factor = per_level_scale
            N_max_computed = N_min * (per_level_scale ** (L - 1))
        else:
            # Compute from N_max (finest_resolution)
            N_max_value = N_max if N_max is not None else finest_resolution
            growth_factor = (N_max_value / N_min) ** (1.0 / (L - 1))
            N_max_computed = N_max_value

        # Hash encoding configuration
        encoding_config = {
            "otype": "HashGrid",
            "n_levels": L,
            "n_features_per_level": F,
            "log2_hashmap_size": log2T,
            "base_resolution": N_min,
            "per_level_scale": growth_factor,
        }

        # MLP network configuration
        network_config = {
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "None",
            "n_neurons": n_hidden_features,
            "n_hidden_layers": n_hidden_layers,
        }

        # Create the hash encoding module
        self.encoding = tcnn.Encoding(
            n_input_dims=3,  # (x, y, t)
            encoding_config=encoding_config,
        )

        # Create multiple MLP decoder heads (shared encoding)
        self.n_decoders = n_decoders
        if n_decoders == 1:
            # Single decoder: original behavior
            self.network = tcnn.Network(
                n_input_dims=self.encoding.n_output_dims,
                n_output_dims=2,  # Complex value (real + imaginary)
                network_config=network_config,
            )
            self.decoders = None
        else:
            # Multiple decoders: create a list of independent MLP heads
            self.network = None
            self.decoders = nn.ModuleList([
                tcnn.Network(
                    n_input_dims=self.encoding.n_output_dims,
                    n_output_dims=2,  # Complex value (real + imaginary)
                    network_config=network_config,
                )
                for _ in range(n_decoders)
            ])

            # Add small random perturbation to each decoder's parameters
            # to ensure different initializations
            for decoder_idx, decoder in enumerate(self.decoders):
                # Add a small random noise to break symmetry
                with torch.no_grad():
                    for param in decoder.parameters():
                        # Add noise proportional to parameter magnitude
                        noise = torch.randn_like(param) * 0.01 * (decoder_idx + 1)
                        param.add_(noise)

        # 固定的输出缩放因子（不参与梯度更新）
        # 用于将网络输出缩放到合适的幅度范围
        # 这样网络可以专注于学习图像结构，而不是绝对幅度
        self.register_buffer('output_scale', torch.tensor(output_scale))

        # Store configuration (using standard notation)
        self.L = L                              # Number of levels
        self.F = F                              # Features per level
        self.log2T = log2T                      # Log2 hash table size
        self.N_min = N_min                      # Minimum resolution
        self.b = growth_factor                  # Growth factor
        self.N_max = N_max_computed             # Maximum resolution (computed)

        # Also store old names for backward compatibility
        self.n_levels = L
        self.n_features_per_level = F
        self.log2_hashmap_size = log2T
        self.base_resolution = N_min
        self.finest_resolution = N_max_computed
        self.per_level_scale = growth_factor
        self.n_frames = n_frames

    def get_hash_config_summary(self):
        """
        Get a summary of the hash encoding configuration

        Returns:
            dict: Configuration summary with both standard and old notation
        """
        return {
            # Standard notation (L, F, log2T, N_min, b, N_max)
            'L (levels)': self.L,
            'F (features_per_level)': self.F,
            'log2T (hash_table_size)': self.log2T,
            'N_min (min_resolution)': self.N_min,
            'b (growth_factor)': f'{self.b:.4f}',
            'N_max (max_resolution)': f'{self.N_max:.1f}',

            # Computed values
            'Total hash entries': 2 ** self.log2T,
            'Total feature dims': self.L * self.F,
            'Hash memory (MB)': (2 ** self.log2T) * self.F * self.L * 4 / (1024**2),
        }

    def forward(self, coords):
        """
        Forward pass in image space

        Args:
            coords: Input coordinates of shape (N, 3) where N is batch size
                    Coordinates should be normalized to [0, 1]
                    Format: (x, y, t)

        Returns:
            If n_decoders=1: Tensor of shape (N, 2)
                [:, 0] = real part
                [:, 1] = imaginary part
            If n_decoders>1: Tensor of shape (n_decoders, N, 2)
                Multiple outputs from different decoder heads
        """
        coords = coords.float().contiguous()
        encoded = self.encoding(coords)  # Shared encoding

        if self.n_decoders == 1:
            # Single decoder: original behavior
            output = self.network(encoded)
            output = output * self.output_scale
            return output
        else:
            # Multiple decoders: stack outputs from all heads
            outputs = torch.stack([
                decoder(encoded) * self.output_scale
                for decoder in self.decoders
            ], dim=0)  # Shape: (n_decoders, N, 2)
            return outputs

    def get_complex_output(self, coords):
        """
        Get complex-valued output as torch.complex64

        Args:
            coords: Input coordinates of shape (N, 3)

        Returns:
            complex_output: Complex tensor of shape (N,)
        """
        output = self.forward(coords)
        real = output[:, 0]
        imag = output[:, 1]
        return torch.complex(real, imag)

    def get_parameters_count(self):
        """Get total number of trainable parameters"""
        encoding_params = sum(p.numel() for p in self.encoding.parameters())

        if self.n_decoders == 1:
            network_params = sum(p.numel() for p in self.network.parameters())
        else:
            network_params = sum(p.numel() for p in self.decoders.parameters())

        return encoding_params + network_params


class RadialMRIDataset:
    """
    Dataset wrapper for radial k-space sampling data from Harvard dataset

    Handles the conversion between:
    - k-space radial samples (kx, ky) organized by frames -> complex values
    - Provides frame information for temporal dimension
    """

    def __init__(self, train_X, train_Y, n_frames, samples_per_frame):
        """
        Args:
            train_X: (N_samples, 2) k-space coordinates (kx, ky), normalized
            train_Y: (N_samples,) complex k-space values
            n_frames: Number of time frames
            samples_per_frame: Number of radial samples per frame
        """
        self.kspace_coords = torch.from_numpy(train_X).float()  # (N, 2)
        self.kspace_values = torch.from_numpy(train_Y)  # (N,) complex
        self.n_frames = n_frames
        self.samples_per_frame = samples_per_frame

        # Create frame indices for each sample
        # Data is organized as [frame0_samples, frame1_samples, ...]
        frame_indices = torch.arange(n_frames).repeat_interleave(samples_per_frame)

        # Handle any remainder samples
        if len(frame_indices) < len(train_X):
            remaining = len(train_X) - len(frame_indices)
            frame_indices = torch.cat([frame_indices, torch.full((remaining,), n_frames-1)])
        elif len(frame_indices) > len(train_X):
            frame_indices = frame_indices[:len(train_X)]

        self.frame_indices = frame_indices

    def get_kspace_data_with_time(self):
        """
        Get k-space coordinates with temporal information

        Returns:
            kspace_coords: (N, 2) tensor with (kx, ky)
            frame_indices: (N,) tensor with frame index for each sample
            kspace_values: (N,) complex tensor
        """
        return self.kspace_coords, self.frame_indices, self.kspace_values

    def to(self, device):
        """Move data to device"""
        self.kspace_coords = self.kspace_coords.to(device)
        self.kspace_values = self.kspace_values.to(device)
        self.frame_indices = self.frame_indices.to(device)
        return self


def create_image_coordinate_grid(height, width, n_frames, device='cuda'):
    """
    Create normalized coordinate grid for image space

    Args:
        height: Image height (number of rows)
        width: Image width (number of columns)
        n_frames: Number of time frames
        device: Device to create tensors on

    Returns:
        coords: Coordinate tensor of shape (n_frames*height*width, 3)
                Normalized to [0, 1], format: (x, y, t)

    Note:
        - x corresponds to width (column index)
        - y corresponds to height (row index)
        - meshgrid with 'ij' indexing creates grids of shape (n_frames, height, width)
        - y_grid varies along dimension 1 (height/rows)
        - x_grid varies along dimension 2 (width/columns)
    """
    # Create 1D coordinate arrays
    # x varies along width (columns), y varies along height (rows)
    x_coords = torch.linspace(0, 1, width, device=device)   # width samples
    y_coords = torch.linspace(0, 1, height, device=device)  # height samples
    t_coords = torch.linspace(0, 1, n_frames, device=device)

    # Create meshgrid with 'ij' indexing
    # Output shape for each grid: (n_frames, height, width)
    # - t_grid: constant along height and width, varies along frames
    # - y_grid: varies along height (dim 1), constant along width and frames
    # - x_grid: varies along width (dim 2), constant along height and frames
    t_grid, y_grid, x_grid = torch.meshgrid(t_coords, y_coords, x_coords, indexing='ij')

    # Stack coordinates in (x, y, t) order
    # x_grid shape: (n_frames, height, width) - values increase along width
    # y_grid shape: (n_frames, height, width) - values increase along height
    # t_grid shape: (n_frames, height, width) - values increase along frames
    coords = torch.stack([x_grid, y_grid, t_grid], dim=-1)
    coords = coords.reshape(-1, 3)

    return coords

