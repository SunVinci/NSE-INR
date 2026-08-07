"""
BART-based Ground Truth Generation for Harvard Dataset
Uses BART toolbox with GRASP reconstruction to generate ground truth images
"""

import os
import sys
import numpy as np
from pathlib import Path
from os.path import join

# Add BART Python path for official cfl module
sys.path.insert(0, '/home/sunvinci/bart-0.7.00/python')

# Import BART's official cfl module
import cfl  # type: ignore

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import image processing utilities
from utils.image_processing import BeforeLinRegNormalizer

BART = 'bart'  # Assumes bart is in PATH


class BARTGroundTruthGenerator:
    """
    Generate ground truth images using BART toolbox with GRASP reconstruction

    This class handles:
    1. Fully-sampled reconstruction with inverse NUFFT
    2. Coil sensitivity map estimation
    3. GRASP reconstruction for undersampled data
    """

    def __init__(self, output_dir='./bart_output'):
        """
        Args:
            output_dir: Directory to store BART intermediate files
        """
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def _bart_write(self, array, path):
        """Write array to BART .cfl format"""
        cfl.writecfl(path, array)

    def _bart_read(self, path):
        """Read array from BART .cfl format"""
        return cfl.readcfl(path)

    def _cfl_exists(self, path):
        """Check if .cfl file exists"""
        return Path(str(path) + '.cfl').is_file()

    def prepare_bart_trajectory(self, trajectory):
        """
        Convert trajectory to BART format (matching backup implementation)

        Args:
            trajectory: (frames, spokes, readout, 2 or 3) numpy array with k-space coordinates
                       If 2D (kx, ky), will add kz=0 dimension

        Returns:
            bart_traj: BART trajectory array with shape (3, readout, spokes, 1, ..., frames, ...)
        """
        # trajectory: (frames, spokes, readout, 2 or 3)
        assert trajectory.ndim == 4
        dim = trajectory.shape[-1]
        assert dim in [2, 3], f"Expected 2D or 3D trajectory, got {dim}D"

        # Convert to complex (BART convention from backup)
        measured_points = trajectory + 0j  # (frames, spokes, readout, dim), complex

        # Rearrange dimensions to match backup implementation
        measured_points = np.moveaxis(measured_points, -1, 0)  # (dim, frames, spokes, readout)
        measured_points = np.moveaxis(measured_points, -1, 1)  # (dim, readout, frames, spokes)
        measured_points = np.moveaxis(measured_points, 2, -1)  # (dim, readout, spokes, frames)

        # Add missing z dimension if 2D
        if dim == 2:
            measured_points = np.concatenate(
                (measured_points, np.zeros(measured_points[0:1].shape)),
                axis=0
            )  # (3, readout, spokes, frames)

        # Reshape to BART 16D format
        bart_traj = measured_points[:, :, :, None, None, None, None, None, None, None, :, None, None, None, None, None]

        return bart_traj

    def prepare_bart_data(self, kspace_data):
        """
        Convert k-space data to BART format

        Args:
            kspace_data: (coils, frames, spokes, readout) complex array

        Returns:
            bart_data: BART data array with shape (1, readout, spokes, coils, 1, ..., frames, ...)
        """
        # Rearrange dimensions: (coils, frames, spokes, readout) -> (readout, spokes, coils, frames)
        data = np.moveaxis(kspace_data, -1, 0)  # (readout, coils, frames, spokes)
        data = np.moveaxis(data, -1, 1)  # (readout, spokes, coils, frames)

        # Reshape to BART format: (1, readout, spokes, coils, 1, 1, 1, 1, 1, 1, frames, 1, 1, 1, 1, 1)
        bart_data = data[None, :, :, :, None, None, None, None, None, None, :, None, None, None, None, None]

        return bart_data

    def calculate_inufft_reco(self, traj_path, data_path, output_path, dims=None):
        """
        Calculate inverse NUFFT reconstruction using BART

        Args:
            traj_path: Path to trajectory file (without extension)
            data_path: Path to k-space data file (without extension)
            output_path: Path to output reconstruction file (without extension)
            dims: Optional tuple (dim_x, dim_y, dim_z) for image dimensions

        Returns:
            Reconstructed image array
        """
        str_dim = '' if dims is None else f' -d{dims[0]}:{dims[1]}:{dims[2]}'
        cmd = f'{BART} nufft -i{str_dim} -t {traj_path} {data_path} {output_path}'
        print(f"Running: {cmd}")
        os.system(cmd)

        if self._cfl_exists(output_path):
            return self._bart_read(output_path)
        else:
            raise RuntimeError(f"BART reconstruction failed. Output file {output_path}.cfl not created.")

    def image_fft(self, img_path, kspace_path):
        """
        Convert image domain to k-space using FFT

        Args:
            img_path: Path to image file (without extension)
            kspace_path: Path to output k-space file (without extension)

        Returns:
            K-space array
        """
        cmd = f'{BART} fft -u $(bart bitmask 0 1) {img_path} {kspace_path}'
        print(f"Running: {cmd}")
        os.system(cmd)

        if self._cfl_exists(kspace_path):
            return self._bart_read(kspace_path)
        else:
            raise RuntimeError(f"FFT failed. Output file {kspace_path}.cfl not created.")

    def calculate_coil_sens_simple(self, traj_path, data_path, output_path, dims=None):
        """
        Calculate coil sensitivity maps using simplified workflow (matching backup implementation)

        Workflow:
        1. Inverse NUFFT: non-uniform k-space → image domain
        2. FFT: image domain → uniform k-space
        3. ESPIRiT: uniform k-space → coil sensitivity maps

        Args:
            traj_path: Path to trajectory file (without extension)
            data_path: Path to k-space data file (without extension)
            output_path: Path to output coil sensitivity maps (without extension)
            dims: Image dimensions (default: (414, 414, 1))

        Returns:
            Coil sensitivity maps array
        """
        # Step 1: Reconstruct image from binned data using inverse NUFFT
        temp_img_path = output_path + '_temp_img'
        if not self._cfl_exists(temp_img_path):
            print(f"\n[Step 1/3] Inverse NUFFT: non-uniform k-space → image domain")
            self.calculate_inufft_reco(traj_path, data_path, temp_img_path, dims=dims)

        # Step 2: Convert image to uniform k-space using FFT
        temp_kspace_path = output_path + '_temp_kspace'
        if not self._cfl_exists(temp_kspace_path):
            print(f"\n[Step 2/3] FFT: image domain → uniform k-space")
            self.image_fft(temp_img_path, temp_kspace_path)

        # Step 3: Estimate coil sensitivity maps from uniform k-space using ESPIRiT
        if not self._cfl_exists(output_path):
            print(f"\n[Step 3/3] ESPIRiT: uniform k-space → coil sensitivity maps")
            cmd_ecalib = f'{BART} ecalib -m1 {temp_kspace_path} {output_path}'
            print(f"Running: {cmd_ecalib}")
            os.system(cmd_ecalib)

        if self._cfl_exists(output_path):
            return self._bart_read(output_path)
        else:
            raise RuntimeError(f"Coil sensitivity estimation failed. Output file {output_path}.cfl not created.")

    def calculate_coil_sens(self, traj_path, data_path, output_path, dims=(414, 414, 1)):
        """
        Calculate coil sensitivity maps using BART ecalib (legacy method, kept for compatibility)

        Correct workflow:
        1. Inverse NUFFT: non-uniform k-space → image domain
        2. FFT: image domain → uniform k-space
        3. ESPIRiT: uniform k-space → coil sensitivity maps

        Args:
            traj_path: Path to trajectory file (without extension)
            data_path: Path to k-space data file (without extension)
            output_path: Path to output coil sensitivity maps (without extension)
            dims: Image dimensions (default: (414, 414, 1))

        Returns:
            Coil sensitivity maps array
        """
        # Use simplified method
        return self.calculate_coil_sens_simple(traj_path, data_path, output_path, dims)

    def calculate_grasp_reco(self, traj_path, data_path, csmap_path, output_path, lmbda=0.01, lagrangian=5.0, iters=100):
        """
        Calculate GRASP reconstruction using BART pics

        Args:
            traj_path: Path to trajectory file (without extension)
            data_path: Path to k-space data file (without extension)
            csmap_path: Path to coil sensitivity maps (without extension)
            output_path: Path to output reconstruction (without extension)
            lmbda: Regularization parameter (default: 0.01)
            lagrangian: Step size parameter for optimization (default: 5.0)
            iters: Number of iterations (default: 100)

        Returns:
            GRASP reconstructed image array
        """
        # BART dimension 10 is TIME_DIM - apply TV regularization on time dimension
        # Use bitmask to specify dimension (matches NF-cMRI implementation)
        cmd = f'{BART} pics -R T:$(bart bitmask 10):0:{lmbda} -u{lagrangian} -i{iters} -t {traj_path} {data_path} {csmap_path} {output_path}'
        print(f"Running GRASP: {cmd}")
        os.system(cmd)

        if self._cfl_exists(output_path):
            return self._bart_read(output_path)
        else:
            raise RuntimeError(f"GRASP reconstruction failed. Output file {output_path}.cfl not created.")

    def generate_fully_sampled_ground_truth(self, rad_acquisition, patient_name, image_size=None):
        """
        Generate fully-sampled ground truth using inverse NUFFT

        Args:
            rad_acquisition: SimpleRadialAcquisition object with fully-sampled data
            patient_name: Name for output files
            image_size: Optional tuple (height, width) for reconstruction

        Returns:
            rss_images: RSS reconstruction with shape (N, N, frames)
        """
        print(f"\n{'='*70}")
        print(f"Generating Fully-Sampled Ground Truth for {patient_name}")
        print(f"{'='*70}")

        # Extract data
        kspace_data = rad_acquisition.data  # (coils, frames, spokes, readout)
        trajectory = rad_acquisition.trajs  # (frames, spokes, readout, 2)
        C, T, S, R = kspace_data.shape

        print(f"Data shape: (C={C}, T={T}, S={S}, R={R})")
        print(f"Trajectory shape: {trajectory.shape}")

        # Prepare BART trajectory and data
        print("\nPreparing BART trajectory...")
        bart_traj = self.prepare_bart_trajectory(trajectory)

        print("Preparing BART k-space data...")
        bart_data = self.prepare_bart_data(kspace_data)

        # Save to files
        traj_path = join(self.output_dir, f'{patient_name}-fullacq-traj')
        data_path = join(self.output_dir, f'{patient_name}-fullacq-data')
        reco_path = join(self.output_dir, f'{patient_name}-fullacq-inufft')

        print(f"\nWriting files...")
        self._bart_write(bart_traj, traj_path)
        self._bart_write(bart_data, data_path)

        # Perform inverse NUFFT reconstruction
        print(f"\nPerforming inverse NUFFT reconstruction...")
        dims = (R, R, 1) if image_size is None else (image_size[0], image_size[1], 1)
        multicoil_reco = self.calculate_inufft_reco(traj_path, data_path, reco_path, dims=dims)

        # Extract RSS reconstruction
        print(f"\nExtracting RSS reconstruction...")
        rss_images = self.extract_rss_reconstruction(multicoil_reco)

        print(f"RSS images shape: {rss_images.shape}")
        print(f"RSS magnitude range: [{rss_images.min():.4f}, {rss_images.max():.4f}]")
        print(f"{'='*70}\n")

        return rss_images

    def generate_grasp_reconstruction(self, undersampled_acquisition, patient_name,
                                      lmbda=0.01, lagrangian=5.0, iters=100, image_size=None):
        """
        Generate GRASP reconstruction from undersampled data

        Args:
            undersampled_acquisition: SimpleRadialAcquisition object with undersampled data
            patient_name: Name for output files
            lmbda: Regularization parameter (default: 0.01)
            lagrangian: Step size parameter for optimization (default: 5.0)
            iters: Number of iterations (default: 100)
            image_size: Optional tuple (height, width) for reconstruction

        Returns:
            grasp_images: GRASP reconstruction with shape (N, N, frames)
        """
        print(f"\n{'='*70}")
        print(f"Generating GRASP Reconstruction for {patient_name}")
        print(f"{'='*70}")
        print(f"Parameters: lambda={lmbda}, lagrangian={lagrangian}, iters={iters}")

        # Extract data
        kspace_data = undersampled_acquisition.data  # (coils, frames, spokes, readout)
        trajectory = undersampled_acquisition.trajs  # (frames, spokes, readout, 2)
        C, T, S, R = kspace_data.shape

        print(f"Data shape: (C={C}, T={T}, S={S}, R={R})")
        print(f"Trajectory shape: {trajectory.shape}")

        return self._run_grasp_pipeline(kspace_data, trajectory, patient_name,
                                       lmbda, lagrangian, iters, image_size)

    def _run_grasp_pipeline(self, kspace_data, trajectory, patient_name,
                           lmbda, lagrangian, iters, image_size):
        """
        Internal method to run the complete GRASP pipeline (matching backup implementation)

        Steps:
        1. Estimate coil sensitivity maps from binned data
        2. Run GRASP reconstruction with estimated coil maps
        """
        C, T, S, R = kspace_data.shape

        # Step 1: Estimate coil sensitivity maps
        print("\n[Step 1] Estimating coil sensitivity maps...")
        print("Binning all data to single frame for coil estimation...")

        # Bin all data to single frame (collapse time dimension)
        binned_data = kspace_data.reshape(C, 1, T * S, R)
        binned_trajectory = trajectory.reshape(1, T * S, R, 2)

        print(f"Binned data shape: {binned_data.shape}")
        print(f"Binned trajectory shape: {binned_trajectory.shape}")

        # Prepare BART files for coil estimation
        bart_traj_binned = self.prepare_bart_trajectory(binned_trajectory)
        bart_data_binned = self.prepare_bart_data(binned_data)

        traj_binned_path = join(self.output_dir, f'{patient_name}-1bin-traj')
        data_binned_path = join(self.output_dir, f'{patient_name}-1bin-data')
        csmap_path = join(self.output_dir, f'{patient_name}-csmap')

        self._bart_write(bart_traj_binned, traj_binned_path)
        self._bart_write(bart_data_binned, data_binned_path)

        # Calculate coil sensitivity maps (simplified to match backup)
        dims = (image_size[0], image_size[1], 1) if image_size is not None else (R, R, 1)
        csmaps = self.calculate_coil_sens_simple(traj_binned_path, data_binned_path, csmap_path, dims=dims)
        print(f"Coil sensitivity maps shape: {csmaps.shape}")

        # Step 2: Run GRASP reconstruction
        print("\n[Step 2] Running GRASP reconstruction...")

        # Prepare BART files for GRASP
        bart_traj = self.prepare_bart_trajectory(trajectory)
        bart_data = self.prepare_bart_data(kspace_data)

        traj_path = join(self.output_dir, f'{patient_name}-traj')
        data_path = join(self.output_dir, f'{patient_name}-data')
        grasp_path = join(self.output_dir, f'{patient_name}-grasp')

        self._bart_write(bart_traj, traj_path)
        self._bart_write(bart_data, data_path)

        # Run GRASP reconstruction
        grasp_reco = self.calculate_grasp_reco(traj_path, data_path, csmap_path, grasp_path,
                                               lmbda=lmbda, lagrangian=lagrangian, iters=iters)

        # Extract RSS reconstruction
        print(f"\nExtracting RSS reconstruction...")
        grasp_images = np.squeeze(grasp_reco)  # (N, N, frames)

        print(f"GRASP images shape: {grasp_images.shape}")
        print(f"GRASP magnitude range: [{np.abs(grasp_images).min():.4f}, {np.abs(grasp_images).max():.4f}]")
        print(f"{'='*70}\n")

        return np.abs(grasp_images)

    def extract_rss_reconstruction(self, multicoil_image):
        """
        Extract RSS (Root Sum of Squares) reconstruction from multicoil image

        Args:
            multicoil_image: BART multicoil image

        Returns:
            rss_images: RSS reconstruction with shape (N, N, frames)
        """
        # Squeeze unnecessary dimensions
        im = np.squeeze(multicoil_image)

        # Handle different dimension cases
        if im.ndim == 4:
            # (N, N, coils, frames)
            rss = np.sqrt(np.sum(np.abs(im)**2, axis=2))
        elif im.ndim == 3:
            # (N, N, frames) - already RSS
            rss = np.abs(im)
        else:
            raise ValueError(f"Unexpected image dimensions: {im.shape}")

        return rss
