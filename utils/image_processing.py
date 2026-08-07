"""
Image processing utilities for MRI reconstruction
Based on reference implementation
"""
import numpy as np
from abc import ABC, abstractmethod

# Optional dependency for threshold_convex_mask function
try:
    from skimage import morphology as skmorph
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


def normalize(img):
    """Normalize image by maximum absolute value"""
    return img / np.max(np.abs(img))


def half_FOV_range(m):
    """Calculate range for half FOV cropping"""
    return m // 4, m - m // 4


def reduce_FOV(im):
    """
    Remove approximately half of the pixels in both dimensions.
    Keep the central region.

    MRI radial images are usually acquired with oversampling,
    so reconstruction produces images with the body in the center
    and a large black area around it. This function crops those
    images to obtain a more "standard" FOV.

    Args:
        im: numpy array of shape (nx, ny, ...) or (nx, ny)

    Returns:
        Cropped image with central half FOV
    """
    x0, xf = half_FOV_range(im.shape[0])
    y0, yf = half_FOV_range(im.shape[1])
    return im[x0:xf, y0:yf]


def crop_2d_im(im, ns):
    """
    Remove pixels from the first two axes of an array `im`.
    The number of pixels removed is given by `ns`.

    Args:
        im: numpy array, ndim >= 2
        ns: list[int], (nl, nr, nu, nd) of length 4. Number of pixels
            to remove. `nl` pixels are removed from the beginning and
            `nr` from the end of dimension 0; `nu` and `nd` pixels are
            removed from the beginning and end respectively of dimension 1.

    Returns:
        Cropped image

    Example:
        >>> a = np.array([
                [[1],  [2],  [3],  [4]],
                [[5],  [6],  [7],  [8]],
                [[9], [10], [11], [12]]
            ])
        >>> a.shape
        (3, 4, 1)
        >>> cropped_a = crop_2d_im(a, [1, 0, 2, 1])
        >>> cropped_a
        array([[[ 7]],
               [[11]]])
        >>> cropped_a.shape
        (2, 1, 1)
    """
    N1, N2 = im.shape[:2]
    nl, nr, nu, nd = ns
    return im[nl:(N1-nr), nu:(N2-nd)]


def reduce_crop_abs(im, crop_ns):
    """Reduce FOV, crop, and take absolute value"""
    im = reduce_FOV(im)
    im = crop_2d_im(im, crop_ns)
    return np.abs(im)


class ImageProcessor(ABC):
    """
    Abstract class for processing images, especially
    before making plots and calculating metrics.

    Child classes must implement the `process` method.
    """
    @abstractmethod
    def process(self, im):
        pass


class BeforeNormalizer(ImageProcessor):
    """
    Reduce FOV to standard size, normalize by maximum value
    within the new FOV, and finally remove pixels.

    Usually useful for calculating metrics around the heart,
    the `crop_ns` parameter can be used to remove unnecessary
    pixels and keep only a zoom of the heart.
    """
    def __init__(self, crop_ns):
        self.crop_ns = crop_ns

    def process(self, img):
        img = reduce_FOV(img)
        img = normalize(img)
        img = np.abs(crop_2d_im(img, self.crop_ns))
        return img


class AfterNormalizer(ImageProcessor):
    """Reduce, crop, normalize"""
    def __init__(self, crop_ns):
        self.crop_ns = crop_ns

    def process(self, img):
        img = reduce_crop_abs(img, self.crop_ns)
        img = normalize(img)
        return np.abs(img)


def compute_scaling_factor(reference_image, target_image):
    """
    Computes the optimal scalar multiplier that minimizes the difference
    between the reference image and the scaled target image.

    Given two images of the same shape, this function finds a scaling factor 's'
    such that:
        s * target_image ≈ reference_image

    The factor is computed using least squares minimization:
        s = sum(reference_image * target_image) / sum(target_image^2)

    Args:
        reference_image: The reference image with real values
        target_image: The image to be scaled, with the same shape as reference_image

    Returns:
        float: The optimal scaling factor
    """
    numerator = np.sum(reference_image * target_image)
    denominator = np.sum(target_image * target_image)
    scaling_factor = numerator / denominator
    return scaling_factor


class BeforeLinRegNormalizer(ImageProcessor):
    """
    Similar to `BeforeNormalizer`, but performs normalization
    in a way that maximizes PSNR/minimizes MSE with respect to
    a reference image.
    """
    def __init__(self, gtim, crop_ns):
        """
        Args:
            gtim: Complete image, without previous preprocessing
            crop_ns: Crop parameters [nl, nr, nu, nd]
        """
        self.crop_ns = crop_ns
        self.gtim = reduce_crop_abs(gtim, self.crop_ns)

    def process(self, im):
        im = reduce_crop_abs(im, self.crop_ns)
        scaling_factor = compute_scaling_factor(self.gtim, im)
        return scaling_factor * im


class BeforeLinRegNormalizerWithTemporalAverage(ImageProcessor):
    """
    Similar to BeforeLinRegNormalizer, but computes the scaling factor
    using temporal average (mean over time axis), matching the reference
    implementation in the plotting code.

    This is the recommended approach for matching reference images.
    """
    def __init__(self, gtim, crop_ns):
        """
        Args:
            gtim: Complete image, without previous preprocessing, shape (N, N, frames)
            crop_ns: Crop parameters [nl, nr, nu, nd]
        """
        self.crop_ns = crop_ns
        # Store the processed reference image
        self.gtim = reduce_crop_abs(gtim, self.crop_ns)
        # Compute temporal average for scaling factor calculation
        self.gtim_temporal_avg = np.mean(self.gtim, axis=-1)

    def process(self, im):
        """
        Process image with temporal-average-based scaling factor

        Args:
            im: Image to process, shape (N, N, frames)

        Returns:
            Processed and scaled image
        """
        # Apply reduce_FOV, crop, and abs
        im = reduce_crop_abs(im, self.crop_ns)

        # Compute temporal average for this image
        im_temporal_avg = np.mean(im, axis=-1)

        # Compute scaling factor using temporal averages
        scaling_factor = compute_scaling_factor(self.gtim_temporal_avg, im_temporal_avg)

        # Apply scaling factor to the full image (all frames)
        return scaling_factor * im


class Flipper(ImageProcessor):
    """
    Can be added to any `ImageProcessor`. Adds a flip at the end
    of processing around the desired axis.
    """
    def __init__(self, improc: ImageProcessor, axis=0):
        self.axis = axis
        self.improc = improc

    def process(self, im):
        return np.flip(self.improc.process(im), axis=self.axis)


def threshold_convex_mask(im, level: float):
    """
    Create a convex hull mask from image

    Args:
        im: array (nx, ny, frames), frames are averaged
        level: float between 0 and 1

    Returns:
        Binary mask

    Raises:
        ImportError: If scikit-image is not installed
    """
    if not SKIMAGE_AVAILABLE:
        raise ImportError(
            "scikit-image is required for threshold_convex_mask function. "
            "Install it with: pip install scikit-image"
        )

    mask = np.mean(np.abs(im), axis=-1)
    mask = mask > (level * mask.max())
    mask = skmorph.convex_hull_image(mask)
    return mask