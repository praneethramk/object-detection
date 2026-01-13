import numpy as np
import cv2

def pool2d(img, kernel_size=2, stride=2, mode='max'):
    """
    Apply pooling to an image.
    
    Parameters:
        img (numpy.ndarray): Input image (H x W or H x W x C).
        kernel_size (int): Size of pooling window.
        stride (int): Step size.
        mode (str): 'max' or 'avg'.
    
    Returns:
        numpy.ndarray: Pooled image.
    """
    h, w = img.shape[:2]
    pooled_h = (h - kernel_size) // stride + 1
    pooled_w = (w - kernel_size) // stride + 1
    
    if img.ndim == 2:  # grayscale
        pooled = np.zeros((pooled_h, pooled_w))
    else:  # color
        pooled = np.zeros((pooled_h, pooled_w, img.shape[2]))

    for i in range(pooled_h):
        for j in range(pooled_w):
            region = img[i*stride:i*stride+kernel_size, j*stride:j*stride+kernel_size]
            if mode == 'max':
                pooled[i, j] = np.max(region, axis=(0, 1))
            elif mode == 'avg':
                pooled[i, j] = np.mean(region, axis=(0, 1))
    
    return pooled.astype(img.dtype)


def rotate_image(img, angle, scale=1.0):
    """
    Rotate an image around its center.

    Parameters:
        img (numpy.ndarray): Input image (H x W x C).
        angle (float): Rotation angle in degrees (positive = counter-clockwise).
        scale (float): Scaling factor (default=1.0).
    
    Returns:
        numpy.ndarray: Rotated image.
    """
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)

    # Compute rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, scale)
    
    # Perform rotation
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    return rotated

