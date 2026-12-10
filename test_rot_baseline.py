import numpy as np
from skimage.io import imread
from pupil_apriltags import Detector
from file_eval import eval_image, detect_apriltag_angle, angle_error

folder = '45_deg_roll_flat/'

ref = imread(folder + 'sharp_midpoint.png', as_gray=True)
img = imread(folder + 'roll_024deg.png', as_gray=True)

def normalize_image(image):
    image = image.astype(np.float32)

    if image.max() <= 1:
        image *= 255.0

    return np.clip(image, 0, 255).astype(np.uint8)

ref = normalize_image(ref)
img = normalize_image(img)

print("Reference shape:", ref.shape)
print("Blurred shape:", img.shape)

print("Reference range:", ref.min(), ref.max())
print("Blurred range:", img.min(), img.max())

detector = Detector(families='tag36h11')

ref_angle = detect_apriltag_angle(detector, ref)
blur_angle = detect_apriltag_angle(detector, img)

print("Reference angle:", ref_angle)
print("Blurred angle:", blur_angle)

psnr, ssim = eval_image(ref, img)

print("Baseline PSNR:", psnr)
print("Baseline SSIM:", ssim)

if ref_angle is not None:
    print("Reference angle error:", angle_error(ref_angle, 45))

if blur_angle is not None:
    print("Blurred angle error:", angle_error(blur_angle, 45))