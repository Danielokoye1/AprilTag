import os
import sys
import csv
import time
import numpy as np
import cv2

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# Repo root, so file_eval can be imported from this subfolder
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from file_eval import eval_image, angle_error, detect_apriltag_angle

# Define Parameters
folder = ROOT + '/45_deg_roll_flat/'
output = ROOT + '/Henry/rotational_results/'
comp_image = 'roll_024deg.png'
sweep_deg = 24
sigma = list(range(0, 28, 2))               # Noise stddev
K = 0.005                                   # Wiener SNR
angle = 45                                  # Ground truth angle for comparison
iterations = 20                             # Richardson-Lucy iterations

os.makedirs(output, exist_ok=True)

# Load reference and blurred images as greyscale, scaled to 0-255
ref = imread(folder + 'sharp_midpoint.png', as_gray=True).astype(np.float32)
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if ref.max() <= 1:
    ref = ref * 255
if img.max() <= 1:
    img = img * 255

# Detect AprilTag and estimate rotation angle
detector = Detector(families='tag36h11')

# Helper Functions
def polar_to_cartesian(restored_polar, width, height, center, max_radius, flgs):
    # Convert a restored polar image back to cartesian coordinates
    restored = cv2.warpPolar(restored_polar * 255.0, (width, height), center, max_radius, flags=flgs + cv2.WARP_INVERSE_MAP + cv2.WARP_FILL_OUTLIERS)

    # Pixels outside the transformed circle -> white (background)
    yy, xx = np.ogrid[:height, :width]
    outside = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 >= max_radius ** 2
    restored[outside] = 255

    restored = np.nan_to_num(restored, nan=255.0)          # NaN -> white (background)
    restored = np.clip(restored, 0, 255).astype(np.uint8)

    return restored

def deblur_image(img, sweep_deg, sigma, K, iterations):
    # Convert to Polar Coordinates
    height, width = img.shape[:2]
    center = (width / 2, height / 2)
    max_radius = min(height, width) / 2
    flgs = cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR

    # Adding noise to the image to simulate camera
    rng = np.random.default_rng(0)
    img_n = np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.float32)

    img_pn = cv2.warpPolar(img_n, dsize=None, center=center, maxRadius=max_radius, flags=flgs)

    pol_h, pol_w = img_pn.shape[:2]  # Shape of polar coords image

    # Define Kernel for Deconvolution (odd length avoids half-pixel shifts)
    blurred_rows = max(1, round(pol_h * (sweep_deg / 360.0)))
    if blurred_rows % 2 == 0:
        blurred_rows += 1

    psf = np.ones((blurred_rows, 1), dtype=np.float32) / blurred_rows      # point spread func
    reg = np.zeros((3, 3)); reg[1, 1] = 1                                  # regularizer

    # Wiener deconvolution
    start = time.perf_counter()
    restored_polar = wiener(img_pn / 255.0, psf, balance=K, reg=reg, clip=False)
    restored = polar_to_cartesian(restored_polar, width, height, center, max_radius, flgs)
    time_w = time.perf_counter() - start

    # Richardson-Lucy deconvolution
    start = time.perf_counter()

    # Angle is periodic, so pad with wrapped rows to reduce seam artifacts
    padding = max(1, iterations * (blurred_rows - 1))
    img_pad = np.pad(img_pn / 255.0, ((padding, padding), (0, 0)), mode='wrap')

    restoredRL_pad = richardson_lucy(img_pad, psf, num_iter=iterations, clip=False)
    restoredRL_polar = restoredRL_pad[padding:padding + pol_h, :]
    restoredRL = polar_to_cartesian(restoredRL_polar, width, height, center, max_radius, flgs)
    time_rl = time.perf_counter() - start

    # Cropping the image so that the dark circle outside is eliminated
    c0, r0 = int(center[0]), int(center[1])
    half = int(max_radius / np.sqrt(2))            # largest square that fits inside the circle
    crop = (slice(r0 - half, r0 + half), slice(c0 - half, c0 + half))

    return img_n.astype(np.uint8), restored, restoredRL, crop, time_w, time_rl

def evaluate(image, crop):
    # PSNR and SSIM over the same crop for every method
    psnr, ssim = eval_image(ref[crop], image.astype(np.float32)[crop])

    # AprilTag angle error (NaN if the tag is not detected)
    ang_est = detect_apriltag_angle(detector, image)
    detected = ang_est is not None
    ang_err = angle_error(ang_est, angle) if detected else np.nan

    return psnr, ssim, ang_err, int(detected)

with open(output + 'results_rot_comparison.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Noise Sigma', 'PSNR Blurred', 'PSNR Wiener', 'PSNR RL', 'SSIM Blurred', 'SSIM Wiener', 'SSIM RL', 'Angle Error Blurred', 'Angle Error Wiener', 'Angle Error RL', 'Detected Blurred', 'Detected Wiener', 'Detected RL', 'Time Wiener', 'Time RL'])
    for s in sigma:
        img_n, restored, restoredRL, crop, time_w, time_rl = deblur_image(img, sweep_deg, s, K, iterations)

        b = evaluate(img_n, crop)
        w = evaluate(restored, crop)
        r = evaluate(restoredRL, crop)

        writer.writerow([s, b[0], w[0], r[0], b[1], w[1], r[1], b[2], w[2], r[2], b[3], w[3], r[3], time_w, time_rl])

        print('\nNoise sigma =', s)
        for name, res in [('Blurred', b), ('Wiener', w), ('RL', r)]:
            print(f'{name:8s} | PSNR: {res[0]:.2f} | SSIM: {res[1]:.4f} | Angle error: {res[2]:.4f} | Detected: {bool(res[3])}')
        print(f'Wiener time: {time_w:.3f} s')
        print(f'RL time: {time_rl:.3f} s')

        # Save images for comparison
        cv2.imwrite(output + f'blurred_{s}.png', img_n)
        cv2.imwrite(output + f'wiener_{s}.png', restored)
        cv2.imwrite(output + f'rl_{s}.png', restoredRL)

cv2.imwrite(output + 'reference.png', ref.astype(np.uint8))

print('\nResults saved to', output)