import numpy as np
import cv2
import matplotlib.pyplot as plt
import time

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# define parameters
folder = 'AprilTag/realblur/'
comp_image = 'test50.jpg'
true_id = 0

motion_lengths = range(10, 151, 10)
angles = range(0, 180, 5)
K_values = [0.005, 0.01, 0.02]
iterations_values = [5, 10, 20, 30, 40, 50]
alpha_values = [1.0, 2.0, 3.0]

# initial values for blur search
search_K = 0.01
search_alpha = 3.0
RL_time_limit = 600

# helper functions
def make_kernel(motion_pixels, angle):
    blurred_pixels = motion_pixels + 1
    kernel = np.zeros((blurred_pixels, blurred_pixels), dtype=np.float32)
    center = motion_pixels / 2
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = -np.sin(rad)
    scale = max(abs(dx), abs(dy))

    # rotate kernel for specific diagonal blur
    for t in np.linspace(-motion_pixels/2, motion_pixels/2, blurred_pixels):
        x = round(center + t * dx / scale)
        y = round(center + t * dy / scale)
        kernel[y, x] += 1
    return kernel / np.sum(kernel)

def increase_contrast(img, alpha):
    return np.clip((img.astype(np.float32) - 128)
                   * alpha + 128, 0, 255).astype(np.uint8)

def restore_wiener(kernel, K):
    restored = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
    restored = restored[pad:-pad, pad:-pad] * 255
    restored = np.nan_to_num(restored, nan=255.0)
    return np.clip(restored, 0, 255).astype(np.uint8)

def restore_rl(kernel, iterations):
    restored = richardson_lucy(img_pad, kernel,
                              num_iter=iterations, clip=False)
    restored = restored[pad:-pad, pad:-pad] * 255
    restored = np.nan_to_num(restored, nan=255.0)
    return np.clip(restored, 0, 255).astype(np.uint8)

# search for Wiener deconv blur angle and motion length
def search_wiener():

    for motion_pixels in motion_lengths:
        for angle in angles:
            kernel = make_kernel(motion_pixels, angle)
            restored = restore_wiener(kernel, search_K)
            restored = increase_contrast(restored, search_alpha)
            tags = detector.detect(restored)
            # end loop if the correct apriltag is detected
            if any(tag.tag_id == true_id for tag in tags):
                return restored, motion_pixels, angle
    return None, None, None

# search for Wiener K and contrast
def search_wiener_parameters(motion_pixels, angle):
    kernel = make_kernel(motion_pixels, angle)
    for K in K_values:

        restored = restore_wiener(kernel, K)

        for alpha in alpha_values:

            test = increase_contrast(restored, alpha)
            tags = detector.detect(test)

            # end loop if the corret apriltag is detected
            if any(tag.tag_id == true_id for tag in tags):
                return test, K, alpha

    # use the initial search parameters if no detection
    restored = restore_wiener(kernel, search_K)
    restored = increase_contrast(restored, search_alpha)
    return restored, search_K, search_alpha

# search for Richardson-Lucy parameters
def search_rl(motion_pixels, angle):

    start = time.perf_counter()
    if motion_pixels is not None:
        # start with Wiener PSF, then test nearby PSFs
        candidates = [
            (motion_pixels, angle),
            (motion_pixels, (angle - 5) % 180),
            (motion_pixels, (angle + 5) % 180),
            (motion_pixels - 10, angle),
            (motion_pixels + 10, angle)
        ]
    else:
        # coarse search if Wiener fails
        candidates = [(m, a)
                      for m in [30, 60, 90, 120]
                      for a in range(0, 180, 30)]
    fallback = (None, None, None, None, None)

    for motion, blur_angle in candidates:
        if motion not in motion_lengths:
            continue
        kernel = make_kernel(motion, blur_angle)
        for iterations in iterations_values:
            # stop search if time limit is reached
            if time.perf_counter() - start >= RL_time_limit:
                print('RL time limit reached.')
                return fallback
            restored = restore_rl(kernel, iterations)
            for alpha in alpha_values:
                test = increase_contrast(restored, alpha)
                tags = detector.detect(test)
                # save first attempted restoration as fallback
                if fallback[0] is None:
                    fallback = (test, motion, blur_angle,
                                iterations, alpha)
                # end loop if the correct apriltag is detected
                if any(tag.tag_id == true_id for tag in tags):
                    return test, motion, blur_angle, iterations, alpha
    return fallback

# read image
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255

img = np.clip(img, 0, 255).astype(np.uint8)

detector = Detector(families='tag36h11')
reg = np.ones((1, 1))

# pad image to reduce edge effects
pad = max(motion_lengths)
img_pad = np.pad(img.astype(np.float32) / 255.0,
                 pad, mode='reflect')

# check to see if correct apriltag is detected in original
tags_blur = detector.detect(img)
detected_blur = any(tag.tag_id == true_id for tag in tags_blur)

# check contrast enhancement without deconvolution
detected_contrast = False

for alpha in alpha_values:
    contrast_img = increase_contrast(img, alpha)
    tags = detector.detect(contrast_img)
    if any(tag.tag_id == true_id for tag in tags):
        detected_contrast = True
        break

# Wiener deconvolution
print('Searching Wiener Parameters...')

start_W = time.perf_counter()

restoredW, motion_W, angle_W = search_wiener()

best_K = None
best_W_alpha = None

if restoredW is not None:
    restoredW, best_K, best_W_alpha = search_wiener_parameters(
        motion_W, angle_W)

time_W = time.perf_counter() - start_W

print('Wiener Search Complete')

# Richardson-Lucy deconvolution
print('\nSearching Richardson-Lucy Parameters...')

start_RL = time.perf_counter()

restoredRL, motion_RL, angle_RL, best_iterations, best_RL_alpha = \
    search_rl(motion_W, angle_W)

time_RL = time.perf_counter() - start_RL

print('Richardson-Lucy Search Complete')

# check to see if any apriltag is detected
tags_W = detector.detect(restoredW) if restoredW is not None else []
tags_RL = detector.detect(restoredRL) if restoredRL is not None else []

# check to see if correct apriltag is detected
detected_W = any(tag.tag_id == true_id for tag in tags_W)
detected_RL = any(tag.tag_id == true_id for tag in tags_RL)

# print results
print('\nDetection Results')
print('Original Detected:', detected_blur)
print('Contrast Only Detected:', detected_contrast)
print('Wiener Detected:', detected_W)
print('RL Detected:', detected_RL)

print('\nWiener Parameters')
print('Motion length:', motion_W)
print('Blur angle:', angle_W)
print('Wiener K:', best_K)
print('Wiener alpha:', best_W_alpha)
print('Computation time:', round(time_W, 2), 'seconds')

print('\nRichardson-Lucy Parameters')
print('Motion length:', motion_RL)
print('Blur angle:', angle_RL)
print('RL iterations:', best_iterations)
print('RL alpha:', best_RL_alpha)
print('Computation time:', round(time_RL, 2), 'seconds')

print('\nDetected IDs')
print('Blurred IDs:', [tag.tag_id for tag in tags_blur])
print('Wiener IDs:', [tag.tag_id for tag in tags_W])
print('RL IDs:', [tag.tag_id for tag in tags_RL])

# save the restored images
if restoredW is not None:
    cv2.imwrite(folder + 'restored_wiener.png', restoredW)

if restoredRL is not None:
    cv2.imwrite(folder + 'restored_rl.png', restoredRL)

# compare the images
fig, ax = plt.subplots(1, 3, figsize=(15, 5), num=1)

ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Blurred Image\nCorrect ID Detected: '
                + str(detected_blur))

if restoredW is not None:

    ax[1].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
    ax[1].set_title('Wiener Restored (' + str(motion_W) + ' px, '
                    + str(best_K) + ' K)'
                    + '\nAngle: ' + str(angle_W)
                    + ', Alpha: ' + str(best_W_alpha)
                    + '\nCorrect ID Detected: ' + str(detected_W))
else:
    ax[1].set_title('Wiener Restoration\nNo AprilTag Detected')

if restoredRL is not None:

    ax[2].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
    ax[2].set_title('Richardson-Lucy Restored (' + str(motion_RL) + ' px, '
                    + str(best_iterations) + ' iterations)'
                    + '\nAngle: ' + str(angle_RL)
                    + ', Alpha: ' + str(best_RL_alpha)
                    + '\nCorrect ID Detected: ' + str(detected_RL))

else:

    ax[2].set_title('Richardson-Lucy Restoration\nNo AprilTag Detected')

for a in ax:
    a.axis('off')

plt.tight_layout()
plt.savefig(folder + 'result' + comp_image[4:-4] + '.png',
            dpi=300, bbox_inches='tight')
plt.show()