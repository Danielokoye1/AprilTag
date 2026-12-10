import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# define parameters
folder = 'AprilTag/BlurredAprilTags/'
comp_image = 'test2.png'
true_id = 0

motion_lengths = range(10, 121, 10)
angles = range(0, 180, 5)
K_values = [0.005, 0.01, 0.02]
iterations_values = [10, 20, 30, 40, 50]
alpha_values = [1.0, 2.0, 3.0]

# initial values for blur search
search_K = 0.01
search_alpha = 3.0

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

# read image
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255

img = np.clip(img, 0, 255).astype(np.uint8)

detector = Detector(families='tag36h11')
reg = np.ones((1, 1))

# pad image to reduce edge effects
pad = max(motion_lengths)
img_pad = np.pad(img / 255.0, pad, mode='reflect')

# check to see if correct apriltag is detected in original
tags_blur = detector.detect(img)
detected_blur = any(tag.tag_id == true_id for tag in tags_blur)

# search for blur angle and motion length
best_motion = None
best_angle = None
found = False

for motion_pixels in motion_lengths:
    for angle in angles:
        kernel = make_kernel(motion_pixels, angle)

        restored = restore_wiener(kernel, search_K)
        restored = increase_contrast(restored, search_alpha)

        tags = detector.detect(restored)

        # end loop if correct apriltag is detected
        if any(tag.tag_id == true_id for tag in tags):
            best_motion = motion_pixels
            best_angle = angle
            found = True
            break

    if found:
        break

print('Blur Search Complete')
print('Motion length:', best_motion)
print('Blur angle:', best_angle)

if not found:
    print('Correct AprilTag not detected.')
    print('Try expanding the parameter ranges.')

else:
    motion_pixels = best_motion
    angle = best_angle
    kernel = make_kernel(motion_pixels, angle)

    # search for Wiener K and contrast
    found_W = False

    for K in K_values:
        restored = restore_wiener(kernel, K)

        for alpha in alpha_values:
            test = increase_contrast(restored, alpha)
            tags = detector.detect(test)

            # end loop if correct apriltag is detected
            if any(tag.tag_id == true_id for tag in tags):
                best_K = K
                best_W_alpha = alpha
                restoredW = test.copy()
                found_W = True
                break

        if found_W:
            break

    # if Wiener does not detect the correct apriltag
    if not found_W:
        best_K = search_K
        best_W_alpha = search_alpha
        restoredW = restore_wiener(kernel, best_K)
        restoredW = increase_contrast(restoredW, best_W_alpha)

    # search for Richardson-Lucy iterations and contrast
    found_RL = False

    for iterations in iterations_values:
        restored = restore_rl(kernel, iterations)

        for alpha in alpha_values:
            test = increase_contrast(restored, alpha)
            tags = detector.detect(test)

            # end loop if correct apriltag is detected
            if any(tag.tag_id == true_id for tag in tags):
                best_iterations = iterations
                best_RL_alpha = alpha
                restoredRL = test.copy()
                found_RL = True
                break

        if found_RL:
            break

    # if Richardson-Lucy does not detect the correct apriltag
    if not found_RL:
        best_iterations = 40
        best_RL_alpha = best_W_alpha
        restoredRL = restore_rl(kernel, best_iterations)
        restoredRL = increase_contrast(restoredRL, best_RL_alpha)

    # Print Results
    print('\nSelected Parameters')
    print('Blur angle:', angle)
    print('Motion length:', motion_pixels)
    print('Wiener K:', best_K)
    print('Wiener alpha:', best_W_alpha)
    print('RL iterations:', best_iterations)
    print('RL alpha:', best_RL_alpha)

    # Save Restored Images
    cv2.imwrite(folder + 'restored_wiener.png', restoredW)
    cv2.imwrite(folder + 'restored_rl.png', restoredRL)

    # check to see if correct apriltag is detected
    tags_W = detector.detect(restoredW)
    tags_RL = detector.detect(restoredRL)

    detected_W = any(tag.tag_id == true_id for tag in tags_W)
    detected_RL = any(tag.tag_id == true_id for tag in tags_RL)

    # check to see if any apriltag is detected
    print('Blurred IDs:', [tag.tag_id for tag in tags_blur])
    print('Wiener IDs:', [tag.tag_id for tag in tags_W])
    print('RL IDs:', [tag.tag_id for tag in tags_RL])

    # Compare Images
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), num=1)

    ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    ax[0].set_title('Blurred Image\nCorrect ID Detected: '
                    + str(detected_blur))

    ax[1].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
    ax[1].set_title('Wiener Restored (' + str(motion_pixels) + ' px, '
                    + str(best_K) + ' K)'
                    + '\nAngle: ' + str(angle)
                    + ', Alpha: ' + str(best_W_alpha)
                    + '\nCorrect ID Detected: ' + str(detected_W))

    ax[2].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
    ax[2].set_title('Richardson-Lucy Restored (' + str(motion_pixels) + ' px, '
                    + str(best_iterations) + ' iterations)'
                    + '\nAngle: ' + str(angle)
                    + ', Alpha: ' + str(best_RL_alpha)
                    + '\nCorrect ID Detected: ' + str(detected_RL))

    for a in ax:
        a.axis('off')

    plt.tight_layout()
    plt.show()