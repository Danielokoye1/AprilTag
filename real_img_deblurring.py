import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# Define Parameters
folder = 'AprilTag/BlurredAprilTags/'
comp_image = 'lightVertical.png'
motion_lengths = range(2, 151, 2)
angles = range(0, 180, 5)
K = 0.005
iterations = 20

# Helper Functions
def make_kernel(motion_pixels, angle):
    blurred_pixels = motion_pixels + 1
    kernel = np.zeros((blurred_pixels, blurred_pixels), dtype=np.float32)
    center = motion_pixels / 2

    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = -np.sin(rad)
    scale = max(abs(dx), abs(dy))

    # rotate kernel for diagonal blur
    for t in np.linspace(-motion_pixels/2, motion_pixels/2, blurred_pixels):
        x = round(center + t * dx / scale)
        y = round(center + t * dy / scale)
        kernel[y, x] += 1

    return kernel / np.sum(kernel)


def image_quality(image):
    image = image.astype(np.float32) / 255.0

    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)     # finds gradient in x direction
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)     # finds gradient in y direction

    gradient = np.sqrt(dx**2 + dy**2)

    sharpness = np.mean(gradient**2)
    TV = np.mean(gradient)

    return sharpness / (TV**2 + 1e-8)


def detect_score(image):
    tags = detector.detect(image.astype(np.uint8))

    if len(tags) == 0:
        return -1

    margin = max(tag.decision_margin for tag in tags)
    quality = image_quality(image)

    return margin * quality


def detect_margin(image):
    tags = detector.detect(image.astype(np.uint8))

    if len(tags) == 0:
        return -1

    return max(tag.decision_margin for tag in tags)


# Read Image
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255

detector = Detector(families='tag36h11')


# Find best blur length and angle
best_score = -1
best_angle = None
best_length = None
restoredW = img.astype(np.uint8)

reg = np.ones((1, 1))

for motion_pixels in motion_lengths:

    # pad image to reduce edge effects
    pad = motion_pixels
    img_pad = np.pad(img / 255.0, pad, mode='reflect')

    for angle in angles:

        kernel = make_kernel(motion_pixels, angle)

        # Wiener Deconvolution
        restored = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
        restored = restored[pad:-pad, pad:-pad] * 255
        restored = np.nan_to_num(restored, nan=255.0)
        restored = np.clip(restored, 0, 255).astype(np.uint8)

        score = detect_score(restored)

        # save best result
        if score > best_score:
            best_score = score
            best_angle = angle
            best_length = motion_pixels
            restoredW = restored

    print('Finished length:', motion_pixels)


# Richardson-Lucy Deconvolution
if best_angle is not None:
    kernel = make_kernel(best_length, best_angle)

    pad = best_length
    img_pad = np.pad(img / 255.0, pad, mode='reflect')

    restoredRL = richardson_lucy(img_pad, kernel,
                                num_iter=iterations, clip=False)

    restoredRL = restoredRL[pad:-pad, pad:-pad] * 255
    restoredRL = np.nan_to_num(restoredRL, nan=255.0)
    restoredRL = np.clip(restoredRL, 0, 255).astype(np.uint8)

else:
    print('No AprilTag detected in any restored image.')
    restoredRL = img.astype(np.uint8)


# Print Results
print('Best blur angle:', best_angle)
print('Best motion length:', best_length)

print('\nDecision Margins')
print('Original:', detect_margin(img))
print('Wiener:', detect_margin(restoredW))
print('Richardson-Lucy:', detect_margin(restoredRL))

print('\nImage Quality Scores')
print('Original:', image_quality(img))
print('Wiener:', image_quality(restoredW))
print('Richardson-Lucy:', image_quality(restoredRL))


# Save Restored Images
cv2.imwrite(folder + 'restored_wiener.png', restoredW)
cv2.imwrite(folder + 'restored_rl.png', restoredRL)


# Compare Images
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Blurred Image')

ax[1].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
ax[1].set_title('Wiener Restored')

ax[2].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
ax[2].set_title('Richardson-Lucy Restored')

for a in ax:
    a.axis('off')

plt.tight_layout()
plt.show()