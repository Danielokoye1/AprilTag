import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# define parameters
folder = 'AprilTag/BlurredAprilTags/'
comp_image = 'nonZoomedHoriz2.png'
motion_pixels = 40
angle = 176
K = 0.01            #Wiener SNR
iterations = 40      #Richardson-Lucy iterations
alpha = 3.0          #Contrast adjustment factor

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

# read image
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255

detector = Detector(families='tag36h11')

# define motion blur kernel
kernel = make_kernel(motion_pixels, angle)
reg = np.ones((1, 1))

# pad image to reduce edge effects
pad = motion_pixels
img_pad = np.pad(img / 255.0, pad, mode='reflect')

# Wiener Deconvolution
restoredW = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
restoredW = restoredW[pad:-pad, pad:-pad] * 255
restoredW = np.nan_to_num(restoredW, nan=255.0)
restoredW = np.clip(restoredW, 0, 255).astype(np.uint8)

# Richardson-Lucy Deconvolution
restoredRL = richardson_lucy(img_pad, kernel,
                            num_iter=iterations, clip=False)
restoredRL = restoredRL[pad:-pad, pad:-pad] * 255
restoredRL = np.nan_to_num(restoredRL, nan=255.0)
restoredRL = np.clip(restoredRL, 0, 255).astype(np.uint8)

# Increase contrast to help improve detection (makes darker pixels darker and lighter pixels lighter)
# higher the alpha, the more constrast in increased (1.0 = no change)
# alpha = 1.0
restoredW = np.clip((restoredW.astype(np.float32) - 128) 
                    * alpha + 128, 0, 255).astype(np.uint8)
restoredRL = np.clip((restoredRL.astype(np.float32) - 128) 
                     * alpha + 128, 0, 255).astype(np.uint8)

# Print Results
print('Blur angle:', angle)
print('Motion length:', motion_pixels)

# Save Restored Images
cv2.imwrite(folder + 'restored_wiener.png', restoredW)
cv2.imwrite(folder + 'restored_rl.png', restoredRL)

# check to see if correct apriltag is detected in origional, reasotedW and restoredRL
true_id = 0
tags_blur = detector.detect(img.astype(np.uint8))
tags_W = detector.detect(restoredW)
tags_RL = detector.detect(restoredRL)
detected_blur = any(tag.tag_id == true_id for tag in tags_blur)
detected_W = any(tag.tag_id == true_id for tag in tags_W)
detected_RL = any(tag.tag_id == true_id for tag in tags_RL)

# check to see if any apriltag is detected 
print('Blurred IDs:', [tag.tag_id for tag in tags_blur])
print('Wiener IDs:', [tag.tag_id for tag in tags_W])
print('RL IDs:', [tag.tag_id for tag in tags_RL])


# Compare Images
fig, ax = plt.subplots(1, 3, figsize=(15, 5), num=1)
ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Blurred Image\nCorrect ID Detected: ' + str(detected_blur))
ax[1].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
ax[1].set_title('Wiener Restored (' + str(motion_pixels) + ' px, ' + 
                str(K) + ' SNR)\nCorrect ID Detected: ' + str(detected_W))
ax[2].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
ax[2].set_title('Richardson-Lucy Restored (' + str(motion_pixels) + ' px, ' 
                + str(iterations) + ' iterations)\nCorrect ID Detected: ' + str(detected_RL))
for a in ax:
    a.axis('off')
plt.tight_layout()
plt.show()