import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# Define Parameters
folder = 'AprilTag/BlurredAprilTags/'
comp_image = 'horizontal_32pixel.png'
motion_pixels = 32
K = 0.002                                # Wiener SNR
iterations = 20                          # Richardson-Lucy iterations
angles = range(0, 180, 5)

# Helper Functions
def deblur_image(img, motion_pixels, K, angle):
    blurred_pixels = motion_pixels + 1
            
    # rotate kernel (accounts for diagonal blur)
    kernel = np.zeros((blurred_pixels, blurred_pixels), dtype=np.float32)
    center = motion_pixels // 2
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = -np.sin(rad)
    scale = max(abs(dx), abs(dy))
    for t in np.linspace(-motion_pixels/2, motion_pixels/2, blurred_pixels):
        x = round(center + t * dx / scale)
        y = round(center + t * dy / scale)
        kernel[y, x] += 1
    kernel = kernel / np.sum(kernel)

    
    # Wiener Deconvolution
    pad = motion_pixels     # pad image to remove edge effects of the deconvolution
    img_pad = np.pad(img /255.0, pad, mode='reflect')
    reg = np.zeros((3, 3))
    reg[1, 1] = 1
    restoredW = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
    restoredW = restoredW[pad:-pad, pad:-pad] * 255.0
    restoredW = np.nan_to_num(restoredW, nan=255.0)            # NaN -> white (background)
    restoredW = np.clip(restoredW, 0, 255).astype(np.uint8)

    # Richardson-Lucy Deconvolution
    restoredRL = richardson_lucy(img_pad, kernel, num_iter=iterations, clip=False)
    restoredRL = restoredRL[pad:-pad, pad:-pad] * 255.0
    restoredRL = np.nan_to_num(restoredRL, nan=255.0)            # NaN -> white (background)
    restoredRL = np.clip(restoredRL, 0, 255).astype(np.uint8)


    return restoredW, restoredRL

# read the img
img = imread(folder + comp_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255


# detect the AprilTag center
detector = Detector(families='tag36h11')

# test varous blur angles
scores_w = []
scores_rl = []
best_angle = None
best_score = -1

for angle in angles:
    restoredW, restoredRL = deblur_image(img, motion_pixels, K, angle)

    tag_W = detector.detect(restoredW)     #detects apriltag
    tag_RL = detector.detect(restoredRL)   #detects apriltag

    score_w = 0
    score_rl = 0
    if len(tag_W) > 0:
        score_w = max(tag.decision_margin for tag in tag_W)  # check to see if april tag is more "clear"
    if len(tag_RL) > 0:
        score_rl = max(tag.decision_margin for tag in tag_RL)

    scores_w.append(score_w)
    scores_rl.append(score_rl)

    if (len(tag_W) > 0 or len(tag_RL) > 0): # find the best angle
        score = max(score_w, score_rl)
        if score > best_score:
            best_score = score
            best_angle = angle

if best_angle is None:
    print("No AprilTage detected at any angle (Using 0 degrees)")
    best_angle = 0
else:
    print('Best blur angle:', best_angle)



# deblur image using best angle
restoredW, restoredRL = deblur_image(img, motion_pixels, K, best_angle)

# detect AprilTags
tag_original = detector.detect(img.astype(np.uint8))
tag_W = detector.detect(restoredW)
tag_RL = detector.detect(restoredRL)

print('Original detected:', len(tag_original) > 0)
print('Wiener detected:', len(tag_W) > 0)
print('Richardson-Lucy detected:', len(tag_RL) > 0)

# save restored Images
cv2.imwrite(folder + 'restored_wiener.png', restoredW)
cv2.imwrite(folder + 'restored_rl.png', restoredRL)

# compare images
fig, ax = plt.subplots(1, 3, figsize=(15, 5), num=1)

ax[0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Blurred Image')

ax[1].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
ax[1].set_title('Wiener Restored')

ax[2].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
ax[2].set_title('Richardson-Lucy Restored')

for a in ax:
    a.axis('off')

plt.tight_layout()

# second figure (Detection vs Blur Angle)
fig, ax = plt.subplots(1, 1, figsize=(9, 5), num=2)

ax.plot(angles, scores_w, 'o-', label='Wiener')
ax.plot(angles, scores_rl, 's-', label='Richardson-Lucy')

ax.set_title('AprilTag Detection vs Blur Angle')
ax.set_xlabel('Blur Angle (degrees)')
ax.set_ylabel('AprilTag Decision Margin')
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.show()
    
  