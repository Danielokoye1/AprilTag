import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
from pupil_apriltags import Detector

# Define Parameters
folder = 'AprilTag/BlurredAprilTags/'
comp_image = 'opp_diagonal_32pixel.png'
ref_image = 'opp_diagonal_0pixel.png'
motion_lengths = range(2, 121, 2)
angles = range(0, 180, 5)
K = 0.002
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
    image = image.astype(np.float32)
    image = image - np.min(image)        # normalize the pixel intensities
    image = image / (np.max(image) + 1e-8)
    # separate black and white pixels
    black = image[image < 0.5]
    white = image[image >= 0.5]

    if len(black) == 0 or len(white) == 0:
        return 0

    contrast = np.mean(white) - np.mean(black)
    variation = np.std(black) + np.std(white)

    return contrast / (1 + variation)

def decision_margin(image):
    tags = detector.detect(image.astype(np.uint8))

    if len(tags) == 0:
        return -1

    return max(tag.decision_margin for tag in tags)

def detect_score(image):
    margin = decision_margin(image)

    if margin == -1:
        return -1

    quality = image_quality(image)

    return margin * quality

def evaluate_image(image, ref):
    image = image.astype(np.float32)
    ref = ref.astype(np.float32)

    # calculate PSNR and SSIM using the original image
    psnr = peak_signal_noise_ratio(ref, image, data_range=255)
    ssim = structural_similarity(ref, image, data_range=255)

    return psnr, ssim


# Read Image
img = imread(folder + comp_image, as_gray=True).astype(np.float32)
ref = imread(folder + ref_image, as_gray=True).astype(np.float32)

if img.max() <= 1:
    img = img * 255

if ref.max() <= 1:
    ref = ref * 255

# check if the images are the same size
if img.shape != ref.shape:
    raise ValueError('Images must have the same dimensions')

detector = Detector(families='tag36h11')

# Find best blur length and angle
best_score = detect_score(img)
best_angle = None
best_length = None
restoredW = img.astype(np.uint8)

reg = np.ones((1, 1))

for motion_pixels in motion_lengths:
    for angle in angles:

        kernel = make_kernel(motion_pixels, angle)

        # pad image to reduce edge effects
        pad = motion_pixels
        img_pad = np.pad(img / 255.0, pad, mode='reflect')

        # Wiener Deconvolution
        restored = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
        restored = restored[pad:-pad, pad:-pad] * 255
        restored = np.clip(restored, 0, 255).astype(np.uint8)

        score = detect_score(restored)

        # save best result
        if score > best_score:
            best_score = score
            best_angle = angle
            best_length = motion_pixels
            restoredW = restored

    print('Finished length:', motion_pixels)


# Richardson-Lucy deconvolution
if best_angle is not None:
    kernel = make_kernel(best_length, best_angle)

    pad = best_length
    img_pad = np.pad(img / 255.0, pad, mode='reflect')

    restoredRL = richardson_lucy(img_pad, kernel,
                                num_iter=iterations, clip=False)

    restoredRL = restoredRL[pad:-pad, pad:-pad] * 255
    restoredRL = np.clip(restoredRL, 0, 255).astype(np.uint8)

else:
    print('No improved detection found.')
    restoredRL = img.astype(np.uint8)


# Evaluate Images
psnr_orig, ssim_orig = evaluate_image(img, ref)
psnr_W, ssim_W = evaluate_image(restoredW, ref)
psnr_RL, ssim_RL = evaluate_image(restoredRL, ref)


# Print Results
print('Best blur angle:', best_angle)
print('Best motion length:', best_length)

print('\nOriginal Blurred Image')
print('Decision margin:', decision_margin(img))
print('Image quality:', image_quality(img))
print('Detection score:', detect_score(img))
print('PSNR:', psnr_orig)
print('SSIM:', ssim_orig)

print('\nWiener Deconvolution')
print('Decision margin:', decision_margin(restoredW))
print('Image quality:', image_quality(restoredW))
print('Detection score:', detect_score(restoredW))
print('PSNR:', psnr_W)
print('SSIM:', ssim_W)

print('\nRichardson-Lucy Deconvolution')
print('Decision margin:', decision_margin(restoredRL))
print('Image quality:', image_quality(restoredRL))
print('Detection score:', detect_score(restoredRL))
print('PSNR:', psnr_RL)
print('SSIM:', ssim_RL)


# Save Restored Images
cv2.imwrite(folder + 'restored_wiener.png', restoredW)
cv2.imwrite(folder + 'restored_rl.png', restoredRL)

# Compare Images
fig, ax = plt.subplots(1, 4, figsize=(18, 5))

ax[0].imshow(ref, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Original Image')

ax[1].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[1].set_title(f'Blurred Image\nPSNR: {psnr_orig:.2f} dB\nSSIM: {ssim_orig:.4f}')

ax[2].imshow(restoredW, cmap='gray', vmin=0, vmax=255)
ax[2].set_title(f'Wiener Restored\nPSNR: {psnr_W:.2f} dB\nSSIM: {ssim_W:.4f}')

ax[3].imshow(restoredRL, cmap='gray', vmin=0, vmax=255)
ax[3].set_title(f'Richardson-Lucy Restored\nPSNR: {psnr_RL:.2f} dB\nSSIM: {ssim_RL:.4f}')

for a in ax:
    a.axis('off')

plt.tight_layout()
plt.savefig('AprilTag/DecisionMargins/' + str(comp_image) + '_comparison.png',
            dpi=300, bbox_inches='tight')
plt.show()