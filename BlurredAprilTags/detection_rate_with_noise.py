import numpy as np
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.restoration import wiener
from skimage.restoration import richardson_lucy
from pupil_apriltags import Detector

# Define Parameters
folder = 'AprilTag/BlurredAprilTags/'
motion_lengths = [0, 8, 16, 32, 48, 64, 96, 128]
blur_types = ['horizontal', 'vertical', 'diagonal', 'opp_diagonal']
blur_angles = [0, 90, 45, 135]
K = 0.005
iterations = 20
sigma = 20

# Helper Functions
def make_kernel(motion_pixels, angle):
    blurred_pixels = motion_pixels + 1

    # rotate kernel (accounts for diagonal blur)
    kernel = np.zeros((blurred_pixels, blurred_pixels), dtype=np.float32)
    center = motion_pixels // 2
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = -np.sin(rad)

    for t in np.linspace(-motion_pixels/2, motion_pixels/2, blurred_pixels):
        x = round(center + t * dx)
        y = round(center + t * dy)
        kernel[y, x] += 1

    kernel = kernel / np.sum(kernel)

    return kernel


def deblur_image(img, motion_pixels, angle, K, iterations):

    # no deconvolution needed if there is no blur
    if motion_pixels == 0:
        return img, img

    kernel = make_kernel(motion_pixels, angle)

    # pad image to remove edge effects of the deconvolution
    pad = motion_pixels
    img_pad = np.pad(img / 255.0, pad, mode='reflect')

    # Wiener Deconvolution
    reg = np.zeros((3, 3))
    reg[1, 1] = 1

    restoredW = wiener(img_pad, kernel, balance=K, reg=reg, clip=False)
    restoredW = restoredW[pad:-pad, pad:-pad] * 255.0
    restoredW = np.clip(restoredW, 0, 255).astype(np.uint8)

    # Richardson-Lucy Deconvolution
    restoredRL = richardson_lucy(img_pad, kernel, num_iter=iterations, clip=False)
    restoredRL = restoredRL[pad:-pad, pad:-pad] * 255.0
    restoredRL = np.clip(restoredRL, 0, 255).astype(np.uint8)

    return restoredW, restoredRL


# Define AprilTag Detector
detector = Detector(families='tag36h11')

detection_rates = []
detection_rates_w = []
detection_rates_rl = []

# test various motion blur lengths
for motion_pixels in motion_lengths:

    num_detected = 0
    num_detected_w = 0
    num_detected_rl = 0

    # test various blur directions
    for blur_type, angle in zip(blur_types, blur_angles):

        comp_image = blur_type + '_' + str(motion_pixels) + 'pixel.png'

        # read the img
        img = imread(folder + comp_image, as_gray=True)

        if img.max() <= 1:
            img = img * 255


        noise = np.random.normal(0, sigma, img.shape)
        img_n = np.clip(img + noise, 0, 255).astype(np.uint8)

        # deblur the image
        restoredW, restoredRL = deblur_image(img_n, motion_pixels, angle, K, iterations)

        # detect AprilTags
        tags = detector.detect(img_n)
        tags_w = detector.detect(restoredW)
        tags_rl = detector.detect(restoredRL)

        # check to see if AprilTag is detected
        if len(tags) > 0:
            num_detected += 1

        if len(tags_w) > 0:
            num_detected_w += 1

        if len(tags_rl) > 0:
            num_detected_rl += 1

        print(comp_image)
        print('Original Detected:', len(tags) > 0)
        print('Wiener Detected:', len(tags_w) > 0)
        print('Richardson-Lucy Detected:', len(tags_rl) > 0)

    # calculate detection rates
    detection_rate = num_detected / len(blur_types) * 100
    detection_rate_w = num_detected_w / len(blur_types) * 100
    detection_rate_rl = num_detected_rl / len(blur_types) * 100

    detection_rates.append(detection_rate)
    detection_rates_w.append(detection_rate_w)
    detection_rates_rl.append(detection_rate_rl)

    print('\nMotion Blur:', motion_pixels, 'pixels')
    print('Original Detection Rate:', detection_rate, '%')
    print('Wiener Detection Rate:', detection_rate_w, '%')
    print('Richardson-Lucy Detection Rate:', detection_rate_rl, '%\n')


# plot detection rates
plt.figure(figsize=(9, 5))

plt.plot(motion_lengths, detection_rates, 'o-', label='Blurred Image')
plt.plot(motion_lengths, detection_rates_w, 's-', label='Wiener')
plt.plot(motion_lengths, detection_rates_rl, '^-', label='Richardson-Lucy')

plt.title(f'AprilTag Detection Rate vs Motion Blur Length with Noise\n' 
          f'(K={K}, {iterations} iterations, Noise Sigma={sigma})')
plt.xlabel('Motion Blur Length (pixels)')
plt.ylabel('Detection Rate (%)')
plt.xticks(motion_lengths)
plt.ylim(0, 105)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(folder + 'detection_rate_withNoise_' + str(sigma) + '.png',
            dpi=300, bbox_inches='tight')
plt.show()