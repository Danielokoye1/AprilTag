import os
import csv
import numpy as np
import cv2

from skimage.restoration import wiener
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Preliminary unknown rotation-center experiment (run from Henry/ or repo root)
# Uses known blur sweep and searches for the center without the sharp reference
# The reference is only used for synthetic data generation and evaluation

# Define Parameters
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
folder = ROOT + '/45_deg_roll_flat/'
reference = folder + 'sharp_midpoint.png'
sweep_deg = 24
noise = 10     
output = HERE + f'/center_results_noise{noise}/'                              # Noise stddev on 0-255 scale
max_size = 384                              # Resize for fast preliminary search
K = 0.005                                   # Wiener SNR
search_fraction = 0.12                      # Search window as a fraction of image size

# Helper Functions
def rotational_blur(sharp, center, sweep_deg, samples=81):
    # Average of rotated copies of the image to simulate rotational blur
    h, w = sharp.shape
    result = np.zeros_like(sharp, dtype=np.float32)

    for ang in np.linspace(-sweep_deg / 2, sweep_deg / 2, samples):
        matrix = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        result += cv2.warpAffine(sharp, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)

    return result / samples

def restore(image, center, radius, sweep_deg, balance=0.005):
    # Wiener deconvolution in polar coordinates around the given center
    h, w = image.shape
    flgs = cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS

    polar = cv2.warpPolar(image, (round(radius), round(2 * np.pi * radius)), center, radius, flgs)

    # Define Kernel for Wiener Deconvolution (odd length)
    length = max(1, round(polar.shape[0] * sweep_deg / 360))
    if length % 2 == 0:
        length += 1

    psf = np.ones((length, 1), dtype=np.float32) / length      # point spread func
    reg = np.zeros((3, 3), dtype=np.float32); reg[1, 1] = 1    # regularizer
    restored_polar = wiener(polar, psf, balance=balance, reg=reg, clip=False)

    restored = cv2.warpPolar(restored_polar.astype(np.float32), (w, h), center, radius, flgs + cv2.WARP_INVERSE_MAP)

    # Pixels outside the transformed circle -> white (background)
    yy, xx = np.ogrid[:h, :w]
    restored[(xx - center[0]) ** 2 + (yy - center[1]) ** 2 >= radius ** 2] = 1

    restored = np.nan_to_num(restored, nan=1.0)            # NaN -> white (background)
    restored = np.clip(restored, 0, 1)

    return restored

def estimate_rotation_center(image, sweep_deg, balance=0.005, search_fraction=0.12):
    h, w = image.shape
    m = min(h, w)
    mid = (w / 2, h / 2)
    span = max(2, round(m * search_fraction))

    # Common radius and common central evaluation region for ALL candidates
    # Radius never extends outside the image for the permitted search bounds
    radius = m / 2 - span - 2
    half = int((radius - np.sqrt(2) * span - 3) / np.sqrt(2))
    if half < 8:
        raise ValueError('Image too small for this search range and shared ROI')
    roi = (slice(int(mid[1]) - half, int(mid[1]) + half), slice(int(mid[0]) - half, int(mid[0]) + half))

    def evaluate(center):
        restored = restore(image, center, radius, sweep_deg, balance)

        # Forward-model consistency: a plausible restoration should reproduce
        # the observed image when blurred again around the candidate center
        predicted = rotational_blur(restored, center, sweep_deg, samples=25)
        residual = float(np.mean((predicted[roi] - image[roi]) ** 2))
        return -residual

    # Coarse grid search over the candidate centers
    offsets = np.linspace(-span, span, 13)
    xs, ys = mid[0] + offsets, mid[1] + offsets
    scores = np.array([[evaluate((float(x), float(y))) for x in xs] for y in ys])

    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    best = (float(xs[ix]), float(ys[iy]))
    best_score = scores[iy, ix]

    # Two finer refinement passes around the best coarse candidate
    step = offsets[1] - offsets[0]
    for delta in (step / 3, step / 9):
        anchor = best
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                c = (anchor[0] + dx * delta, anchor[1] + dy * delta)
                if abs(c[0] - mid[0]) > span or abs(c[1] - mid[1]) > span:
                    continue
                score = evaluate(c)
                if score > best_score:
                    best, best_score = c, score

    return best, radius, roi, xs, ys, scores

# Load reference image as greyscale (resized for a fast search)
raw = cv2.imread(reference, cv2.IMREAD_GRAYSCALE)
if raw is None:
    raise FileNotFoundError(reference)

scale = min(1, max_size / max(raw.shape))
if scale < 1:
    raw = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

sharp = raw.astype(np.float32) / 255
h, w = sharp.shape
m = min(h, w)
mid = (w / 2, h / 2)

# Synthetic data: blur around a true center that is offset from the image center
true = (mid[0] + round(.075 * m), mid[1] - round(.055 * m))
blurred = rotational_blur(sharp, true, sweep_deg)

# Adding noise to the image to simulate camera
rng = np.random.default_rng(0)
blurred = np.clip(blurred + rng.normal(0, noise / 255, sharp.shape), 0, 1).astype(np.float32)

# Estimate the rotation center without using the sharp reference
estimated, radius, roi, xs, ys, scores = estimate_rotation_center(blurred, sweep_deg, K, search_fraction)

# Restore around each candidate center for comparison
methods = {'Blurred': blurred,
           'Image center': restore(blurred, mid, radius, sweep_deg, K),
           'Estimated center': restore(blurred, estimated, radius, sweep_deg, K),
           'True center': restore(blurred, true, radius, sweep_deg, K)}
centers = [None, mid, estimated, true]

os.makedirs(output, exist_ok=True)

# Metrics for each method over the shared ROI
with open(output + 'metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Method', 'PSNR (dB)', 'SSIM', 'Center error (px)', 'Center x', 'Center y'])
    for (name, img), center in zip(methods.items(), centers):
        psnr = peak_signal_noise_ratio(sharp[roi], img[roi], data_range=1)
        ssim = structural_similarity(sharp[roi], img[roi], data_range=1)
        error = np.linalg.norm(np.subtract(center, true)) if center is not None else ''

        writer.writerow([name, psnr, ssim, error, *(center or ('', ''))])
        print(f'{name:18s} PSNR={psnr:.2f} dB  SSIM={ssim:.4f}  center error={error}')

        cv2.imwrite(output + name.lower().replace(' ', '_') + '.png', np.round(img * 255).astype(np.uint8))

print('True:', true, 'Estimated:', estimated, 'Image midpoint:', mid)

# Comparison figure
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
for ax, (name, img) in zip(axes, [('Sharp reference', sharp), *methods.items()]):
    ax.imshow(img[roi], cmap='gray', vmin=0, vmax=1)
    ax.set_title(name)
    ax.axis('off')
fig.suptitle(f'Synthetic off-center rotational blur | {sweep_deg:g}° sweep | noise σ={noise:g} | shared ROI')
fig.tight_layout()
fig.savefig(output + 'comparison.png', dpi=180)
plt.close(fig)

# Heatmap of the coarse candidate-center scores
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.pcolormesh(xs, ys, scores, shading='nearest')
fig.colorbar(im, ax=ax, label='Negative reblur MSE (higher is better)')
for point, label, marker in [(mid, 'Image center', 'x'), (true, 'True center', '+'), (estimated, 'Estimated center', 'o')]:
    ax.scatter(*point, label=label, marker=marker, s=90)
ax.invert_yaxis()
ax.set_aspect('equal')
ax.set(xlabel='x (pixels)', ylabel='y (pixels)', title='Coarse candidate-center scores')
ax.legend()
fig.tight_layout()
fig.savefig(output + 'center_heatmap.png', dpi=180)
plt.close(fig)

# Controlled sensitivity: move horizontally away from the true center
offsets = np.linspace(-.04 * m, .04 * m, 9)
psnr_list, ssim_list = [], []
for dx in offsets:
    result = restore(blurred, (true[0] + float(dx), true[1]), radius, sweep_deg, K)
    psnr_list.append(peak_signal_noise_ratio(sharp[roi], result[roi], data_range=1))
    ssim_list.append(structural_similarity(sharp[roi], result[roi], data_range=1))

np.savetxt(output + 'sensitivity.csv', np.column_stack((offsets, psnr_list, ssim_list)), delimiter=',', header='Horizontal offset (px),PSNR (dB),SSIM', comments='')

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(offsets, psnr_list, 'o-')
ax.axvline(0, linestyle='--')
ax.set(xlabel='Horizontal center error (pixels)', ylabel='PSNR (dB)', title='Sensitivity to incorrect rotation center')
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(output + 'center_sensitivity.png', dpi=180)
plt.close(fig)

print('Saved results to', output)