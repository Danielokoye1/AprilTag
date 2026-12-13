import os
import csv
import numpy as np
import cv2
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from center_estimation import rotational_blur, estimate_rotation_center

# Task 1a: estimate the unknown sweep angle (blur magnitude)

# Parameters
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
reference = ROOT + '/45_deg_roll_flat/sharp_midpoint.png'
output = HERE + '/sweep_results/'
max_size = 384
search_fraction = 0.12
n_angle = 1440
candidates = np.arange(2, 60.01, 0.25)

sweeps = [8, 16, 24, 36]
noises = [0, 5, 10, 20]
centers = {'mid': (0, 0), 'near': (.04, 0), 'original': (.075, -.055), 'opposite': (-.08, .06), 'far corner': (.10, .10)}
blind_centers = ['mid', 'original', 'far corner']
blind_noise = 10

def noise_sigma(img):
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    r = cv2.filter2D(img.astype(np.float32), -1, mask)[1:-1, 1:-1]
    return np.sqrt(np.pi / 2) * np.mean(np.abs(r)) / 6

def angle_spectrum(img, center, radius):
    flgs = cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS
    polar = cv2.warpPolar(img.astype(np.float32), (int(radius), n_angle), center, radius, flgs)
    polar = polar[:, int(0.25 * radius):]
    polar = polar - polar.mean(axis=0)
    return np.mean(np.abs(np.fft.rfft(polar, axis=0)) ** 2, axis=1)

def estimate_sweep(img, center, radius):
    P = angle_spectrum(img, center, radius)
    sigma = noise_sigma(img)
    rng = np.random.default_rng(1)
    Pn = np.mean([angle_spectrum(rng.normal(0, sigma, img.shape), center, radius) for i in range(4)], axis=0)
    k_top = int(np.pi * radius)
    snr = uniform_filter1d(P[:k_top] / (Pn[:k_top] + 1e-12), 15)
    good = np.where(snr > 2)[0]
    k_max = max(20, good.max()) if len(good) > 0 else 20

    S = np.log(np.maximum(P - Pn, 1e-3 * P))[1:k_max]
    S = S - uniform_filter1d(S, 25)

    k = np.arange(1, k_max)
    best_sweep, best_score = None, -np.inf
    for sweep in candidates[candidates >= 360 / k_max]:
        model = np.log(np.sinc(k * sweep / 360) ** 2 + 1e-3)
        model = model - uniform_filter1d(model, 25)
        score = np.dot(S, model) / (np.linalg.norm(S) * np.linalg.norm(model))
        if score > best_score:
            best_sweep, best_score = sweep, score

    return best_sweep, best_score

def estimate_center_and_sweep(img, radius):
    best = None
    for sweep in [10, 20, 35]:
        for i in range(2):
            center = estimate_rotation_center(img, sweep, search_fraction=search_fraction)[0]
            sweep, score = estimate_sweep(img, center, radius)
        if best is None or score > best[2]:
            best = (center, sweep, score)
    return best

def make_blurred(sharp, center, sweep, noise):
    blurred = rotational_blur(sharp, center, sweep)
    rng = np.random.default_rng(0)
    return np.clip(blurred + rng.normal(0, noise / 255, sharp.shape), 0, 1).astype(np.float32)


# Load ref image
raw = cv2.imread(reference, cv2.IMREAD_GRAYSCALE)
scale = min(1, max_size / max(raw.shape))
raw = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
sharp = raw.astype(np.float32) / 255
h, w = sharp.shape
m = min(h, w)
mid = (w / 2, h / 2)
radius = m / 2 - max(2, round(m * search_fraction)) - 2

os.makedirs(output, exist_ok=True)

# T1: center known
errors = np.zeros((len(sweeps), len(noises)))
with open(output + 'known_center.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['True sweep', 'Noise', 'Center', 'Estimated sweep', 'Error'])
    for i, sweep in enumerate(sweeps):
        for j, noise in enumerate(noises):
            errs = []
            for name, (fx, fy) in centers.items():
                true = (mid[0] + round(fx * m), mid[1] + round(fy * m))
                est, score = estimate_sweep(make_blurred(sharp, true, sweep, noise), true, radius)
                writer.writerow([sweep, noise, name, est, est - sweep])
                errs.append(abs(est - sweep))
            errors[i, j] = np.median(errs)

print('Median sweep error (deg), rows = sweeps', sweeps, 'cols = noise', noises)
print(np.round(errors, 2))

plt.figure(figsize=(6, 4))
for j, noise in enumerate(noises):
    plt.plot(sweeps, errors[:, j], 'o-', label=f'noise = {noise}')
plt.yscale('symlog', linthresh=1)
plt.xlabel('True sweep (deg)')
plt.ylabel('Median sweep error (deg)')
plt.title('Sweep estimate with known center')
plt.grid(alpha=.25)
plt.legend()
plt.tight_layout()
plt.savefig(output + 'known_center_error.png', dpi=180)
plt.close()

# T2: center and sweep both unknown
with open(output + 'blind.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['True sweep', 'Noise', 'Center', 'Estimated sweep', 'Sweep error', 'Center error (px)'])
    for sweep in sweeps:
        for name in blind_centers:
            fx, fy = centers[name]
            true = (mid[0] + round(fx * m), mid[1] + round(fy * m))
            center, est, score = estimate_center_and_sweep(make_blurred(sharp, true, sweep, blind_noise), radius)
            center_err = np.hypot(center[0] - true[0], center[1] - true[1])
            writer.writerow([sweep, blind_noise, name, est, est - sweep, center_err])
            print(f'Blind: sweep {sweep}, {name}: estimate {est:.2f}, center error {center_err:.1f} px')

true = (mid[0] + round(.075 * m), mid[1] - round(.055 * m))
blurred = make_blurred(sharp, true, 24, 10)
est, score = estimate_sweep(blurred, true, radius)
P = angle_spectrum(blurred, true, radius)
k = np.arange(1, int(np.pi * radius))

plt.figure(figsize=(7, 4))
plt.semilogy(k, P[k], label='Blurred image')
for j in range(1, 8):
    plt.axvline(j * 360 / est, color='k', ls='--', lw=.8, label='Predicted nulls' if j == 1 else None)
plt.xlim(0, k[-1])
plt.xlabel('Angular frequency (cycles per revolution)')
plt.ylabel('Power')
plt.title(f'Angular spectrum, 24 deg sweep (estimate = {est:.2f} deg)')
plt.legend()
plt.tight_layout()
plt.savefig(output + 'spectrum_example.png', dpi=180)
plt.close()

print('Saved results to', output)
