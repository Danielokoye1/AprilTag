import os
import csv
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from center_estimation import rotational_blur, restore, estimate_rotation_center

# Task 3 test sweep: how well does the blind center estimate hold up across
# sweep angles, noise levels and true-center positions?
# Sweep angle is still assumed known here

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
reference = ROOT + '/45_deg_roll_flat/sharp_midpoint.png'
output = HERE + '/center_sweep_results/'
max_size = 384
K = 0.005
search_fraction = 0.12

sweeps = [8, 16, 24, 36]  # degrees
noises = [0, 5, 10, 20]    # stddev on 0-255 scale
center_offsets = {'mid': (0, 0),
                  'near': (.04, .00),
                  'original': (.075, -.055),
                  'opposite': (-.08, .06),
                  'far corner': (.10, .10)}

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

os.makedirs(output, exist_ok=True)
rows = []
total = len(sweeps) * len(noises) * len(center_offsets)
n = 0
for sweep in sweeps:
    for noise in noises:
        for label, (fx, fy) in center_offsets.items():
            n += 1
            true = (mid[0] + round(fx * m), mid[1] + round(fy * m))
            blurred = rotational_blur(sharp, true, sweep)
            rng = np.random.default_rng(0)
            blurred = np.clip(blurred + rng.normal(0, noise / 255, sharp.shape), 0, 1).astype(np.float32)

            t0 = time.time()
            est, radius, roi, *_ = estimate_rotation_center(blurred, sweep, K, search_fraction)
            runtime = time.time() - t0

            r_est = restore(blurred, est, radius, sweep, K)
            r_true = restore(blurred, true, radius, sweep, K)
            row = {'sweep_deg': sweep, 'noise': noise, 'center_case': label,
                   'true_x': true[0], 'true_y': true[1], 'est_x': est[0], 'est_y': est[1],
                   'center_error_px': float(np.linalg.norm(np.subtract(est, true))),
                   'psnr_blurred': peak_signal_noise_ratio(sharp[roi], blurred[roi], data_range=1),
                   'psnr_est': peak_signal_noise_ratio(sharp[roi], r_est[roi], data_range=1),
                   'psnr_true': peak_signal_noise_ratio(sharp[roi], r_true[roi], data_range=1),
                   'ssim_est': structural_similarity(sharp[roi], r_est[roi], data_range=1),
                   'ssim_true': structural_similarity(sharp[roi], r_true[roi], data_range=1),
                   'runtime_s': runtime}
            rows.append(row)
            print(f'[{n}/{total}] sweep={sweep:2d} noise={noise:2d} {label:10s} '
                  f'err={row["center_error_px"]:.2f}px  PSNR est/true={row["psnr_est"]:.2f}/{row["psnr_true"]:.2f}')

with open(output + 'sweep_results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

def grid(key, reduce=np.mean):
    # sweeps x noises table, aggregated over center positions
    return np.array([[reduce([r[key] for r in rows if r['sweep_deg'] == s and r['noise'] == z])
                      for z in noises] for s in sweeps])

err_mean = grid('center_error_px')
err_max = grid('center_error_px', np.max)
gap = np.array([[np.mean([r['psnr_true'] - r['psnr_est'] for r in rows if r['sweep_deg'] == s and r['noise'] == z])
                 for z in noises] for s in sweeps])

# Summary table (shows mean / worst center error, PSNR lost vs knowing the true center)
with open(output + 'summary.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['sweep_deg', 'noise', 'mean_center_error_px', 'max_center_error_px', 'mean_psnr_gap_db'])
    for i, s in enumerate(sweeps):
        for j, z in enumerate(noises):
            writer.writerow([s, z, err_mean[i, j], err_max[i, j], gap[i, j]])

# fig 1: center error vs noise
fig, ax = plt.subplots(figsize=(6, 4))
for i, s in enumerate(sweeps):
    ax.plot(noises, err_mean[i], 'o-', label=f'{s}° sweep')
ax.set(xlabel='Noise σ (0-255 scale)', ylabel='Mean center error (px)',
       title='Blind center estimate error (avg over 5 center positions)')
ax.grid(alpha=.25)
ax.legend()
fig.tight_layout()
fig.savefig(output + 'center_error_vs_noise.png', dpi=180)
plt.close(fig)

# fig 2: psnr gap heatmap
fig, ax = plt.subplots(figsize=(6, 4))
im = ax.imshow(gap, cmap='viridis', aspect='auto')
ax.set_xticks(range(len(noises)), [str(z) for z in noises])
ax.set_yticks(range(len(sweeps)), [f'{s}°' for s in sweeps])
for i in range(len(sweeps)):
    for j in range(len(noises)):
        ax.text(j, i, f'{gap[i, j]:.2f}', ha='center', va='center', color='w')
fig.colorbar(im, ax=ax, label='PSNR(true center) − PSNR(estimated) [dB]')
ax.set(xlabel='Noise σ', ylabel='Sweep angle', title='Quality lost by estimating the center')
fig.tight_layout()
fig.savefig(output + 'psnr_gap_heatmap.png', dpi=180)
plt.close(fig)

print('Saved results to', output)