"""Compare axial orientation changes with archived matched-control margin drops."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.explorations.analyze_shuffled_residuals import permute_residual
from utils.paired_data import read_pixels


def direction(image):
    smooth = gaussian_filter(image.astype('float32'), 1)
    gy, gx = np.gradient(smooth)
    a = gaussian_filter(gx * gx - gy * gy, 2)
    b = gaussian_filter(2 * gx * gy, 2)
    return np.arctan2(b, a), np.hypot(a, b)


def angular_change(image, clean_angles, mask):
    delta = direction(image)[0][mask] - clean_angles[mask]
    return np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta)))).mean() / 2


def pixels(path, clean):
    return (255 * read_pixels(path, clean)).round().byte().numpy().squeeze()


def cohort(run, name):
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    source = Path(plan['source'])
    info = json.loads((source / 'run_info.json').read_text(encoding='utf-8'))
    cfg = info['config']
    clean_dir = Path(info['clean_dir'])
    keys = ['sample_id', 'label', 'attack', 'eps']
    controls = pd.read_csv(run / 'control_samples.csv')
    labels = np.random.default_rng(3817).choice(sorted(controls.label.unique()), 24, replace=False)
    controls = controls[controls.label.isin(labels)]
    scores = pd.read_csv(source / 'sample_level_results.csv', usecols=keys + ['margin_delta'])
    frame = controls.merge(scores, on=keys, validate='many_to_one')
    assert len(frame) == 24 * 3 * 8 * 3
    rows = []
    for (sid, label), batch in frame.groupby(keys[:2]):
        clean = pixels(clean_dir / f'{sid:05}.bmp', True)
        angles, strength = direction(clean)
        inner = strength[8:-8, 8:-8]
        mask = np.zeros(clean.shape, dtype=bool)
        mask[8:-8, 8:-8] = inner > np.quantile(inner, .75)
        for (attack, eps), group in batch.groupby(keys[2:]):
            folder = Path(info['adv_root']) / attack / cfg['model'] / f'eps{eps}' / clean_dir.name
            image = pixels(folder / f'{sid:05}.png', False)
            observed = angular_change(image, angles, mask)
            shifts = []
            for r in group.itertuples():
                seed = [plan['seed'], sid, cfg['attacks'].index(attack), eps, r.repeat]
                control, changed = permute_residual(clean, image, eps, seed)
                np.testing.assert_allclose(changed, r.changed_fraction)
                shifts.append(angular_change(control, angles, mask))
            rows.append(dict(cohort=name, label=label, sample_id=sid, attack=attack, eps=eps,
                             original=observed, shuffled=np.mean(shifts), angle=observed-np.mean(shifts),
                             margin=-group.margin_delta.mean()-group.margin_drop.mean()))
    return pd.DataFrame(rows)


def summarize(group):
    values = group.groupby('label')[['angle', 'margin']].mean().to_numpy()
    rng = np.random.default_rng(9123)
    draws = values[rng.integers(len(values), size=(20000, len(values)))]
    def correlation(x):
        centered = x - x.mean(axis=-2, keepdims=True)
        return (centered[..., 0]*centered[..., 1]).sum(axis=-1) / np.sqrt((centered**2).sum(axis=-2).prod(axis=-1))
    limits = [.025 / 16, 1 - .025 / 16]
    centered = group[['angle','margin']] - group.groupby('label')[['angle','margin']].transform('mean')
    sums = pd.DataFrame(dict(xx=centered.angle**2, yy=centered.margin**2,
                             xy=centered.angle*centered.margin)).groupby(group.label).sum().to_numpy()
    def pooled_r(parts):
        xx, yy, xy = np.moveaxis(parts.sum(axis=-2), -1, 0)
        return xy / np.sqrt(xx * yy)
    within = pooled_r(sums[rng.integers(len(sums), size=(20000, len(sums)))])
    return pd.Series(dict(angle=values[:, 0].mean(), **dict(zip(['angle_lo','angle_hi'],
                         np.quantile(draws[..., 0].mean(axis=1), limits))),
                         within_r=pooled_r(sums), **dict(zip(['within_lo','within_hi'],
                         np.quantile(within, limits))),
                         r=correlation(values), **dict(zip(['r_lo','r_hi'],
                         np.quantile(correlation(draws), limits)))))


if __name__ == '__main__':
    torch.set_num_threads(1)
    runs = ROOT / 'results/shuffled_residuals'
    first = cohort(runs / '20261202_021112_680324', 'initial')
    second = cohort(runs / '20261202_021712_558597', 'held')
    assert set(first.label).isdisjoint(second.label)
    data = pd.concat([first, second])
    out = ROOT / 'results/paired_orientation'
    out.mkdir(exist_ok=True)
    data.to_csv(out / 'samples.csv', index=False)
    summary = data.groupby(['cohort','attack','eps'])[['label','angle','margin']].apply(summarize)
    summary.to_csv(out / 'summary.csv')
    print(summary.round(3).to_string())
