"""CW 4/255: paired change in the relative axial angle of adjacent pixels."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.explorations.check_paired_orientation import direction, pixels, permute_residual


def relation_change(angles, baseline, mask):
    shift = angles.astype(float) - baseline
    total, count = 0., 0
    for axis in (0, 1):
        valid = np.diff(mask.astype(int), axis=axis) == 0
        valid &= np.take(mask, range(1, mask.shape[axis]), axis=axis)
        diff = np.diff(shift, axis=axis)[valid]
        total += np.abs(np.arctan2(np.sin(diff), np.cos(diff))).sum()
        count += diff.size
    if not count:
        raise ValueError('No adjacent high-response pair')
    return np.rad2deg(total / count) / 2


def measure(group, run):
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    info = json.loads((Path(plan['source']) / 'run_info.json').read_text(encoding='utf-8'))
    cfg = info['config']
    folder = Path(info['clean_dir'])
    adv = Path(info['adv_root']) / 'cw' / cfg['model'] / 'eps4' / folder.name
    controls = pd.read_csv(run / 'control_samples.csv').query("attack=='cw' and eps==4")
    fractions = controls.set_index(['sample_id','repeat']).changed_fraction
    rows = []
    for row in group.itertuples():
        sid = row.sample_id
        clean = pixels(folder / f'{sid:05}.bmp', True)
        image = pixels(adv / f'{sid:05}.png', False)
        baseline, strength = direction(clean)
        inner = strength[8:-8, 8:-8]
        mask = np.zeros(clean.shape, dtype=bool)
        mask[8:-8, 8:-8] = inner > np.quantile(inner, .75)
        original = relation_change(direction(image)[0], baseline, mask)
        repeats = []
        for repeat in range(3):
            seed = [plan['seed'], sid, cfg['attacks'].index('cw'), 4, repeat]
            control, changed = permute_residual(clean, image, 4, seed)
            np.testing.assert_allclose(changed, fractions.loc[sid, repeat])
            repeats.append(relation_change(direction(control)[0], baseline, mask))
        rows.append(dict(cohort=row.cohort, label=row.label, sample_id=sid,
                         original=original, shuffled=np.mean(repeats),
                         difference=original-np.mean(repeats), margin=row.margin))
    return pd.DataFrame(rows)


def estimates(group):
    columns = ['difference', 'margin']
    means = group.groupby('label')[columns].mean()
    centered = group[columns] - group.groupby('label')[columns].transform('mean')
    x, y = centered.difference, centered.margin
    moments = pd.DataFrame(dict(xx=x*x, yy=y*y, xy=x*y)).groupby(group.label).sum()
    stats = means.join(moments).to_numpy()
    def calc(rows):
        delta, margin, xx, yy, xy = np.moveaxis(rows.mean(axis=-2), -1, 0)
        return np.stack([delta, margin, xy / np.sqrt(xx*yy)], axis=-1)
    rng = np.random.default_rng(30517)
    draws = calc(stats[rng.integers(len(stats), size=(20000, len(stats)))])
    result = pd.DataFrame([calc(stats), *np.quantile(draws, [.025,.975], axis=0)],
                          index=['estimate','low','high'], columns=['difference','margin','within_r'])
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    prior = pd.read_csv(ROOT/'results/paired_orientation/samples.csv').query("attack=='cw' and eps==4")
    assert len(prior) == 144 and prior.label.nunique() == 48
    runs = ROOT/'results/shuffled_residuals'
    frames = [measure(prior[prior.cohort == name], runs/run) for name, run in
              [('initial','20261202_021112_680324'), ('held','20261202_021712_558597')]]
    data = pd.concat(frames)
    summary = pd.concat({name: estimates(g) for name,g in data.groupby('cohort')},
                        names=['cohort','stat'])
    out = ROOT/'results/neighbor_orientation'
    out.mkdir(exist_ok=True)
    data.to_csv(out/'samples.csv', index=False)
    summary.to_csv(out/'summary.csv')
    print(summary.to_string())
    print(data.groupby('cohort')[['original','shuffled']].mean().to_string())
