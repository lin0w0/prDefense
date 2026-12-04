"""核对并汇总四个完整 CR_CompCode 运行，按手掌和图像配对。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/cr_compcode'
METHODS = ['cnn_raw', 'paper_cos', 'paper_crc', 'current_cos', 'current_crc',
           'current_final', 'crc_final']
COMPARISONS = [('crc_final', 'current_final'), ('crc_final', 'paper_crc'),
               ('current_final', 'paper_crc')]


def load_full_results():
    frames = []
    for model in ['resnet18', 'vgg16']:
        directories = sorted((ROOT / 'outputs/adv').glob(f'*/{model}/*/session2'))
        expected = {'clean'}
        for directory in directories:
            info = json.loads((directory / 'run_info.json').read_text(encoding='utf-8-sig'))
            assert info['metrics']['images'] == 6000 and info['model'] == model
            expected.add(f'{directory.parents[2].name}_{directory.parent.name}')
        for protocol in ['native', 'shared_roi']:
            folder = RESULTS / f'{model}_all'
            if protocol == 'shared_roi':
                folder /= protocol
            data = pd.read_csv(folder / 'paired_predictions.csv')
            assert set(data.condition) == expected
            assert not data.duplicated(['condition', 'sample']).any()
            assert (data.groupby('condition')['sample'].count() == 6000).all()
            assert data['sample'].between(1, 6000).all()
            assert (data.label == (data['sample'] - 1) // 10).all()
            assert data[METHODS].isin(range(600)).all().all()
            counts = data[METHODS].eq(data.label, axis=0).groupby(data.condition).sum()
            recorded = pd.read_csv(folder / 'correct_counts.csv').set_index('condition')
            pd.testing.assert_frame_equal(counts, recorded.loc[counts.index, METHODS])
            frames.append(data.assign(protocol=protocol, model=model))
    data = pd.concat(frames, ignore_index=True)
    keys = ['model', 'condition', 'sample']
    native, shared = [data[data.protocol == p].set_index(keys).sort_index()
                      for p in ['native', 'shared_roi']]
    pd.testing.assert_frame_equal(native[['label', 'paper_crc', 'paper_cos']],
                                  shared[['label', 'paper_crc', 'paper_cos']])
    pd.testing.assert_frame_equal(native.xs('clean', level='condition')[METHODS],
                                  shared.xs('clean', level='condition')[METHODS])
    return data


def main():
    data = load_full_results()
    keys = ['protocol', 'model', 'condition']
    correct = data[METHODS].eq(data.label, axis=0).astype(int)
    rates = correct.groupby([data[key] for key in keys]).mean().mul(100)
    rates.to_csv(RESULTS / 'full_rank1_pct.csv', float_format='%.5f')
    # Keep all images, models, and attack variants of a given palm together.
    draws = np.random.default_rng(20261203).multinomial(
        600, np.full(600, 1 / 600), size=20000).astype(float)
    paired = data[keys + ['label']].copy()
    contrasts = []
    for method, baseline in COMPARISONS:
        name = f'{method}_minus_{baseline}'
        paired[name] = correct[method] - correct[baseline]
        contrasts.append(name)
    rows = []
    def summarize(group, protocol, model, condition):
        palm = group.groupby('label')[contrasts].mean().sort_index() * 100
        ci = np.percentile(draws @ palm.to_numpy() / len(palm), [2.5, 97.5], axis=0)
        for idx, contrast in enumerate(contrasts):
            rows.append(dict(protocol=protocol, model=model, condition=condition,
                             contrast=contrast, delta_pp=palm[contrast].mean(),
                             lower_pp=ci[0, idx], upper_pp=ci[1, idx],
                             wins=int(group[contrast].eq(1).sum()),
                             losses=int(group[contrast].eq(-1).sum())))
    for labels, group in paired.groupby(keys):
        summarize(group, *labels)
    for protocol, group in paired.groupby('protocol'):
        summarize(group[group.condition != 'clean'], protocol, 'both', 'attack_mean')
    pd.DataFrame(rows).to_csv(RESULTS / 'full_paired_differences.csv', index=False,
                              float_format='%.5f')
    print(rates[['paper_crc', 'current_final', 'crc_final']].round(2).to_string())


if __name__ == '__main__':
    main()
