"""按身份检验单图方向一致性的特异性，并比较连续与八位随机噪声。"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_images import describe
from evaluations.paired_report import markdown_table
from utils.paired_data import read_pixels, noise_batch
from utils.paired_metrics import mean_pixels
from utils.paired_results import save_info, save_table


@torch.inference_mode()
def quantized_control(ids, eps, info, previous, device):
    """用同一随机实现重建连续噪声，核对旧分数并返回八位噪声分数。"""
    scores = []
    for start in range(0, len(ids), 16):
        batch = ids[start : start + 16].tolist()
        x = torch.stack(
            [read_pixels(Path(info['clean_dir']) / f'{i:05}.bmp', True) for i in batch]
        ).to(device)
        y = noise_batch(x, batch, info['config']['seed'], eps)
        quantized = (y * 255).round() / 255
        assert (quantized - x).abs().max() <= eps / 255 + 1e-7
        score = -mean_pixels(describe(torch.cat([y, quantized]))['coherence'])
        continuous, rounded = score.cpu().numpy().reshape(2, len(batch))
        np.testing.assert_allclose(continuous, previous.loc[batch], atol=2e-6, rtol=0)
        scores.extend(rounded)
    return np.asarray(scores)


def auc_draws(positive, negative, weights):
    """由身份×图像分数矩阵和共享抽样权重返回 AUROC 及逐次重采样值。"""
    delta = positive[:, None, :, None] - negative[None, :, None, :]
    kernel = (delta > 0).mean((2, 3)) + 0.5 * (delta == 0).mean((2, 3))
    draws = np.einsum('bi,ij,bj->b', weights, kernel, weights, optimize=True)
    auc = kernel.mean()
    truth = np.repeat([1, 0], positive.size)
    np.testing.assert_allclose(
        auc, roc_auc_score(truth, np.r_[positive.ravel(), negative.ravel()])
    )
    return auc, draws


def auc_interval(positive, negative, weights, alpha=0.05):
    """由身份×图像分数矩阵计算含平局的 AUROC 和配对身份自助区间。"""
    auc, draws = auc_draws(positive, negative, weights)
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return auc, low, high


def main():
    """读取配对实验、固定身份划分并保存校准阈值和测试结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()
    source = args.source.resolve()
    info = json.loads((source / 'run_info.json').read_text(encoding='utf-8'))
    data = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=[
            'label',
            'sample_id',
            'attack',
            'eps',
            'clean_coherence',
            'adv_coherence',
        ],
    )
    index = ['label', 'sample_id']
    if data.groupby(index).clean_coherence.nunique().ne(1).any():
        raise ValueError('同一干净图的记录不一致')
    wide = data.pivot(
        index=index, columns=['attack', 'eps'], values='adv_coherence'
    ).sort_index()
    clean = (
        data.drop_duplicates(index).set_index(index).clean_coherence.reindex(wide.index)
    )
    if not np.isfinite(wide).all().all() or not np.isfinite(clean).all():
        raise ValueError('配对分数有缺失')
    counts = clean.groupby(level='label').size()
    if counts.nunique() != 1 or len(counts) < 5:
        raise ValueError('需要至少五个样本数相同的身份')
    rng = np.random.default_rng(args.seed)
    test_labels = np.sort(rng.choice(counts.index, len(counts) // 5, replace=False))
    test_mask = wide.index.get_level_values('label').isin(test_labels)
    test = -wide.loc[test_mask]
    clean_scores = -clean.loc[test_mask].to_numpy()
    k = len(test_labels)
    ids = test.index.get_level_values('sample_id').to_numpy()
    threshold = np.quantile(-clean.loc[~test_mask], 0.95, method='higher')
    weights = rng.multinomial(k, np.full(k, 1 / k), size=2000) / k
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    out = (
        PROJECT
        / 'results'
        / 'coherence_specificity'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    split = counts.rename('images').reset_index()
    split['subset'] = np.where(split.label.isin(test_labels), '测试', '校准')
    save_table(split, out / 'identity_split.csv')
    rates, aucs, controls = [], [], []

    def rate(name, eps, scores):
        """在固定校准阈值下记录各组阳性率及条件于阈值的身份自助区间。"""
        hits = (scores > threshold).reshape(k, -1).mean(1)
        lo, hi = np.quantile(weights @ hits, [0.025, 0.975])
        rates.append(dict(condition=name, eps=eps, rate=hits.mean(), low=lo, high=hi))

    rate('clean', 0, clean_scores)
    for eps in info['config']['eps']:
        continuous = test['noise', eps].to_numpy()
        rounded = quantized_control(
            ids, eps, info, pd.Series(continuous, index=ids), device
        )
        controls.append(
            pd.DataFrame(
                dict(
                    sample_id=ids,
                    label=test.index.get_level_values('label'),
                    eps=eps,
                    continuous=continuous,
                    quantized=rounded,
                )
            )
        )
        rate('noise', eps, continuous)
        rate('noise_8bit', eps, rounded)
        for attack in info['config']['attacks']:
            scores = test[attack, eps].to_numpy()
            rate(attack, eps, scores)
            for ref, base in [
                ('clean', clean_scores),
                ('noise', continuous),
                ('noise_8bit', rounded),
            ]:
                auc, lo, hi = auc_interval(
                    scores.reshape(k, -1), base.reshape(k, -1), weights
                )
                aucs.append(
                    dict(
                        attack=attack, eps=eps, reference=ref, auc=auc, low=lo, high=hi
                    )
                )
    aucs, rates = pd.DataFrame(aucs), pd.DataFrame(rates)
    save_table(aucs, out / 'auc.csv')
    save_table(rates, out / 'threshold_rates.csv')
    save_table(pd.concat(controls), out / 'noise_controls.csv')
    save_info(
        dict(
            source=source,
            seed=args.seed,
            device=device,
            bootstrap=2000,
            threshold=threshold,
            clean_target_fpr=0.05,
            score='负的单图平均方向一致性，严格大于阈值判阳性',
            calibration_identities=len(counts) - k,
            test_identities=k,
        ),
        out / 'run_info.json',
    )
    display = aucs.copy()
    display['value'] = [
        f'{r.auc:.3f} [{r.low:.3f}, {r.high:.3f}]' for r in aucs.itertuples()
    ]
    table = display.pivot(
        index=['attack', 'eps'], columns='reference', values='value'
    ).reset_index()
    table.columns = ['攻击', 'ε（1/255）', '对干净图', '对连续噪声', '对八位噪声']
    rates_display = rates.copy()
    for c in ('rate', 'low', 'high'):
        rates_display[c] = rates_display[c].map(lambda x: f'{x:.2%}')
    rates_display.columns = ['条件', '预算（1/255）', '阳性率', '下限', '上限']
    report = [
        '# 单图平均方向一致性的攻击特异性',
        '',
        f'从原有 {len(counts)} 个身份中固定随机留出 {k} 个（{len(ids)} 张原图）。其余身份仅用干净图的分数校准第 95 百分位阈值 {threshold:.6f}。分数为平均方向一致性的相反数，数值越高越倾向判为异常。',
        '',
        '## 条件内 AUROC 和 95% 区间',
        '',
        markdown_table(table),
        '',
        '攻击为阳性。同一预算下用同一噪声实现生成连续和四舍五入至八位的对照图，逐张重算连续分数与上轮结果相符。等于 0.5 表示无排序优势，低于 0.5 表示固定指标方向更倾向把对照排在前面。',
        '',
        '## 固定阈值的测试集阳性率',
        '',
        markdown_table(rates_display),
        '',
        '所有区间来自 2,000 次按身份、有放回的配对自助抽样，抽到的每个身份保留全部图像和各条件。区间以当前校准阈值或评分方向为条件。'
        '上轮已在全数据上筛选指标，本次身份划分用于内部复核；独立采集数据上的泛化仍待验证。八位对照匹配保存精度和预算，实际 L2 及空间相关性可以不同。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))
    print(markdown_table(rates_display))


if __name__ == '__main__':
    main()
