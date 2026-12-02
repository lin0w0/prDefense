"""用保存的图像检验单图模型响应及固定平滑变换的一致性。"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_images import smooth
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.evaluate_coherence_specificity import auc_interval
from utils.paired_data import identity, noise_batch, read_pixels
from utils.paired_metrics import vector_metrics
from utils.paired_results import save_info, save_table

NAMES = {
    'gap': '前两类间隔取负',
    'embedding': '平滑前后身份向量相对 L2',
    'js': '平滑前后预测分布 JS 散度',
}
SEED = 20261204
ORDER = [
    ('cw', 1),
    ('pgd', 4),
    ('bim', 1),
    ('apgd', 1),
    ('pgd', 1),
    ('cw', 4),
    ('bim', 4),
    ('apgd', 4),
]


def measure(adapter, x, features):
    """输入单图批量，返回固定方向的分数，无需标签或配对干净图。"""
    kernel = x.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    both = any(k != 'gap' for k in features)
    output = adapter(torch.cat([x, smooth(x, kernel)]) if both else x)
    logits = next(v.tensor for v in output.values() if v.kind == 'logits')
    scores = {}
    if 'gap' in features:
        best = logits[: len(x)].topk(2).values
        scores['gap'] = best[:, 1] - best[:, 0]
    if 'embedding' in features:
        embedding = next(v.tensor for v in output.values() if v.kind == 'embedding')
        scores['embedding'] = vector_metrics(*embedding.chunk(2))['rel_l2']
    if 'js' in features:
        p, q = logits.double().log_softmax(1).chunk(2)
        m = torch.logaddexp(p, q) - math.log(2)
        scores['js'] = ((p.exp() * (p - m) + q.exp() * (q - m)).sum(1) / 2).clamp_min(0)
    result = pd.DataFrame({k: v.cpu().numpy() for k, v in scores.items()})
    if not np.isfinite(result).all().all():
        raise ValueError('评分出现非有限值')
    return result


def collect(adapter, ids, conditions, info, device, features):
    """对同一批编号构造指定条件，检查扰动并返回逐张分数。"""
    rows = []
    clean_dir = Path(info['clean_dir'])
    for start in range(0, len(ids), 12):
        batch = ids[start : start + 12]
        x = torch.stack(
            [read_pixels(clean_dir / f'{i:05}.bmp', True) for i in batch]
        ).to(device)
        for name, eps in conditions:
            if name == 'clean':
                y = x
            elif name == 'noise':
                y = (noise_batch(x, batch, SEED + 1, eps) * 255).round() / 255
            else:
                directory = (
                    Path(info['adv_root'])
                    / name
                    / info['config']['model']
                    / f'eps{eps}'
                    / clean_dir.name
                )
                y = torch.stack(
                    [read_pixels(directory / f'{i:05}.png', False) for i in batch]
                ).to(device)
            if (y - x).abs().max() > eps / 255 + 1e-7:
                raise ValueError('像素预算核对失败')
            rows.append(
                measure(adapter, y, features).assign(
                    sample_id=batch,
                    label=[identity(i) for i in batch],
                    condition=name,
                    eps=eps,
                )
            )
    return pd.concat(rows, ignore_index=True)


@torch.inference_mode()
def main():
    """按身份隔离校准、初筛和复核，未通过必要条件的分数提前停止。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    prior = parser.parse_args().prior.resolve()
    previous = json.loads((prior / 'plan.json').read_text(encoding='utf-8'))
    source = Path(previous['source'])
    info = json.loads((source / 'run_info.json').read_text(encoding='utf-8'))
    pool = set(
        pd.read_csv(Path(previous['prior']) / 'identity_split.csv')
        .query("subset=='校准'")
        .label
    )
    for file in prior.glob('stage_*_samples.csv'):
        pool -= set(pd.read_csv(file, usecols=['label']).label)
    rng = np.random.default_rng(SEED)
    subsets = rng.choice(sorted(pool), size=(3, 80), replace=False)
    records = pd.read_csv(
        source / 'sample_level_results.csv', usecols=['sample_id', 'label']
    ).drop_duplicates()
    by_id = records.groupby('label').sample_id
    ids = [
        sorted(
            int(i)
            for label in subset
            for i in rng.choice(by_id.get_group(label), 3, replace=False)
        )
        for subset in subsets
    ]
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model, meta = load_pretrained(info['model']['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    out = (
        PROJECT
        / 'results'
        / 'model_response_screen'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            source=source,
            prior=prior,
            seed=SEED,
            noise_seed=SEED + 1,
            weights=meta['weights'],
            device=device,
            features=NAMES,
            smoothing='反射边界，3×3 二项核，步长 1',
            subsets=ids,
            order=ORDER,
            threshold='三个校准阴性组各自第95百分位（higher）取最大值；严格大于判阳性',
            stopping='任一参照下固定方向 AUROC 校正上界小于 0.76 即停止。最多 3×8×2 次比较，配对身份重采样 20000 次。',
            target='各阴性组误报率≤5%，各攻击条件检出率≥80%',
        ),
        out / 'plan.json',
    )
    active = list(NAMES)
    controls = [('clean', 0), ('noise', 1), ('noise', 4)]
    calibration = collect(adapter, ids[0], controls, info, device, active)
    save_table(calibration, out / 'calibration.csv')
    thresholds = (
        calibration.groupby(['condition', 'eps'])[active]
        .quantile(0.95, interpolation='higher')
        .max()
    )
    save_info(thresholds.to_dict(), out / 'thresholds.json')
    rows = []
    for index, (attack, eps) in enumerate(ORDER):
        batch_ids = ids[1 if index == 0 else 2]
        data = collect(
            adapter,
            batch_ids,
            [('clean', 0), ('noise', eps), (attack, eps)],
            info,
            device,
            active,
        )
        save_table(data, out / f'{attack}_{eps}_samples.csv')
        weights = rng.multinomial(80, np.full(80, 1 / 80), size=20000) / 80
        retained = []
        for key in active:
            table = data.pivot(
                index=['label', 'sample_id'], columns='condition', values=key
            ).sort_index()
            positive = table[attack].to_numpy().reshape(80, 3)
            threshold = thresholds[key]
            row = dict(
                attack=attack,
                eps=eps,
                feature=key,
                threshold=threshold,
                tpr=(positive > threshold).mean(),
            )
            for ref in ('clean', 'noise'):
                negative = table[ref].to_numpy().reshape(80, 3)
                auc, lo, hi = auc_interval(positive, negative, weights, alpha=0.05 / 48)
                row.update(
                    {
                        ref + '_auc': auc,
                        ref + '_low': lo,
                        ref + '_high': hi,
                        ref + '_fpr': (negative > threshold).mean(),
                    }
                )
            row['retain'] = min(row['clean_high'], row['noise_high']) >= 0.76
            if row['retain']:
                retained.append(key)
            rows.append(row)
        active = retained
        if not active:
            break
    result = pd.DataFrame(rows)
    save_table(result, out / 'summary.csv')
    table = pd.DataFrame(
        {
            '攻击': result.attack,
            '预算（1/255）': result.eps,
            '分数': result.feature.map(NAMES),
            '检出率': result.tpr.map('{:.1%}'.format),
            '干净误报': result.clean_fpr.map('{:.1%}'.format),
            '噪声误报': result.noise_fpr.map('{:.1%}'.format),
            '对干净图 AUROC': result.clean_auc.map('{:.3f}'.format),
            '对噪声 AUROC': result.noise_auc.map('{:.3f}'.format),
            '两项校正上界中的较小值': result[['clean_high', 'noise_high']]
            .min(axis=1)
            .map('{:.3f}'.format),
            '决定': np.where(result.retain, '保留', '停止'),
        }
    )
    report = [
        '# 单图模型响应的小样本筛查',
        '',
        '三个身份子集各含 80 个身份，每身份 3 图。校准只使用干净图及 1/255、4/255 的八位均匀噪声。CW 1/255 使用独立初筛集，此后各攻击共用第三个身份集。所有分数的异常方向预先固定为越大越异常。平滑采用 3×3 二项核，评分时不使用身份标签。',
        '',
        markdown_table(table),
        '',
        '阈值统一用于所有预算。以干净与噪声分别作阴性，目标为误报率 ≤5% 时检出率 ≥80%。'
        '满足这个目标需要 AUROC ≥0.76；对任一参照的校正上界低于 0.76 即停止。保留仅表示尚未被面积界排除，实际工作点见检出率和误报率。'
        '区间以身份为单位配对重采样 20,000 次，并对最多 48 个双侧比较作 Bonferroni 调整。试验属于同一采集批次的内部筛查。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
