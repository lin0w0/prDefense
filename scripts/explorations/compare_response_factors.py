"""固定评分规则，在同一批掌纹上分解攻击类型与预算的 AUROC 差异。"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.evaluate_coherence_specificity import auc_draws
from scripts.explorations.screen_model_responses import collect, NAMES, SEED
from utils.paired_data import identity
from utils.paired_results import save_info, save_table


def read_json(path):
    """读取实验参数文件并返回参数字典。"""
    return json.loads(path.read_text(encoding='utf-8'))


def select_ids(previous, rng, excluded_labels=()):
    """从此前三个小实验的测试及模型校准用身份之外，抽取80个身份各3张。"""
    texture = Path(previous['prior'])
    first = Path(read_json(texture / 'plan.json')['prior'])
    pool = set(pd.read_csv(first / 'identity_split.csv').query("subset=='校准'").label)
    pool.difference_update(excluded_labels)
    for path in texture.glob('stage_*_samples.csv'):
        pool -= set(pd.read_csv(path, usecols=['label']).label)
    for group in previous['subsets']:
        pool -= {identity(i) for i in group}
    records = (
        pd.read_csv(
            Path(previous['source']) / 'sample_level_results.csv',
            usecols=['sample_id', 'label'],
        )
        .drop_duplicates()
        .groupby('label')
        .sample_id
    )
    return sorted(
        int(i)
        for label in rng.choice(sorted(pool), 80, replace=False)
        for i in rng.choice(records.get_group(label), 3, replace=False)
    )


@torch.inference_mode()
def main():
    """复用原模型和阈值，计算四个条件、简单效应与差中之差。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    prior = parser.parse_args().prior.resolve()
    previous = read_json(prior / 'plan.json')
    info = read_json(Path(previous['source']) / 'run_info.json')
    thresholds = read_json(prior / 'thresholds.json')
    rng = np.random.default_rng(20261206)
    ids = select_ids(previous, rng)
    cells = [('cw', 1), ('cw', 4), ('pgd', 1), ('pgd', 4)]
    contrasts = {
        '同预算攻击差 ε1': [-1, 0, 1, 0],
        '同预算攻击差 ε4': [0, -1, 0, 1],
        'CW 预算差': [-1, 1, 0, 0],
        'PGD 预算差': [0, 0, -1, 1],
        '交互（PGD 预算差减 CW 预算差）': [1, -1, -1, 1],
    }
    out = (
        PROJECT
        / 'results'
        / 'response_factors'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    save_info(
        dict(
            prior=prior,
            thresholds=thresholds,
            ids=ids,
            seed=20261206,
            noise_seed=SEED + 1,
            cells=cells,
            contrasts=contrasts,
            device=str(device),
            primary='同预算八位噪声参照；15个配对差值区间作 Bonferroni 校正。干净参照用于检查对照分布变化。',
        ),
        out / 'plan.json',
    )
    model, meta = load_pretrained(previous['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    frame = collect(
        adapter,
        ids,
        [('clean', 0), ('noise', 1), ('noise', 4), *cells],
        info,
        device,
        list(NAMES),
    )
    save_table(frame, out / 'sample_scores.csv')
    weights = rng.multinomial(80, np.full(80, 1 / 80), size=20000) / 80
    summaries, effects = [], []
    for feature in NAMES:
        table = frame.pivot(
            index=['label', 'sample_id'], columns=['condition', 'eps'], values=feature
        ).sort_index()
        if (
            table.shape != (240, 7)
            or not np.isfinite(table).all().all()
            or not table.groupby(level=0).size().eq(3).all()
        ):
            raise ValueError('七项条件未在相同的80个身份上正确配对')
        for reference in ('noise', 'clean'):
            vectors = []
            for attack, eps in cells:
                a = table[attack, eps].to_numpy().reshape(80, 3)
                b = (
                    table[reference, eps if reference == 'noise' else 0]
                    .to_numpy()
                    .reshape(80, 3)
                )
                auc, draws = auc_draws(a, b, weights)
                vectors.append(np.r_[auc, draws])
                lo, hi = np.quantile(draws, [0.025, 0.975])
                summaries.append(
                    dict(
                        feature=feature,
                        attack=attack,
                        eps=eps,
                        reference=reference,
                        auc=auc,
                        low=lo,
                        high=hi,
                        tpr=(a > thresholds[feature]).mean(),
                        fpr=(b > thresholds[feature]).mean(),
                    )
                )
            for name, coeff in contrasts.items():
                values = np.array(coeff) @ np.array(vectors)
                alpha = 0.05 / (len(NAMES) * len(contrasts))
                lo, hi = np.quantile(values[1:], [alpha / 2, 1 - alpha / 2])
                effects.append(
                    dict(
                        feature=feature,
                        reference=reference,
                        contrast=name,
                        estimate=values[0],
                        low=lo,
                        high=hi,
                    )
                )
    summary = pd.DataFrame(summaries)
    effect = pd.DataFrame(effects)
    save_table(summary, out / 'performance.csv')
    save_table(effect, out / 'contrasts.csv')
    primary = summary.query("reference=='noise'").pivot(
        index='feature', columns=['attack', 'eps'], values='auc'
    )
    primary.columns = [f'{a.upper()} {eps}/255' for a, eps in primary.columns]
    primary = (
        primary.rename(index=NAMES)
        .rename_axis('指标')
        .map('{:.3f}'.format)
        .reset_index()
    )
    tab = effect.query("reference=='noise'").copy()
    tab['指标'] = tab.feature.map(NAMES)
    tab['估计值与校正区间'] = [
        f'{r.estimate:+.3f} [{r.low:+.3f}, {r.high:+.3f}]' for r in tab.itertuples()
    ]
    report = [
        '# 模型响应的攻击类型与预算配对实验',
        '',
        '固定上轮 ResNet18、3×3 平滑、评分方向及校准阈值。80个身份各3张，四个攻击条件与两组八位均匀噪声均使用相同原图。攻击差为 PGD 减 CW；预算差为 4/255 减 1/255。',
        '',
        '## 相对同预算噪声的 AUROC',
        '',
        markdown_table(primary),
        '',
        '## 配对差值',
        '',
        markdown_table(
            tab.rename(columns={'contrast': '比较'})[
                ['指标', '比较', '估计值与校正区间']
            ]
        ),
        '',
        '按身份配对重采样20,000次。主要参照为同预算噪声，15个差值区间作族内多重比较校正。改变预算也改变了对应噪声分布；固定干净参照的结果见 CSV，作为描述性敏感性检查。'
        'AUROC 衡量排序，固定上轮阈值的实际检出率和误报率另列于 performance.csv。'
        '这些对比限于当前模型、攻击实现与保存的样本。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(primary))
    print(tab[['指标', 'contrast', '估计值与校正区间']].to_string(index=False))


if __name__ == '__main__':
    main()
