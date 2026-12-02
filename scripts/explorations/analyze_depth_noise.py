"""比较已保存攻击和同预算八位噪声从浅层到身份向量的配对偏移。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_features import compare_stages
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import noise_batch, read_pixels
from utils.paired_plots import finish
from utils.paired_results import save_info, save_table


@torch.inference_mode()
def noise_features(samples, info, device):
    """沿用原模型及随机实现，计算八位噪声相对同一干净图的逐层偏移。"""
    model, meta = load_pretrained(info['model']['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    rows = []
    for start in range(0, len(samples), 16):
        batch = samples.iloc[start : start + 16]
        ids = batch.sample_id.tolist()
        x = torch.stack(
            [read_pixels(Path(info['clean_dir']) / f'{i:05}.bmp', True) for i in ids]
        ).to(device)
        clean = adapter(x)
        labels = torch.tensor(batch.label.tolist(), device=device)
        for eps in info['config']['eps']:
            y = noise_batch(x, ids, info['config']['seed'], eps)
            if start == 0:
                probe = compare_stages(clean, adapter(y), labels)
                old = batch[f'continuous_{eps}'].to_numpy()
                embedding = next(k for k, v in clean.items() if v.kind == 'embedding')
                np.testing.assert_allclose(
                    probe[f'f_{embedding}_rel_l2'].cpu(), old, rtol=2e-4, atol=2e-5
                )
            y = (y * 255).round() / 255
            if (y - x).abs().max() > eps / 255 + 1e-7:
                raise ValueError('噪声超过指定预算')
            scores = compare_stages(clean, adapter(y), labels)
            keep = {
                k: v
                for k, v in scores.items()
                if k.startswith('f_') or k == 'margin_delta'
            }
            keep['rmse'] = (y - x).square().mean((1, 2, 3)).sqrt()
            frame = pd.DataFrame(
                torch.stack(list(keep.values()), dim=1).cpu().numpy(),
                columns=list(keep),
            )
            rows.append(
                frame.assign(sample_id=ids, label=batch.label.tolist(), eps=eps)
            )
    return pd.concat(rows, ignore_index=True)


def summarize(data, noise, stages):
    """按身份配对计算各层差值区间，并描述距离与分类间隔变化的关联。"""
    rng = np.random.default_rng(20261208)
    labels = np.sort(noise.label.unique())
    weights = rng.multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=20000
    ) / len(labels)
    native = [name for name in stages]
    views = [
        v
        for name, s in stages.items()
        for v in ([name, name + '_gap'] if s['kind'] == 'map' else [name])
    ]
    groups = list(data.groupby(['attack', 'eps'], sort=False))
    alpha = 0.05 / (len(native) * len(groups))
    result = []
    for (attack, eps), g in groups:
        g = g.set_index(['label', 'sample_id']).sort_index()
        control = noise[noise.eps == eps].set_index(['label', 'sample_id']).sort_index()
        if not g.index.equals(control.index) or g.index.has_duplicates:
            raise ValueError('攻防条件样本编号未一一配对')
        keys = [f'f_{v}_rel_l2' for v in views]
        delta = g[keys] - control[keys]
        by_id = delta.groupby(level='label').mean().loc[labels]
        draws = weights @ by_id.to_numpy()
        for j, (stage, key) in enumerate(zip(views, keys)):
            tail = (alpha if stage in native else 0.05) / 2
            lo, hi = np.quantile(draws[:, j], [tail, 1 - tail])
            cos = f'f_{stage}_cosine'
            result.append(
                dict(
                    attack=attack,
                    eps=eps,
                    stage=stage,
                    n=len(g),
                    attack_mean=g[key].mean(),
                    noise_mean=control[key].mean(),
                    delta=delta[key].mean(),
                    low=lo,
                    high=hi,
                    paired_fraction=(delta[key] > 0).mean(),
                    attack_cosine=g[cos].mean(),
                    noise_cosine=control[cos].mean(),
                    margin_drop_rho=g[key].corr(-g.margin_delta, method='spearman'),
                    attack_rmse=g.rmse.mean(),
                    noise_rmse=control.rmse.mean(),
                )
            )
    return pd.DataFrame(result)


def report(result, stages, out):
    """画出全部条件的逐层曲线，列出平均偏移与噪声对照的差异。"""
    native = list(stages)
    embedding = next(k for k, v in stages.items() if v['kind'] == 'embedding')
    groups = list(result.groupby(['attack', 'eps'], sort=False))
    fig, axes = plt.subplots(
        (len(groups) + 1) // 2,
        2,
        figsize=(12, 2.9 * ((len(groups) + 1) // 2)),
        squeeze=False,
    )
    findings = []
    for ax, ((attack, eps), g) in zip(axes.flat, groups):
        raw = g.set_index('stage').loc[native]
        for col, title in [('attack_mean', '已有攻击'), ('noise_mean', '八位均匀噪声')]:
            ax.plot(native, raw[col], marker='o', label=title)
        ax.set_title(f'{attack.upper()}，ε={eps}/255')
        ax.set_ylabel('平均相对 L2')
        ax.legend()
        above = raw.index[raw.low > 0].tolist()
        stable = next(
            (name for i, name in enumerate(native) if (raw.low.iloc[i:] > 0).all()),
            '无',
        )
        e = raw.loc[embedding]
        findings.append(
            [
                attack,
                eps,
                above[0] if above else '无',
                stable,
                f'{e.attack_mean:.3f}',
                f'{e.noise_mean:.3f}',
                f'{e.paired_fraction:.1%}',
                f'{e.margin_drop_rho:.3f}',
            ]
        )
    finish(fig, out / '逐层偏移.png')
    frame = pd.DataFrame(
        findings,
        columns=[
            '攻击',
            '预算',
            '首次超过噪声',
            '此后各层均超过',
            '身份偏移',
            '噪声身份偏移',
            '逐图超过比例',
            '身份偏移与间隔下降ρ',
        ],
    )
    deltas = result.pivot(index=['attack','eps'],columns='stage',values='delta')
    differences = []
    for stage in native:
        if stage + '_gap' in deltas:
            opposite = deltas[stage] * deltas[stage + '_gap'] < 0
            for (attack,eps), row in deltas[opposite].iterrows():
                differences.append([attack,eps,stage,f'{row[stage]:+.5f}',f'{row[stage + "_gap"]:+.5f}'])
    pooling = pd.DataFrame(differences,columns=['攻击','预算','卷积层','原图层平均差','空间池化后平均差'])
    report_text = [
        '# 掌纹深度特征逐层配对分析',
        '',
        '同一编号的干净图为每个特征距离的参照。使用原实验的攻击结果，将同一均匀噪声实现四舍五入到八位后重新推理。相对 L2 按各层干净张量的范数归一化。',
        '',
        markdown_table(frame),
        '',
        '## 空间平均池化的影响',
        '',
        '下表列出池化前后描述性均值差符号不同的条件。正值表示攻击的配对偏移大于噪声。接近零的差值应结合区间解释。',
        '',
        markdown_table(pooling) if differences else '本次未观察到符号相反的条件。',
        '',
        '“超过”表示攻击减噪声的平均配对差之区间下界大于零。按身份成组重采样20,000次，原始七层对八组条件共56个双侧区间作 Bonferroni 校正。另列卷积层全局池化向量作为描述性比较，使用逐项95%区间。间隔下降为干净真实类别间隔减攻击后间隔。',
        '',
        '各层的完整差值、余弦、相关系数、实际像素 RMSE 和逐图超过率见 layer_comparison.csv；layer4 的池化向量与 avgpool 表达同一身份特征。'
        '各层分母、激活尺度和表示不同，曲线用于比较同层攻击与噪声差异。两者匹配 L∞ 上限与八位精度，实际 L2 可以不同。'
        '这些结果需要配对干净图，并不直接衡量单图检测能力。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report_text) + '\n', encoding='utf-8')
    print(markdown_table(frame))


def main():
    """复用全量逐样本表，补算量化噪声并验证全部条件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    source = parser.parse_args().source.resolve()
    info = read_json(source / 'run_info.json')
    stages = info['stages']
    out = (
        PROJECT
        / 'results'
        / 'depth_noise'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = select_device('auto')
    data = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=lambda col: (
            col.startswith('f_')
            or col in ('sample_id', 'label', 'eps', 'attack', 'margin_delta', 'rmse')
        ),
    )
    emb = next(k for k, v in stages.items() if v['kind'] == 'embedding')
    samples = data[data.attack == 'noise'].pivot(
        index=['label', 'sample_id'], columns='eps', values=f'f_{emb}_rel_l2'
    )
    samples = samples.add_prefix('continuous_').reset_index().sort_values('sample_id')
    if (
        not samples.groupby('label').size().eq(10).all()
        or len(samples) != info['samples_per_condition']
    ):
        raise ValueError('原实验噪声清单不完整')
    save_info(
        dict(
            source=source,
            device=str(device),
            model=info['model']['weights'],
            stages=stages,
            samples=len(samples),
            noise_seed=info['config']['seed'],
            bootstrap_seed=20261208,
        ),
        out / 'run_info.json',
    )
    print(out, flush=True)
    noise = noise_features(samples, info, device)
    save_table(noise, out / 'quantized_noise_features.csv')
    attacks = data[data.attack != 'noise']
    if set(zip(attacks.attack, attacks.eps)) != {
        (a, e) for a in info['config']['attacks'] for e in info['config']['eps']
    }:
        raise ValueError('攻击条件不完整')
    result = summarize(attacks, noise, stages)
    save_table(result, out / 'layer_comparison.csv')
    report(result, stages, out)


if __name__ == '__main__':
    main()
