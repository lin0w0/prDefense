"""固定残差幅度谱，检验其与原图的位置对应同身份特征响应的关系。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from defense.features import EmbeddingExtractor
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from scripts.explorations.compare_response_factors import read_json
from utils.features import normalize_images
from utils.paired_data import identity, noise_batch, read_pixels
from utils.paired_metrics import predictions
from utils.paired_results import save_info, save_table


def compare(extractor, clean_emb, clean_margin, images, labels):
    """返回相对同一干净图的身份向量夹角、相对距离及真实类别间隔下降。"""
    logits, embedding = extractor.logits_and_embeddings(normalize_images(images))
    a, b = clean_emb.double(), embedding.double()
    u = a / a.norm(dim=1, keepdim=True)
    v = b / b.norm(dim=1, keepdim=True)
    angle = (2 * torch.asin(((u - v).norm(dim=1) / 2).clamp(max=1))).rad2deg()
    stats = predictions(logits, labels)
    return {
        'angle': angle,
        'distance': (a - b).norm(dim=1) / a.norm(dim=1),
        'drop': clean_margin - stats['margin'],
        'pred': stats['pred'],
    }


def measure(extractor, ids, info, device, turn_pair=False):
    """核对原向整数构图；可将两种条件图及其干净参照一起半转后读出。"""
    rows = []
    folder = Path(info['clean_dir'])
    cfg = info['config']
    for i in range(0, len(ids), 12):
        batch = ids[i : i + 12]
        labels = torch.tensor([identity(k) for k in batch], device=device)
        x = torch.stack([read_pixels(folder / f'{k:05}.bmp', True) for k in batch]).to(
            device
        )
        xi = (x * 255).round().short()
        reference = x.flip((-2, -1)) if turn_pair else x
        logits, emb = extractor.logits_and_embeddings(normalize_images(reference))
        clean_stats = predictions(logits, labels)
        margin = clean_stats['margin']
        for name in [*cfg['attacks'], 'noise']:
            for eps in cfg['eps']:
                if name == 'noise':
                    yi = (255 * noise_batch(x, batch, cfg['seed'], eps)).round().short()
                else:
                    path = (
                        Path(info['adv_root'])
                        / name
                        / cfg['model']
                        / f'eps{eps}'
                        / folder.name
                    )
                    y = torch.stack(
                        [read_pixels(path / f'{k:05}.png', False) for k in batch]
                    ).to(device)
                    yi = (y * 255).round().short()
                d = yi - xi
                if d.abs().max() > eps:
                    raise ValueError('原始残差预算异常')
                turn = torch.flip(d, (-2, -1))
                err = (
                    (
                        torch.fft.rfft2(d.double(), norm='ortho').abs()
                        - torch.fft.rfft2(turn.double(), norm='ortho').abs()
                    )
                    .abs()
                    .flatten(1)
                    .amax(1)
                )
                if err.max() > 1e-9:
                    raise ValueError('半转前后幅度谱核对失败')
                rotated = xi + turn
                invalid = ((rotated < 0) | (rotated > 255)).flatten(1).sum(1)
                ok = invalid == 0
                data = {
                    'sample_id': batch,
                    'label': labels.tolist(),
                    'attack': name,
                    'eps': eps,
                    'invalid_pixels': invalid.tolist(),
                    'spectrum_error': err.tolist(),
                    'clean_reference_pred': clean_stats['pred'].tolist(),
                    'clean_reference_margin': margin.tolist(),
                }
                for prefix, pixels in [('original', yi), ('rotated', rotated)]:
                    if turn_pair:
                        pixels = pixels.flip((-2, -1))
                    vals = (
                        compare(
                            extractor,
                            emb[ok],
                            margin[ok],
                            pixels[ok].float() / 255,
                            labels[ok],
                        )
                        if ok.any()
                        else {}
                    )
                    for metric in ('angle', 'distance', 'drop', 'pred'):
                        column = np.full(len(batch), np.nan)
                        if metric in vals:
                            column[ok.cpu().numpy()] = vals[metric].cpu().numpy()
                        data[prefix + '_' + metric] = column
                rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True)


def summarize(valid):
    """同图取差，以身份为集群重采样，所有条件共用抽样权重。"""
    rng = np.random.default_rng(20261219)
    rows = []
    for cohort, sub in valid.groupby('cohort'):
        labels = np.sort(sub.label.unique())
        w = rng.multinomial(
            len(labels), np.full(len(labels), 1 / len(labels)), size=30000
        )
        for (attack, eps), g in sub.groupby(['attack', 'eps']):
            counts = g.groupby('label').size().reindex(labels).to_numpy()
            denom = w @ counts
            for metric in ('angle', 'drop', 'distance'):
                a, b = g['original_' + metric], g['rotated_' + metric]
                delta = a - b
                sums = delta.groupby(g.label).sum().reindex(labels).to_numpy()
                tail = (
                    0.025 / 32
                    if attack != 'noise' and metric in ('angle', 'drop')
                    else 0.025
                )
                lo, hi = np.quantile((w @ sums) / denom, [tail, 1 - tail])
                rows.append(
                    dict(
                        cohort=cohort,
                        attack=attack,
                        eps=eps,
                        metric=metric,
                        n=len(g),
                        original=a.mean(),
                        rotated=b.mean(),
                        excess=delta.mean(),
                        low=lo,
                        high=hi,
                        positive_fraction=(delta > 0).mean(),
                    )
                )
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """用两批已有图像复核空间对应关系，不训练模型、不过滤预测结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', required=True, type=Path)
    geo = parser.parse_args().geometry.resolve()
    plans = [
        read_json(Path(p) / 'plan.json') for p in read_json(geo / 'plan.json')['runs']
    ]
    source = Path(plans[0]['source'])
    info = read_json(source / 'run_info.json')
    if plans[0]['source'] != plans[1]['source'] or {
        identity(i) for i in plans[0]['ids']
    } & {identity(i) for i in plans[1]['ids']}:
        raise ValueError('两批需同来源且身份无交集')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, _ = load_pretrained(info['model']['weights'], device)
    out = (
        PROJECT
        / 'results'
        / 'residual_alignment'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            geometry=geo,
            source=source,
            weights=info['model']['weights'],
            device=str(device),
            seed=20261219,
            repeats=30000,
            primary=['angle', 'drop'],
            rule='固定180度旋转，仅保留所有攻击及噪声条件均无越界的图像编号；不进行裁剪。',
        ),
        out / 'plan.json',
    )
    with EmbeddingExtractor(model) as extractor:
        frames = [
            measure(extractor, p['ids'], info, device).assign(cohort=i)
            for i, p in enumerate(plans, 1)
        ]
    data = pd.concat(frames, ignore_index=True)
    excluded = data.loc[data.invalid_pixels.gt(0), 'sample_id'].unique()
    data['included'] = ~data.sample_id.isin(excluded)
    save_table(data, out / 'samples.csv')
    valid = data[data.included]
    keys = ['sample_id', 'label', 'attack', 'eps']
    source_table = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=keys + ['margin_delta', 'adv_pred', 'f_avgpool_rel_l2'],
    )
    g = valid[valid.attack != 'noise'].merge(
        source_table, on=keys, validate='one_to_one'
    )
    assert (
        len(g) == len(valid[valid.attack != 'noise'])
        and g.original_pred.eq(g.adv_pred).all()
    )
    np.testing.assert_allclose(
        g.original_distance, g.f_avgpool_rel_l2, atol=2e-5, rtol=2e-4
    )
    np.testing.assert_allclose(g.original_drop, -g.margin_delta, atol=3e-4, rtol=3e-4)
    summary = summarize(valid)
    save_table(summary, out / 'condition_summary.csv')
    table = summary[summary.metric == 'angle'].pivot(
        index=['attack', 'eps'], columns='cohort', values=['original', 'rotated']
    )
    table = (
        table.swaplevel(axis=1).sort_index(axis=1).map('{:.2f}'.format).reset_index()
    )
    table.columns = [
        '条件',
        '预算',
        '第一批原始',
        '第一批半转',
        '第二批原始',
        '第二批半转',
    ]
    report = [
        '# 残差与掌纹位置对应的配对检验',
        '',
        '保持干净图不动，以图像中心为轴将其带符号整数残差旋转180度，再叠加到同一张干净图。此操作精确保留残差值及计数、各范数，并保留逐频点幅度谱与循环自相关。'
        '对每张图验证幅度谱，逐像素检查越界；任意条件越界就从所有条件共同剔除该编号。'
        f'原始480个编号，排除 {len(excluded)} 个，余 {valid.sample_id.nunique()} 个。参照组以同种子八位均匀噪声执行相同操作。',
        '',
        '## 身份向量与干净向量的平均夹角（度）',
        '',
        markdown_table(table),
        '',
        '第二个主结局为真实类别分类间隔下降。original 减 rotated 为正表示原始放置产生更大变化。按身份重采样30,000次，对两批、八个攻击条件与两个主结局共32个双侧区间同时校正。噪声及相对 L2 为描述性参照。'
        '本实验改变了扰动与图像纹理的局部对应、与网络采样网格和图像边界的位置关系，以及残差与当地灰度的配对；不能把差异单独归因于某种掌纹结构。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))
    print('排除编号', excluded.tolist())


if __name__ == '__main__':
    main()
