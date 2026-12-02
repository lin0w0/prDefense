"""用两批配对样本复核空间平均保留比例在末级残差块中的变化。"""

import argparse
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
from models.resnet_stage4 import Stage4Probe
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import identity, noise_batch, read_pixels
from utils.paired_results import save_info, save_table

NODES = ['input', 'stride', 'pool', 'shortcut', 'block0', 'block1']
NAMES = ['末级输入', '隔点采样', '均值降采样', '捷径', '第一块', '第二块']


def fractions(clean, other):
    """按图计算各节点通道均值分量能量占比，直接验证中心化能量。"""
    result = {}
    for node in NODES:
        d = other[node].double() - clean[node].double()
        mean = d.mean((-2, -1), keepdim=True)
        energy = d.square().sum((1, 2, 3))
        if (energy == 0).any():
            raise ValueError('零变化响应无法定义保留比例')
        common = mean.square().sum((1, 2, 3)) * d.shape[-1] * d.shape[-2]
        torch.testing.assert_close(common + (d - mean).square().sum((1, 2, 3)), energy)
        result[node] = (common / energy).cpu().numpy()
    return pd.DataFrame(result)


def collect(probe, ids, info, device):
    """复用原图、旧攻击及同编号八位均匀噪声，记录各节点的逐样本比例。"""
    cfg = info['config']
    folder = Path(info['clean_dir'])
    rows = []
    for offset in range(0, len(ids), 12):
        batch = ids[offset : offset + 12]
        x = torch.stack([read_pixels(folder / f'{i:05}.bmp', True) for i in batch]).to(
            device
        )
        clean = probe(x)
        if offset == 0:
            torch.testing.assert_close(
                clean['shortcut'], probe.shortcut(clean['input'])
            )
            assert all(v.shape[-2:] == (7, 7) for k, v in clean.items() if k != 'input')
        for eps in cfg['eps']:
            for name in ['noise', *cfg['attacks']]:
                if name == 'noise':
                    y = (noise_batch(x, batch, cfg['seed'], eps) * 255).round() / 255
                else:
                    path = (
                        Path(info['adv_root'])
                        / name
                        / cfg['model']
                        / f'eps{eps}'
                        / folder.name
                    )
                    y = torch.stack(
                        [read_pixels(path / f'{i:05}.png', False) for i in batch]
                    ).to(device)
                rows.append(
                    fractions(clean, probe(y)).assign(
                        condition=name,
                        eps=eps,
                        sample_id=batch,
                        label=[identity(i) for i in batch],
                    )
                )
    return pd.concat(rows, ignore_index=True)


def check_endpoints(data, source, depth):
    """逐张用独立存档的完整范数与池化范数核对末级输入输出的结果。"""
    keys = ['label', 'sample_id', 'eps']
    cols = [
        f'f_{stage}_{metric}'
        for stage in ('layer3', 'layer4')
        for metric in ('l2', 'gap_l2')
    ]
    original = pd.read_csv(
        source / 'sample_level_results.csv', usecols=keys + cols + ['attack']
    ).rename(columns={'attack': 'condition'})
    original = original[original.condition != 'noise']
    noise = pd.read_csv(
        depth / 'quantized_noise_features.csv', usecols=keys + cols
    ).assign(condition='noise')
    matched = data.merge(
        pd.concat([original, noise]),
        on=keys + ['condition'],
        how='left',
        validate='one_to_one',
    )
    for node, stage, area in [('input', 'layer3', 196), ('block1', 'layer4', 49)]:
        expected = area * (matched[f'f_{stage}_gap_l2'] / matched[f'f_{stage}_l2']) ** 2
        np.testing.assert_allclose(matched[node], expected, rtol=0.001, atol=1e-5)


def summarize(samples):
    """对条件图减噪声的同图差值及两个节点对比分别作身份聚类重采样。"""
    rows = []
    rng = np.random.default_rng(20261218)
    for cohort, data in samples.groupby('cohort'):
        n = data.label.nunique()
        weights = rng.multinomial(n, np.full(n, 1 / n), size=50000) / n
        for (name, eps), g in data[data.condition != 'noise'].groupby(
            ['condition', 'eps']
        ):
            keys = ['label', 'sample_id']
            a = g.set_index(keys).sort_index()[NODES]
            b = (
                data[(data.condition == 'noise') & (data.eps == eps)]
                .set_index(keys)
                .sort_index()[NODES]
            )
            if not a.index.equals(b.index) or a.index.has_duplicates:
                raise ValueError('样本未一一对应')
            diff = a - b
            diff['block0_minus_shortcut'] = diff.block0 - diff.shortcut
            diff['block1_minus_block0'] = diff.block1 - diff.block0
            draws = weights @ diff.groupby(level='label').mean().to_numpy()
            # 两批、八条件、六节点与两个预定对比。
            bounds = np.quantile(draws, [0.025 / 128, 1 - 0.025 / 128], axis=0)
            for j, key in enumerate(diff):
                rows.append(
                    dict(
                        cohort=cohort,
                        attack=name,
                        eps=eps,
                        node=key,
                        n=len(g),
                        diff=diff[key].mean(),
                        low=bounds[0, j],
                        high=bounds[1, j],
                    )
                )
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """复核两批身份上的降采样对照与实际残差块，写入配对表和报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--depth', required=True, type=Path)
    args = parser.parse_args()
    plans = [
        read_json(Path(p) / 'plan.json')
        for p in read_json(args.geometry / 'plan.json')['runs']
    ]
    source = Path(plans[0]['source'])
    if (
        source != Path(read_json(args.depth / 'run_info.json')['source'])
        or plans[1]['source'] != plans[0]['source']
    ):
        raise ValueError('模型数据来源不一致')
    if {identity(i) for i in plans[0]['ids']} & {identity(i) for i in plans[1]['ids']}:
        raise ValueError('身份有交集')
    info = read_json(source / 'run_info.json')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, meta = load_pretrained(info['model']['weights'], device)
    if meta['architecture'] != 'resnet18':
        raise ValueError('此探针仅用于已核对结构的 ResNet18')
    probe = Stage4Probe(model)
    out = (
        PROJECT
        / 'results'
        / 'stage4_transition'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            geometry=args.geometry.resolve(),
            depth=args.depth.resolve(),
            seed=20261218,
            device=str(device),
            nodes=NODES,
            bootstrap=50000,
            comparisons=128,
        ),
        out / 'plan.json',
    )
    data = pd.concat(
        [
            collect(probe, p['ids'], info, device).assign(cohort=i)
            for i, p in enumerate(plans, 1)
        ],
        ignore_index=True,
    )
    check_endpoints(data, source, args.depth)
    save_table(data, out / 'sample_fractions.csv')
    results = summarize(data)
    save_table(results, out / 'paired_differences.csv')
    point = results[results.node.isin(NODES)].pivot(
        index=['attack', 'eps', 'cohort'], columns='node', values='diff'
    )[NODES]
    table = (100 * point).map('{:+.2f}'.format).reset_index()
    table.columns = ['攻击', '预算', '批次', *NAMES]
    report = [
        '# ResNet18 末级空间平均响应的转折',
        '',
        '两批各80个不同身份、每身份3张。表格为相对于同一干净图的响应差中，空间均值分量能量占比的攻击均值减同预算八位噪声均值（百分点）。'
        '末级输入为 layer3（14×14）；对该输入作与捷径格点一致的步长2隔点采样、2×2均值降采样，均不含学习参数。'
        '真实捷径为第一残差块中的1×1步长2卷积和归一化，第一块及第二块取残差相加、激活后的输出；后二者与捷径均为512×7×7。',
        '',
        markdown_table(table),
        '',
        '以身份为单位配对重采样50,000次，对两批八条件的六个节点与两个差值对比共128个区间同时校正。末级输入及末级输出均与存档范数逐张核对。'
        '各节点均使用自身的完整变化能量作分母；节点间差值描述保留比例的变化，不能直接分摊卷积、残差相加和激活的因果贡献。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
