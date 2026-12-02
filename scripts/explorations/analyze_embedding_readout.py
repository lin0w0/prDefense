"""对固定线性分类头进行配对读出，区分向量长度与方向对预测的作用。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from defense.features import EmbeddingExtractor, final_classifier
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from scripts.explorations.compare_response_factors import read_json
from utils.features import normalize_images
from utils.paired_data import identity, read_pixels
from utils.paired_metrics import predictions
from utils.paired_results import save_info, save_table


def readout(head, x, y, labels):
    """为两种方向乘两种长度计算分类结果，并按两种替换顺序分摊间隔下降。"""
    a = x.norm(dim=1, keepdim=True)
    b = y.norm(dim=1, keepdim=True)
    if (a == 0).any() or (b == 0).any():
        raise ValueError('零向量无可定义的方向')
    states = dict(clean=x, length=x * (b / a), direction=y * (a / b), observed=y)
    out = {}
    for name, feature in states.items():
        logits = head(feature)
        stats = predictions(logits, labels)
        for key in ('pred', 'margin'):
            out[name + '_' + key] = stats[key].cpu().numpy()
        if name in ('clean', 'observed'):
            best = logits.topk(2, dim=1).values
            out[name + '_top2_gap'] = (best[:, 0] - best[:, 1]).cpu().numpy()
    frame = pd.DataFrame(out)
    p = frame.clean_margin.astype(float)
    l = frame.length_margin.astype(float)
    d = frame.direction_margin.astype(float)
    o = frame.observed_margin.astype(float)
    frame['direction_drop'] = ((p - d) + (l - o)) / 2
    frame['length_drop'] = ((p - l) + (d - o)) / 2
    frame['total_drop'] = p - o
    np.testing.assert_allclose(
        frame.direction_drop + frame.length_drop, frame.total_drop, atol=1e-10
    )
    return frame


def extract(adapter, head, ids, info, device, batch_size=12):
    """对已归档样本读取嵌入并核对原始网络和分类头的端点输出。"""
    cfg = info['config']
    folder = Path(info['clean_dir'])
    rows = []
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        labels = torch.tensor([identity(i) for i in batch], device=device)

        def embeddings(directory, clean):
            """按当前批编号读取一组图像并返回分类头输入。"""
            ext = '.bmp' if clean else '.png'
            images = torch.stack(
                [read_pixels(directory / f'{i:05}{ext}', clean) for i in batch]
            ).to(device)
            logits, features = adapter.logits_and_embeddings(normalize_images(images))
            torch.testing.assert_close(head(features), logits)
            return features

        x = embeddings(folder, True)
        for attack in cfg['attacks']:
            for eps in cfg['eps']:
                directory = (
                    Path(info['adv_root'])
                    / attack
                    / cfg['model']
                    / f'eps{eps}'
                    / folder.name
                )
                row = readout(head, x, embeddings(directory, False), labels)
                rows.append(
                    row.assign(
                        attack=attack, eps=eps, label=labels.tolist(), sample_id=batch
                    )
                )
    return pd.concat(rows, ignore_index=True)


def summarize(data):
    """统计原本预测正确时的错误率、全样本类别一致性以及间隔贡献。"""
    rows = []
    rng = np.random.default_rng(20261214)
    for cohort, batch in data.groupby('cohort'):
        n = batch.label.nunique()
        weights = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
        for (attack, eps), g in batch.groupby(['attack', 'eps']):
            correct = g[g.clean_pred == g.label]
            row = dict(
                cohort=cohort,
                attack=attack,
                eps=eps,
                n=len(g),
                clean_correct=len(correct),
                length_changes=int((g.length_pred != g.clean_pred).sum()),
                direction_mismatches=int((g.direction_pred != g.observed_pred).sum()),
                direction_agreement=(g.direction_pred == g.observed_pred).mean(),
                direction_share=g.direction_drop.mean() / g.total_drop.mean(),
            )
            for state in ('length', 'direction', 'observed'):
                row[state + '_errors'] = int(
                    (correct[state + '_pred'] != correct.label).sum()
                )
                row[state + '_error_rate'] = row[state + '_errors'] / len(correct)
            for key in ('direction_drop', 'length_drop', 'total_drop'):
                row[key] = g[key].mean()
            by_id = g.groupby('label')[['direction_drop', 'length_drop']].mean()
            delta = weights @ (by_id.direction_drop - by_id.length_drop).to_numpy()
            row['advantage_low'], row['advantage_high'] = np.quantile(
                delta, [0.05 / 32, 1 - 0.05 / 32]
            )
            rows.append(row)
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """沿用两批独立身份，输出四格读出、配对统计及中文报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    geometry = parser.parse_args().geometry.resolve()
    plan = read_json(geometry / 'plan.json')
    runs = [read_json(Path(path) / 'plan.json') for path in plan['runs']]
    source = Path(runs[0]['source'])
    info = read_json(source / 'run_info.json')
    if (
        len(runs) != 2
        or runs[0]['source'] != runs[1]['source']
        or {identity(i) for i in runs[0]['ids']} & {identity(i) for i in runs[1]['ids']}
    ):
        raise ValueError('需要同一来源、身份互斥的两批图像')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, _ = load_pretrained(plan['weights'], device)
    head = final_classifier(model)
    out = (
        PROJECT
        / 'results'
        / 'embedding_readout'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            geometry=geometry,
            weights=plan['weights'],
            device=str(device),
            seed=20261214,
            head=str(head),
            primary='仅长度改判数、仅方向与实际类别的一致性，以及两条路径平均的间隔下降贡献',
        ),
        out / 'plan.json',
    )
    with EmbeddingExtractor(model) as adapter:
        data = pd.concat(
            [
                extract(adapter, head, run['ids'], info, device).assign(cohort=i)
                for i, run in enumerate(runs, 1)
            ],
            ignore_index=True,
        )
    keys = ['attack', 'eps', 'label', 'sample_id']
    archived = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=keys + ['clean_pred', 'adv_pred', 'margin_delta'],
    )
    matched = data.merge(
        archived, on=keys, validate='one_to_one', suffixes=('', '_archived')
    )
    if (
        len(matched) != len(data)
        or not (matched.clean_pred == matched.clean_pred_archived).all()
        or not (matched.observed_pred == matched.adv_pred).all()
    ):
        raise ValueError('读出端点与原实验预测不符')
    np.testing.assert_allclose(
        matched.total_drop, -matched.margin_delta, rtol=3e-4, atol=3e-4
    )
    save_table(data, out / 'sample_readouts.csv')
    result = summarize(data)
    save_table(result, out / 'readout_summary.csv')
    table = result[
        [
            'cohort',
            'attack',
            'eps',
            'clean_correct',
            'length_errors',
            'direction_errors',
            'observed_errors',
            'direction_agreement',
            'direction_share',
        ]
    ].copy()
    for key in ('direction_agreement', 'direction_share'):
        table[key] = table[key].map('{:.2%}'.format)
    table.columns = [
        '批次',
        '攻击',
        '预算',
        '干净正确数',
        '仅长度错误数',
        '仅方向错误数',
        '实际错误数',
        '方向与实际类别一致率',
        '方向占平均间隔下降',
    ]
    report = [
        '# 身份方向与长度的分类头读出实验',
        '',
        '沿用两组身份互斥的掌纹样本，每组80个身份、240张原图。对同一编号的干净与已保存攻击嵌入，交叉取两种长度和两种方向，直接送入原有含偏置的600类线性头。两组交叉状态仅为特征空间读出。',
        '',
        markdown_table(table),
        '',
        '错误数限定于干净预测正确的样本。方向一致率比较全部240张的具体预测类别。间隔取真实类别 logit 减去其余类最高 logit，每次读出重新选取最高竞争类别。'
        '方向和长度贡献是先换方向、先换长度两条路径的平均边际下降，两项之和逐图等于实际间隔下降。交互由这条约定平均分摊。'
        '两者均值差的区间按身份配对重采样20,000次，对两批八组共16项比较作校正。'
        '方向占比以组均值相除，与上轮几何平方距离的占比口径不同。结果仅描述固定分类头，不解释输入扰动在网络中如何形成这些特征。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
