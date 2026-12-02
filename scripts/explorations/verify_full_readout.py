"""在完整采集批次复核四格分类头读出，并单列类别边界例外。"""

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
from scripts.explorations.analyze_embedding_readout import extract, summarize
from scripts.explorations.compare_response_factors import read_json
from utils.paired_results import save_table, save_info


@torch.inference_mode()
def main():
    """使用全量配对编号及原实验批量复核端点、方向和长度读出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    source = parser.parse_args().source.resolve()
    info = read_json(source / 'run_info.json')
    keys = ['attack', 'eps', 'label', 'sample_id']
    archived = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=keys + ['clean_pred', 'adv_pred', 'margin_delta'],
    )
    archived = archived[archived.attack != 'noise']
    ids = sorted(archived.sample_id.unique().tolist())
    if len(ids) != info['samples_per_condition'] or archived.duplicated(keys).any():
        raise ValueError('来源清单数量或唯一性异常')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model, _ = load_pretrained(info['model']['weights'], device)
    head = final_classifier(model)
    out = (
        PROJECT
        / 'results'
        / 'full_readout'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            source=source,
            weights=info['model']['weights'],
            device=str(device),
            batch_size=info['config']['batch_size'],
            boundary='端点前两类logit之差≤0.01；另列全部例外，不以该阈值过滤',
            n=len(ids),
        ),
        out / 'plan.json',
    )
    print(out, flush=True)
    with EmbeddingExtractor(model) as extractor:
        data = extract(extractor, head, ids, info, device, info['config']['batch_size'])
    matched = data.merge(
        archived,
        on=keys,
        how='outer',
        indicator=True,
        validate='one_to_one',
        suffixes=('', '_archive'),
    )
    if (
        not matched['_merge'].eq('both').all()
        or not (matched.clean_pred == matched.clean_pred_archive).all()
        or not (matched.observed_pred == matched.adv_pred).all()
    ):
        raise ValueError('端点与存档不一致，需核查读出')
    np.testing.assert_allclose(
        matched.total_drop, -matched.margin_delta, rtol=3e-4, atol=3e-4
    )
    data['direction_exception'] = data.direction_pred != data.observed_pred
    data['length_exception'] = data.length_pred != data.clean_pred
    data['clean_ok'] = data.clean_pred == data.label
    data['observed_ok'] = data.observed_pred == data.label
    save_table(data, out / 'sample_readouts.csv')
    exceptions = data[data.direction_exception | data.length_exception]
    save_table(exceptions, out / 'exceptions.csv')
    result = summarize(data.assign(cohort=1))
    save_table(result, out / 'condition_summary.csv')
    boundary = []
    for name, gap in [('direction', 'observed_top2_gap'), ('length', 'clean_top2_gap')]:
        flag = name + '_exception'
        for (attack, eps), g in data.groupby(['attack', 'eps']):
            for near, part in g.groupby(g[gap] <= 0.01):
                boundary.append(
                    dict(
                        comparison=name,
                        attack=attack,
                        eps=eps,
                        near=near,
                        n=len(part),
                        exceptions=int(part[flag].sum()),
                        min_gap=part[gap].min(),
                        max_gap=part[gap].max(),
                    )
                )
    save_table(pd.DataFrame(boundary), out / 'boundary_checks.csv')
    table = result[
        [
            'attack',
            'eps',
            'n',
            'length_changes',
            'direction_mismatches',
            'direction_agreement',
            'direction_share',
        ]
    ].copy()
    table['direction_agreement'] = table.direction_agreement.map('{:.4%}'.format)
    table['direction_share'] = table.direction_share.map('{:.2%}'.format)
    table.columns = [
        '攻击',
        '预算',
        '张数',
        '仅长度改变干净类别',
        '仅方向与实际类别不同',
        '方向类别一致率',
        '方向占平均间隔下降',
    ]
    report = [
        '# 全采集批次的方向与长度读出复核',
        '',
        '对每张干净图与对应的已保存攻击图提取分类头前身份向量，交叉组合方向与长度。四种输入均送入相同的带偏置线性分类头。所有真实端点的预测类别与原始实验存档逐张相同，真实类别间隔变化亦通过数值核对。',
        '',
        markdown_table(table),
        '',
        '按真实类别间隔下降对两种替换顺序取平均，方向和长度贡献逐张相加等于实测下降。有符号的贡献占比可略超100%。'
        '在固定方向上缩放特征会同比例缩放线性项，偏置保持不变，因此非常接近的类别仍可能交换排名。'
        'exceptions.csv 包含所有不同读出，boundary_checks.csv 按端点前两类 logit 差是否≤0.01 单列计数。'
        '重复测量同一身份、同一图像与同一模型；交叉读出利用配对干净特征，不能衡量单图检测率。',
    ]
    (out / '读出复核.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(markdown_table(table))


if __name__ == '__main__':
    main()
