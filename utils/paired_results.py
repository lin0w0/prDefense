"""实验表格、分组统计与相关系数的公共工具。"""

import json

import numpy as np
import pandas as pd

GROUP = ['model', 'attack', 'eps']
IMAGE_KEYS = [
    'mae',
    'ssim',
    'mag_mae',
    'angle_degrees',
    'coherence_mae',
    'lbp_change',
    'entropy_mae',
    'variance_mae',
    'fft_high',
]


def save_table(frame, path):
    """把数据框写入带中文编码标记的 CSV 文件。"""
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def save_info(info, path):
    """将配置、环境和统计口径写入可读的 JSON 文件。"""
    path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )


def summarize(frame, out):
    """按条件计算描述统计、逐层统计与组内相关，返回分组结果。"""
    keys = [
        c
        for c in frame
        if c not in GROUP + ['sample_id', 'label', 'clean_pred', 'adv_pred']
    ]
    summaries, layers, correlations = [], [], []
    targets = [c for c in frame if c.endswith('_rel_l2')] + ['margin_delta']
    for values, g in frame.groupby(GROUP, sort=False):
        group = dict(zip(GROUP, values))
        correct = int(g.clean_correct.sum())
        row = dict(
            **group,
            n=len(g),
            clean_correct_n=correct,
            success_n=int(g.success.sum()),
            asr=g.success.sum() / correct if correct else np.nan,
        )
        matrix = g[keys].astype(float).replace([np.inf, -np.inf], np.nan)
        stats = matrix.agg(['count', 'mean', 'std', 'median', 'min', 'max'])
        for col in keys:
            numbers = stats[col].to_dict()
            row.update({f'{col}_{k}': v for k, v in numbers.items()})
            if col.startswith('f_'):
                name, metric = col[2:].rsplit('_', 1)
                if name.endswith('_rel') and metric == 'l2':
                    name, metric = name[:-4], 'rel_l2'
                layers.append(dict(**group, stage=name, metric=metric, **numbers))
        summaries.append(row)
        subset = matrix[IMAGE_KEYS + targets]
        for method in ('pearson', 'spearman'):
            corr = subset.corr(method=method)
            for image in IMAGE_KEYS:
                for target in targets:
                    correlations.append(
                        dict(
                            **group,
                            method=method,
                            image=image,
                            target=target,
                            n=subset[[image, target]].dropna().shape[0],
                            coefficient=corr.loc[image, target],
                        )
                    )
    tables = [pd.DataFrame(v) for v in (summaries, layers, correlations)]
    for name, table in zip(
        ('summary_by_attack_eps', 'feature_layer_summary', 'correlations'), tables
    ):
        save_table(table, out / (name + '.csv'))
    return tables
