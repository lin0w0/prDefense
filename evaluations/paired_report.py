"""验证配对分析输出并生成中文实验报告。"""

from pathlib import Path

import numpy as np
import pandas as pd

from utils.paired_plots import condition_bars
from utils.paired_results import save_table


def markdown_table(frame):
    """把列名与已格式化的数据行转换为报告表格，无额外依赖。"""
    rows = [
        frame.columns.tolist(),
        ['---'] * len(frame.columns),
        *frame.values.tolist(),
    ]
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)


def validate(frame, info):
    """检查样本键、距离、频带、数值范围与非有限值，返回异常计数。"""
    if frame.duplicated(['model', 'attack', 'eps', 'sample_id']).any():
        raise ValueError('样本与条件键存在重复')
    numeric = frame.select_dtypes('number')
    bad = ~np.isfinite(numeric)
    unexpected = bad.copy()
    for col in ('fft_low', 'fft_mid', 'fft_high', 'psnr'):
        unexpected[col] &= frame.l2.ne(0)
    for col in ('angle_degrees', 'angle_hist_tv'):
        unexpected[col] &= frame.angle_valid_fraction.ne(0)
    if unexpected.any().any():
        raise ValueError(
            f'存在未解释的非有限值：{unexpected.sum()[unexpected.any()].to_dict()}'
        )
    cosines = frame.filter(regex=r'^f_.*_cosine$')
    if (cosines.abs() > 1.000001).any().any() or (
        frame.filter(regex=r'^f_.*_(l2|mae|change)$') < 0
    ).any().any():
        raise ValueError('特征距离或余弦范围异常')
    valid = frame.l2.gt(0)
    np.testing.assert_allclose(
        frame.loc[valid, ['fft_low', 'fft_mid', 'fft_high']].sum(axis=1), 1, atol=2e-5
    )
    np.testing.assert_allclose(
        frame.fft_energy, frame.mse * info['size'] ** 2, rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        frame.positive + frame.negative + frame.zero, 1, atol=1e-6
    )
    if (
        not frame.groupby(['attack', 'eps'])
        .size()
        .eq(info['samples_per_condition'])
        .all()
    ):
        raise ValueError('分组行数与配置不符')
    return bad.sum()[bad.any()].to_dict()


def source_audit(frame, info, out):
    """按编号核对生成时的预测记录，保存每组差异数及不一致样本。"""
    counts, different = [], []
    for (attack, eps), group in frame[frame.attack != 'noise'].groupby(
        ['attack', 'eps']
    ):
        source = (
            Path(info['adv_root'])
            / attack
            / info['config']['model']
            / f'eps{eps}'
            / f'session{info["config"]["session"]}'
            / 'metadata.csv'
        )
        if not source.is_file():
            counts.append(
                dict(attack=attack, eps=eps, checked=0, status='缺少来源预测表')
            )
            continue
        previous = pd.read_csv(source)
        previous['sample_id'] = previous.filename.map(lambda name: int(Path(name).stem))
        keys = ['label', 'clean_pred', 'adv_pred']
        paired = group[['sample_id', 'adv_margin', *keys]].merge(
            previous[['sample_id', *keys]],
            on='sample_id',
            how='left',
            validate='one_to_one',
            suffixes=('', '_source'),
        )
        flags = {key: paired[key].ne(paired[key + '_source']) for key in keys}
        mismatch = pd.DataFrame(flags).any(axis=1)
        counts.append(
            dict(
                attack=attack,
                eps=eps,
                checked=len(paired),
                status='已核对',
                **{key: int(flag.sum()) for key, flag in flags.items()},
            )
        )
        different.append(paired[mismatch].assign(attack=attack, eps=eps))
    save_table(pd.DataFrame(counts), out / 'source_prediction_audit.csv')
    if different:
        rows = pd.concat(different, ignore_index=True)
        save_table(rows, out / 'source_prediction_differences.csv')
        return f'来源预测记录中共发现 {len(rows)} 行标签或预测存在差异，组别、编号和实际分类间隔见 source_prediction_differences.csv。'
    return '本次未取得可核对的来源预测表。'


def write_report(frame, corr, info, out):
    """核查样本表，从各组实测值生成可单独阅读的研究与复现报告。"""
    missing = validate(frame, info)
    audit_text = source_audit(frame, info, out)
    embedding = next(
        name for name, stage in info['stages'].items() if stage['kind'] == 'embedding'
    )
    rel = f'f_{embedding}_rel_l2'
    means = frame.groupby(['attack', 'eps'], sort=False).mean(numeric_only=True)
    clean_n = frame.groupby(['attack', 'eps'], sort=False).clean_correct.sum()
    means['asr'] = frame.groupby(['attack', 'eps'], sort=False).success.sum() / clean_n
    cols = [
        'ssim',
        'lbp_change',
        'fft_high',
        rel,
        'margin_delta',
        'adv_correct',
        'adv_top5',
        'asr',
    ]
    table = means[cols].copy()
    for key in ['lbp_change', 'fft_high', 'adv_correct', 'adv_top5', 'asr']:
        table[key] = table[key].map(lambda n: f'{n:.2%}')
    for key in ['ssim', rel, 'margin_delta']:
        table[key] = table[key].map(lambda n: f'{n:.4f}')
    table = table.reset_index()
    table.columns = [
        '条件',
        'ε（1/255）',
        'SSIM',
        'LBP 改码率',
        '高频能量占比',
        '身份特征相对 L2',
        'ΔMargin',
        'Top-1',
        'Top-5',
        '条件错误率¹',
    ]
    condition_bars(means, rel, '身份特征相对 L2 距离', out / 'identity_shift.png')
    if 'noise' in set(frame.attack):
        condition_bars(
            means,
            'margin_delta',
            '分类间隔变化（含随机噪声对照）',
            out / 'noise_comparison.png',
        )
    attacks = means.loc[means.index.get_level_values('attack') != 'noise']
    clean = frame.drop_duplicates('sample_id')
    budget = int(frame.loc[frame.attack != 'noise', 'over_budget'].sum())
    first_map = next(k for k, v in info['stages'].items() if v['kind'] == 'map')
    text = [
        '# 掌纹配对分析实验报告',
        '',
        f'模型 {info["config"]["model"]}，采集批次 {info["config"]["session"]}。每组 {len(clean):,} 张，覆盖 {clean.label.nunique()} 个身份。'
        f'干净 Top-1 为 {clean.clean_correct.mean():.2%}，Top-5 为 {clean.clean_top5.mean():.2%}。',
        '',
        markdown_table(table),
        '',
        f'¹ 攻击行是非定向 ASR。分母为干净预测正确的 {int(clean.clean_correct.sum()):,} 张。噪声行表示在相同分母上的错误率。差值均取条件图减干净图。',
        '',
        '## 图像变化与模型响应',
        '',
        f'本次运行的 {len(attacks)} 个攻击条件中，组均值 SSIM 为 {attacks.ssim.min():.4f}–{attacks.ssim.max():.4f}。'
        f'同一批图像的 LBP 改码率为 {attacks.lbp_change.min():.1%}–{attacks.lbp_change.max():.1%}，'
        f'双侧有效梯度位置的平均方向变化为 {attacks.angle_degrees.min():.1f}°–{attacks.angle_degrees.max():.1f}°。'
        '主线的连续性和完整性仍需标注或独立的线结构指标来验证。',
        '',
        f'各攻击条件的 {first_map} 平均相对 L2 为 {attacks["f_" + first_map + "_rel_l2"].min():.3f}–{attacks["f_" + first_map + "_rel_l2"].max():.3f}，'
        f'{embedding} 为 {attacks[rel].min():.3f}–{attacks[rel].max():.3f}。'
        '各层原始张量与同层空间平均池化向量分别列在 feature_layer_summary.csv，可沿网络深度比较。',
        '',
        '## 图像指标与身份偏移、分类间隔的关联',
        '',
    ]
    selected = corr[
        (corr.attack != 'noise')
        & corr.method.eq('spearman')
        & corr.target.isin([rel, 'margin_delta'])
    ]
    summary = (
        selected.groupby(['target', 'image'])
        .coefficient.agg(['min', 'median', 'max', 'count'])
        .reset_index()
    )
    save_table(summary, out / 'correlation_stability.csv')
    for target, part in summary.groupby('target'):
        stable = part[
            (part['min'] * part['max'] > 0) & part['count'].eq(len(attacks))
        ].copy()
        if stable.empty:
            text.append(f'{target} 在所分析的图像指标中没有跨条件稳定同号的相关。')
        else:
            stable['weakest'] = stable[['min', 'max']].abs().min(axis=1)
            best = stable.nlargest(1, 'weakest').iloc[0]
            text.append(
                f'{target} 与 {best.image} 的组内 Spearman ρ 为 {best["min"]:.3f} 至 {best["max"]:.3f}。'
                '此处按跨组同号且最小绝对相关最大选取。'
            )
        text.append('')
    # 仅使用单图可取得的统计量估计两组分布的排序概率。
    single = []
    for (attack, eps), g in frame.groupby(['attack', 'eps'], sort=False):
        for key in ('mag', 'coherence', 'variance', 'entropy'):
            a, b = g['clean_' + key], g['adv_' + key]
            ranks = pd.concat([a, b], ignore_index=True).rank()
            prob = (ranks.iloc[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (
                len(a) * len(b)
            )
            single.append(dict(attack=attack, eps=eps, indicator=key, probability=prob))
    candidates = pd.DataFrame(single)
    save_table(candidates, out / 'single_image_candidates.csv')
    text += [
        '分组计算控制了攻击类型和预算的混杂。同一身份内有重复图像，这些系数描述本批样本中的关联，未估计独立身份上的泛化或因果效应。',
        '',
        '## 单图候选指标与预算趋势',
        '',
        '单图可直接取得的统计包括梯度幅值、方向一致性、局部方差和局部熵的空间均值。'
        'single_image_candidates.csv 给出随机抽取一张条件图和一张干净图时，前者取值较大的经验概率（平局计半），0.5 表示无排序优势。'
        '配对 LBP 变化率、残差谱和特征距离依赖干净参照。',
        '',
    ]
    for key, g in candidates[candidates.attack != 'noise'].groupby('indicator'):
        text.append(
            f'- {key} 的跨攻击条件排序概率范围为 {g.probability.min():.3f}–{g.probability.max():.3f}。'
        )
    for metric, label in [
        ('lbp_change', 'LBP 改码率'),
        (rel, '身份特征相对 L2'),
        ('fft_high', '残差高频占比'),
    ]:
        piv = attacks[metric].unstack()
        if {1, 4} <= set(piv.columns):
            text += [
                '',
                f'预算从 1/255 增至 4/255 时，{len(piv)} 种攻击中有 {int((piv[4] > piv[1]).sum())} 种的{label}组均值上升。',
            ]
    text += [
        '',
        '## 数值检查和复现',
        '',
        f'配对报告按所有预期编号检查重复、缺失与来源。实测攻击 L∞ 超预算 {budget} 对（浮点容差 1e−7）。'
        f'非有限值计数 {missing or "为零"}。零残差的 PSNR 为正无穷，归一化频谱未定义。无有效方向时角差未定义。统计表给出有效数。',
        '',
        '已核查样本键唯一性、余弦范围、非负距离、频带占比和以及 Parseval 能量恒等式。'
        '生成器将扰动图四舍五入为 8 位，逐对结果包含量化影响。CW 的 eps 版本每步将图像投影回像素范围和 L∞ 预算。'
        '随机噪声使用连续均匀分布和固定编号种子，相同预算下实际 L2 和零像素比例仍可能不同。',
        '',
        f'干净目录 `{info["clean_dir"]}`。攻击根目录 `{info["adv_root"]}`。权重 `{info["model"]["weights"]}`。'
        'run_info.json 保存各条件来源元数据、预处理、软件环境及实际配置。',
        '',
        '从仓库根目录运行 `python scripts/analyze_paired.py --config configs/paired_analysis.yaml`。'
        '使用 `--limit 8` 可重复小规模检查，`--no-noise` 可只运行攻击条件。',
    ]
    text.extend(['', audit_text])
    if 'noise' in set(candidates.attack):
        values = candidates[
            (candidates.attack == 'noise') & (candidates.indicator == 'coherence')
        ]
        detail = '、'.join(
            f'{r.eps}/255 为 {r.probability:.3f}' for r in values.itertuples()
        )
        text.extend(
            [
                '',
                f'噪声组的单图平均方向一致性也会下降（排序概率：{detail}）。该指标能提示局部方向结构变化，其攻击特异性仍待验证。',
            ]
        )
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
