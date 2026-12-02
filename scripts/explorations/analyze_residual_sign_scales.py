"""测量已存档掌纹残差的同号像素对及其与同灰度置换的多尺度差异。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.analyze_shuffled_residuals import permute_residual
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import identity, read_pixels
from utils.paired_plots import plt, finish
from utils.paired_results import save_info, save_table

LAGS = (1, 2, 4, 8, 16, 32)


def profile(residual):
    """汇合水平和垂直的有效像素对，返回逐距离同号率与双端非零率。"""
    sign = np.sign(residual).astype(np.int8)
    result = []
    for lag in LAGS:
        x = sign[:, lag:] * sign[:, :-lag]
        y = sign[lag:, :] * sign[:-lag, :]
        valid = np.count_nonzero(x) + np.count_nonzero(y)
        if not valid:
            raise ValueError('该距离无双端非零的像素对')
        result.append(
            (
                (np.count_nonzero(x > 0) + np.count_nonzero(y > 0)) / valid,
                valid / (x.size + y.size),
            )
        )
    return np.asarray(result)


def check_metric():
    """用常量、棋盘格和隔点含零图核对符号、距离和分母。"""
    board = np.indices((80, 80)).sum(0) % 2 * 2 - 1
    np.testing.assert_allclose(profile(board)[:, 0], [0, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(profile(-np.ones((80, 80))), 1)
    sparse = np.ones((80, 80))
    sparse[:, ::2] = 0
    assert profile(sparse)[0, 0] == 1 and profile(sparse)[0, 1] == 0.25


def measure(run, plan, info, cohort):
    """在同一图像和置换种子上计算符号统计，逐张核对对照来源。"""
    directory = Path(info['clean_dir'])
    cfg = info['config']
    check = (
        pd.read_csv(run / 'control_samples.csv')
        .set_index(['attack', 'eps', 'sample_id', 'repeat'])
        .changed_fraction
    )
    rows = []
    for i in plan['ids']:
        clean = (
            (255 * read_pixels(directory / f'{i:05}.bmp', True))
            .round()
            .numpy()[0]
            .astype(np.int16)
        )
        for ai, attack in enumerate(cfg['attacks']):
            for eps in cfg['eps']:
                path = (
                    Path(info['adv_root'])
                    / attack
                    / cfg['model']
                    / f'eps{eps}'
                    / directory.name
                    / f'{i:05}.png'
                )
                adv = (
                    (255 * read_pixels(path, False)).round().numpy()[0].astype(np.int16)
                )
                original = profile(adv - clean)
                shuffled = []
                for j in range(plan['repeats']):
                    img, changed = permute_residual(
                        clean, adv, eps, [plan['seed'], i, ai, eps, j]
                    )
                    np.testing.assert_allclose(
                        changed, check.loc[attack, eps, i, j], rtol=0, atol=1e-12
                    )
                    shuffled.append(profile(img.astype(np.int16) - clean))
                ref = np.mean(shuffled, axis=0)
                for k, lag in enumerate(LAGS):
                    rows.append(
                        dict(
                            cohort=cohort,
                            attack=attack,
                            eps=eps,
                            label=identity(i),
                            sample_id=i,
                            lag=lag,
                            same=original[k, 0],
                            control=ref[k, 0],
                            delta=original[k, 0] - ref[k, 0],
                            valid_fraction=original[k, 1],
                            control_valid_fraction=ref[k, 1],
                        )
                    )
    return pd.DataFrame(rows)


def summarize(samples):
    """配对重采样同批身份，报告同时校正区间和预定幅度标准。"""
    rows = []
    rng = np.random.default_rng(20261219)
    tests = samples.groupby(['cohort', 'attack', 'eps', 'lag']).ngroups
    for cohort, c in samples.groupby('cohort'):
        n = c.label.nunique()
        weights = rng.multinomial(n, np.full(n, 1 / n), size=50000) / n
        for (attack, eps), g in c.groupby(['attack', 'eps']):
            matrix = (
                g.groupby(['label', 'lag']).delta.mean().unstack().loc[:, list(LAGS)]
            )
            bounds = np.quantile(
                weights @ matrix.to_numpy(), [0.025 / tests, 1 - 0.025 / tests], axis=0
            )
            for j, (lag, sub) in enumerate(g.groupby('lag')):
                rows.append(
                    dict(
                        cohort=cohort,
                        attack=attack,
                        eps=eps,
                        lag=lag,
                        n=len(sub),
                        original=sub.same.mean(),
                        control=sub.control.mean(),
                        delta=sub.delta.mean(),
                        low=bounds[0, j],
                        high=bounds[1, j],
                        valid_fraction=sub.valid_fraction.mean(),
                        control_valid_fraction=sub.control_valid_fraction.mean(),
                    )
                )
    return pd.DataFrame(rows)


def write_report(summary, out):
    """展示两批重复的尺度剖面，弱差异不解释为结构消失。"""
    averaged = summary.groupby(['attack', 'eps', 'lag']).delta.mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = 100 * averaged.to_numpy()
    bound = max(1, np.abs(values).max())
    im = ax.imshow(values, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    ax.set_xticks(range(len(LAGS)), LAGS)
    ax.set_yticks(
        range(len(averaged)), [f'{a.upper()} {e}/255' for a, e in averaged.index]
    )
    ax.set_xlabel('轴向间距（224×224 输入像素）')
    for (i, j), value in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f'{value:+.1f}',
            ha='center',
            va='center',
            color='white' if abs(value) > bound * 0.6 else 'black',
        )
    fig.colorbar(im, ax=ax, label='原始减置换同号率（百分点）')
    finish(fig, out / '同号率尺度图.png')
    table = (100 * averaged).map('{:+.2f}'.format).reset_index()
    table.columns = ['攻击', '预算', *[f'{lag}像素' for lag in LAGS]]
    flags = []
    for (a, e, lag), g in summary.groupby(['attack', 'eps', 'lag']):
        if len(g) != 2:
            raise ValueError('缺少复核批次')
        state = (
            '同号更多'
            if (g.low > 0.05).all()
            else '异号更多'
            if (g.high < -0.05).all()
            else '未达到标准'
        )
        flags.append(dict(attack=a, eps=e, lag=lag, replicated=state))
    save_table(pd.DataFrame(flags), out / 'replication.csv')
    text = [
        '# 掌纹扰动差值图的符号空间尺度',
        '',
        '在224×224灰度输入中，残差为条件图减缩放后的干净图。每个距离枚举水平和垂直像素对，不循环绕边；仅在两个像素残差均非零时计算同号率。'
        '每张图先汇合两个方向，再与三次同灰度置换的平均值比较；保持带符号直方图和像素范围。分别保存双端非零率，避免把同号率误读为全部像素对的比例。',
        '',
        '表中为两批等权平均的原始减置换同号率（百分点）；每批80个身份、240张图。正值表示较置换更常一起变亮或一起变暗，负值表示更常一亮一暗。',
        '',
        markdown_table(table),
        '',
        '逐批按身份配对重采样50,000次，96个双侧区间同时校正。预先将两批校正区间均超过 +5 个百分点或均低于 −5 个百分点作为可重复的明显差异。'
        '这六个距离不连续采样，不能用它们推断精确截止尺度或周期。本实验只描述残差排列，未单独操纵某一间距，也不证明该尺度导致模型改判。',
    ]
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(markdown_table(table))


def main():
    """读取两批归档配对清单，执行预设尺度分析并保存中文报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    geometry = parser.parse_args().geometry.resolve()
    runs = list(map(Path, read_json(geometry / 'plan.json')['runs']))
    plans = [read_json(run / 'plan.json') for run in runs]
    if (
        len(runs) != 2
        or plans[0]['source'] != plans[1]['source']
        or {identity(i) for i in plans[0]['ids']}
        & {identity(i) for i in plans[1]['ids']}
    ):
        raise ValueError('必须使用同一来源的两批互斥身份')
    info = read_json(Path(plans[0]['source']) / 'run_info.json')
    check_metric()
    out = (
        PROJECT
        / 'results'
        / 'residual_sign_scales'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(runs=runs, lags=LAGS, threshold_pp=5, bootstrap=50000, seed=20261219),
        out / 'plan.json',
    )
    print(out, flush=True)
    parts = []
    for i, (run, plan) in enumerate(zip(runs, plans), 1):
        parts.append(measure(run, plan, info, i))
        print(f'完成第{i}批', flush=True)
    samples = pd.concat(parts, ignore_index=True)
    if (
        samples.duplicated(['cohort', 'attack', 'eps', 'sample_id', 'lag']).any()
        or not samples.groupby(['cohort', 'attack', 'eps', 'lag']).size().eq(240).all()
    ):
        raise ValueError('样本键重复或不完整')
    save_table(samples, out / 'sample_profiles.csv')
    summary = summarize(samples)
    save_table(summary, out / 'scale_summary.csv')
    write_report(summary, out)


if __name__ == '__main__':
    main()
