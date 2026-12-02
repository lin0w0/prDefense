"""绘制配对实验的样本图、分布图、频谱及网络层级对比。"""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def finish(fig, path):
    """紧凑排版并保存指定画布，然后释放图形资源。"""
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def condition_bars(means, metric, title, path):
    """由攻击与预算的分组均值绘制柱状对比图并保存。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    means[metric].unstack().plot.bar(ax=ax, rot=0)
    ax.set(xlabel='实验条件', ylabel=title)
    ax.legend(title='预算（1/255）')
    finish(fig, path)


def gallery(panels, title, path, cols=4):
    """按行排列具名数组及其色标设置，保存二维图集。"""
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * 2.8, rows * 2.9), squeeze=False
    )
    for ax in axes.flat:
        ax.axis('off')
    for ax, (label, image, cmap, limits) in zip(axes.flat, panels):
        ax.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_title(label)
    fig.suptitle(title)
    finish(fig, path)


def sample_plot(a, b, energy, title, path, eps):
    """绘制首个配对样本的原图、差值、结构与频谱，注明显示比例。"""

    def first(t):
        """取批量首张单通道图并移至主存。"""
        return t[0, 0].detach().cpu().numpy()

    x, y = first(a['x']), first(b['x'])
    panels = [
        ('干净', x, 'gray', (0, 1)),
        ('条件图', y, 'gray', (0, 1)),
        ('残差 / ε', (y - x) / (eps / 255), 'coolwarm', (-1, 1)),
        ('一致性变化', first(b['coherence'] - a['coherence']), 'coolwarm', (-1, 1)),
    ]
    mag_max = max(first(a['mag']).max(), first(b['mag']).max())
    for key, label, cmap, limits in [
        ('mag', '梯度幅值', 'magma', (0, mag_max)),
        ('orientation', '主方向', 'twilight', (-np.pi / 2, np.pi / 2)),
        ('lbp', 'LBP', 'gray', (0, 255)),
        ('entropy', '局部熵', 'viridis', (0, 4)),
    ]:
        for side, view in [('干净', a), ('条件', b)]:
            panels.append((side + label, first(view[key]), cmap, limits))
    for label, img in [('干净频谱', x), ('条件频谱', y), ('残差频谱', y - x)]:
        amplitude = np.abs(np.fft.fftshift(np.fft.fft2(img, norm='ortho')))
        panels.append((label, np.log10(amplitude + 1e-8), 'magma', (-7, 2)))
    gallery(panels, title, path)


def plots(frame, layers, correlations, radial, maps, out):
    """根据各条件的样本、层级、相关与频谱统计生成中文对比图。"""
    groups = list(frame.groupby(['attack', 'eps'], sort=False))
    labels = [f'{a}\n{e}/255' for (a, e), _ in groups]
    for key, title in [
        ('mae', '像素平均绝对误差'),
        ('mag_mae', '梯度幅值变化'),
        ('coherence_mae', '方向一致性变化'),
        ('lbp_change', 'LBP 编码变化比例'),
        ('entropy_mae', '局部熵变化'),
        ('margin_delta', '分类间隔变化'),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.boxplot([g[key].dropna() for _, g in groups], showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        ax.set_ylabel(title)
        finish(fig, out / (key + '.png'))
    for metric, title in [('rel_l2', '特征相对 L2 距离'), ('cosine', '特征余弦相似度')]:
        fig, ax = plt.subplots(figsize=(10, 5))
        data = layers[(layers.metric == metric) & ~layers.stage.str.endswith('_gap')]
        for (a, e), g in data.groupby(['attack', 'eps'], sort=False):
            ax.plot(g.stage, g['mean'], marker='.', label=f'{a} {e}/255')
        ax.set_ylabel(title)
        ax.legend(ncol=2)
        finish(fig, out / (metric + '.png'))
    fig, ax = plt.subplots(figsize=(10, 5))
    for (a, e), g in radial.groupby(['attack', 'eps'], sort=False):
        ax.plot(g.radius, g.share, label=f'{a} {e}/255')
    ax.set(xlabel='归一化频率半径', ylabel='逐图归一化频带能量占比均值')
    ax.legend()
    finish(fig, out / 'radial.png')
    gallery(
        [
            (f'{a} {e}/255', np.log10(m + 1e-12), 'magma', (-9, -3))
            for (a, e), m in maps.items()
        ],
        '平均残差能量谱（逐图归一化，共享对数色标）',
        out / 'spectra.png',
    )
    table = correlations[correlations.method == 'spearman'].pivot_table(
        index=['attack', 'eps', 'image'],
        columns='target',
        values='coefficient',
        dropna=True,
    )
    if not table.empty:
        fig, axes = plt.subplots(
            (len(groups) + 1) // 2,
            2,
            figsize=(16, 3.8 * ((len(groups) + 1) // 2)),
            squeeze=False,
        )
        for ax, ((a, e), _) in zip(axes.flat, groups):
            if (a, e) not in table.index.droplevel(2):
                continue
            g = table.loc[a, e]
            ax.imshow(g, vmin=-1, vmax=1, cmap='coolwarm', aspect='auto')
            ax.set_xticks(
                range(len(g.columns)), g.columns, rotation=65, ha='right', fontsize=7
            )
            ax.set_yticks(range(len(g)), g.index, fontsize=7)
            ax.set_title(f'{a} {e}/255，Spearman ρ（蓝 −1 至红 +1）')
        finish(fig, out / 'correlations.png')
