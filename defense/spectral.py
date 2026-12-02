"""频谱梯度图（Spectral Gradient Map, SGM）与频带统计。

借鉴 CSR 的 SGM 定义：对图像 x、身份标签 y 和分类模型 f，

    S(u, v) = |∂L(f(x), y) / ∂|F(x)_{u,v}||,   L 为交叉熵。

实现上不对 ``|F(x)|`` 直接建立计算图再反传，而是用链式法则从输入梯度 g
得到每个频点的幅度偏导。令 z = DFT(x)，A = |z|，相位固定为 E = z/|z|，
则

    ∂L/∂A_k = Re( conj(DFT(g)_k) · E_k ).

推导：固定相位时 x = Re(IDFT(A · E))，对 A_k 求偏导再把 g 投影到该方向。
该式与“把 A 当作独立变量、经 IDFT 重建后反传”的 autograd 结果完全一致
（已用 float64 有限差分核对）。DFT 使用 ``norm='ortho'``，因此正逆变换
都是酉变换，频点之间的量纲一致。

两点口径说明：

* 对实数图像，幅度谱在共轭频点上相同；上式逐频点给出的是“固定相位、
  只改该频点幅度”的偏导，共轭频点各占一半。热图因此关于中心对称，
  频带占比不受这个 1/2 因子影响（直流和 Nyquist 等自共轭频点除外）。
* SGM 描述损失对频率幅度的敏感度，不是扰动本身的能量谱，也不等同于
  低通嵌入相似度；它单独不能证明某种检测方法的有效性。

频谱按 ``fftshift`` 后的布局存储，中心是直流分量。频带用归一化半径
``r / (min(H, W) / 2)`` 划分，默认低频 <1/3、中频 1/3~2/3、高频 >2/3。
"""

import torch
import torch.nn.functional as F

BAND_NAMES = ('low', 'mid', 'high')
BAND_LABELS = {'low': '低频', 'mid': '中频', 'high': '高频'}
DEFAULT_BAND_EDGES = (1 / 3, 2 / 3)


def frequency_radius(height, width, normalized=True, device=None,
                     dtype=torch.float32):
    """fftshift 布局下每个频点到直流分量的距离，返回 [H, W]。

    normalized=True 时除以 min(H, W) / 2，使坐标轴边缘中点为 1、
    四个角约为 sqrt(2)。默认 224×224 图像的角点约 1.414。
    """
    y = torch.arange(height, device=device, dtype=dtype) - height // 2
    x = torch.arange(width, device=device, dtype=dtype) - width // 2
    radius = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2)
    if normalized:
        radius = radius / (min(height, width) / 2)
    return radius


def band_masks(height, width, edges=DEFAULT_BAND_EDGES, normalized=True,
               exclude_dc=True, device=None, dtype=torch.float32):
    """返回 (band_names, masks)，masks 是 [H, W] 的布尔张量列表。

    edges 是低频/中频、中频/高频的分界半径，需严格递增且为正。
    exclude_dc=True 时低频带不含直流频点，避免单个频点主导频带统计；
    热图和径向曲线仍然会显示直流分量。
    """
    edges = tuple(float(edge) for edge in edges)
    if len(edges) != 2:
        raise ValueError('edges 需要两个分界值，例如 (1/3, 2/3)')
    if not 0 < edges[0] < edges[1]:
        raise ValueError(f'edges 必须严格递增且为正，实际为 {edges}')

    radius = frequency_radius(height, width, normalized=normalized,
                              device=device, dtype=dtype)
    bounds = (0.0,) + edges + (float('inf'),)
    masks = []
    for index in range(len(BAND_NAMES)):
        low, high = bounds[index], bounds[index + 1]
        mask = (radius >= low) & (radius < high)
        if index == 0 and exclude_dc:
            mask = mask & (radius > 0)
        masks.append(mask)
    return BAND_NAMES, masks


def spectral_gradient(images, grad):
    """由输入梯度计算 SGM，返回与输入同形状的非负张量 [N, 1, H, W]。

    images 是 [0, 1] 像素空间的灰度图（或 [N, H, W]），grad 是
    ∂L/∂images，与 images 同形状。输出为 fftshift 后的布局。
    """
    squeeze = images.dim() == 3
    if squeeze:
        images = images.unsqueeze(1)
        grad = grad.unsqueeze(1)
    if images.shape != grad.shape:
        raise ValueError(f'images 与 grad 形状不一致：'
                         f'{tuple(images.shape)} vs {tuple(grad.shape)}')

    spectrum = torch.fft.fftshift(
        torch.fft.fft2(images, dim=(-2, -1), norm='ortho'), dim=(-2, -1))
    grad_spectrum = torch.fft.fftshift(
        torch.fft.fft2(grad, dim=(-2, -1), norm='ortho'), dim=(-2, -1))

    # angle(0)=0，直流或零能量频点的相位安全地取 0。
    direction = torch.polar(torch.ones_like(spectrum.real),
                            torch.angle(spectrum))
    sgm = (torch.conj(grad_spectrum) * direction).real.abs()
    return sgm.squeeze(1) if squeeze else sgm


@torch.enable_grad()
def sgm_from_model(model, images, labels, loss_fn=None):
    """前向、计算交叉熵并反传，返回 (sgm, logits, loss_sum)。

    model 需接受与 images 相同的形状（通常为 attacks.base.NormalizedModel，
    它负责单通道复制和 ImageNet 归一化）。loss 使用 ``reduction='sum'``，
    这样逐样本梯度不随 batch size 缩放。
    """
    if loss_fn is None:
        loss_fn = F.cross_entropy
    images = images.detach().requires_grad_(True)
    logits = model(images)
    loss_sum = loss_fn(logits, labels, reduction='sum')
    grad = torch.autograd.grad(loss_sum, images)[0]
    sgm = spectral_gradient(images.detach(), grad)
    return sgm, logits.detach(), loss_sum.detach()


def _nonzero_denominator(total):
    """把零总量替换成 1，使对应的逐图占比为 0 而不是 NaN/inf。"""
    return torch.where(total > 0, total, torch.ones_like(total))


def band_energy_stats(sgm, edges=DEFAULT_BAND_EDGES, exclude_dc=True):
    """把逐图 SGM 汇总成频带能量/质量占比。

    sgm: [N, 1, H, W] 或 [N, H, W]，已 fftshift，非负。
    返回 dict，每个值都是 [N, 3] 张量（列顺序 low, mid, high）：
      * energy_share: 频带 ΣS² / 参与统计的全部频点 ΣS²；
      * mass_share:   频带 ΣS  / 参与统计的全部频点 ΣS；
      * mean_s:       频带内逐频点平均 |S|；
      * rms_s:        频带内 sqrt(mean S²)；
      * area_fraction: 三个频带的频点数占参与统计频点数的比例，[3]；
      * total_mass / total_energy: 参与统计频点的逐图 ΣS / ΣS²，[N]；
      * valid_energy / valid_mass: 总量严格大于 0 的样本掩码，[N]。
        极度自信的样本可能在 float32 前向中 softmax 饱和、输入梯度为 0，
        或 S 太小使 S² 下溢；这些样本的占比无定义，统计时应按掩码排除。

    逐图计算占比后再对样本平均，避免总能量大的图片主导结果。能量在
    float64 下平方和累加，避免 float32 的 S² 下溢把占比人为压低。
    """
    if sgm.dim() == 4:
        if sgm.shape[1] != 1:
            raise ValueError(f'期望单通道 SGM，实际为 {tuple(sgm.shape)}')
        sgm = sgm[:, 0]
    if sgm.dim() != 3:
        raise ValueError(f'期望 [N, H, W] 或 [N, 1, H, W]，实际为 {tuple(sgm.shape)}')
    if (sgm < 0).any():
        raise ValueError('SGM 应为非负张量')

    height, width = sgm.shape[-2:]
    names, masks = band_masks(height, width, edges, exclude_dc=exclude_dc,
                              device=sgm.device)
    # 用 float64 平方和累加：S 可能小到 1e-23，float32 的 S² 会下溢为 0。
    flat_sgm = sgm.to(torch.float64).reshape(sgm.shape[0], -1)
    flat_energy = flat_sgm.square()
    flat_masks = [mask.reshape(-1) for mask in masks]
    valid = torch.zeros_like(flat_masks[0])
    for mask in flat_masks:
        valid |= mask

    total_energy = flat_energy[:, valid].sum(dim=1)
    total_mass = flat_sgm[:, valid].sum(dim=1)
    total_bins = int(valid.sum().item())
    valid_energy = total_energy > 0
    valid_mass = total_mass > 0

    # 干净样本的梯度可能极小，不能用固定的 1e-12 截断分母，否则占比会
    # 整体缩水（总和小于 1）。只对恰好为零的样本返回 0 占比。
    energy_denom = _nonzero_denominator(total_energy)
    mass_denom = _nonzero_denominator(total_mass)

    columns = {key: [] for key in
               ('energy_share', 'mass_share', 'mean_s', 'rms_s')}
    area_fraction = []
    for mask in flat_masks:
        bins = int(mask.sum().item())
        energy = flat_energy[:, mask].sum(dim=1)
        mass = flat_sgm[:, mask].sum(dim=1)
        columns['energy_share'].append(energy / energy_denom)
        columns['mass_share'].append(mass / mass_denom)
        columns['mean_s'].append(mass / max(bins, 1))
        columns['rms_s'].append(torch.sqrt(energy / max(bins, 1)))
        area_fraction.append(bins / max(total_bins, 1))

    stats: dict = {key: torch.stack(value, dim=1)
                   for key, value in columns.items()}
    stats['area_fraction'] = torch.tensor(area_fraction, device=sgm.device)
    stats['total_mass'] = total_mass
    stats['total_energy'] = total_energy
    stats['valid_energy'] = valid_energy
    stats['valid_mass'] = valid_mass
    stats['analysed_bins'] = total_bins
    stats['bands'] = names
    return stats


def radial_profile(sgm, radius, bins=64):
    """把 SGM 按到直流分量的归一化半径分箱，返回逐图曲线 [N, bins]。

    radius 是 frequency_radius 的输出 [H, W]；每个半径区间取该区间内
    频点的平均 |S|。最后一个区间包含所有超出最大半径的频点（通常没有）。
    sgm 已在 fftshift 布局，与 radius 对齐。
    """
    if sgm.dim() == 4:
        if sgm.shape[1] != 1:
            raise ValueError(f'期望单通道 SGM，实际为 {tuple(sgm.shape)}')
        sgm = sgm[:, 0]
    if sgm.dim() != 3:
        raise ValueError(f'期望 [N, H, W] 或 [N, 1, H, W]，实际为 {tuple(sgm.shape)}')
    if radius.shape != sgm.shape[-2:]:
        raise ValueError(f'radius 与 SGM 空间尺寸不一致：'
                         f'{tuple(radius.shape)} vs {tuple(sgm.shape[-2:])}')
    if bins <= 0:
        raise ValueError(f'bins 必须为正整数，实际为 {bins}')

    flat_radius = radius.reshape(-1)
    max_radius = float(flat_radius.max().item())
    if max_radius <= 0:
        raise ValueError('radius 最大值为 0，无法分箱')
    index = torch.clamp((flat_radius / max_radius * bins).long(),
                        max=bins - 1)

    values = sgm.reshape(sgm.shape[0], -1)
    profile = torch.zeros(sgm.shape[0], bins, device=sgm.device,
                          dtype=values.dtype)
    profile.scatter_add_(1, index.unsqueeze(0).expand_as(values), values)
    counts = torch.zeros(bins, device=sgm.device, dtype=values.dtype)
    counts.scatter_add_(0, index,
                        torch.ones_like(flat_radius, dtype=values.dtype))
    profile = profile / counts.clamp_min(1).unsqueeze(0)

    centers = (torch.arange(bins, device=sgm.device, dtype=values.dtype) + 0.5)
    centers = centers / bins * max_radius
    return profile, centers
