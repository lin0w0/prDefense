"""Gabor 引导的引导滤波结构保持变换。

在 [0, 1] 像素空间上，把待处理图像 ``p`` 与它在尺度 λ 的 Gabor 视图 ``I``
一起送入 He 等人的引导滤波::

    q = a · I + b

其中 ``a``、``b`` 在每个 (2r+1)×(2r+1) 窗口内由 ``I`` 与 ``p`` 的局部
协方差/方差估计，再对窗口平均。输出 ``q`` 在每个局部窗口内是引导图 ``I``
的线性函数，因此保留 ``I`` 的粗结构（尺度 λ 的掌纹主线/褶皱），同时对
``p`` 做边缘保持平滑，把不与粗结构对齐的细粒度对抗扰动平均掉。

Gabor 视图默认取该尺度所有方向的能量（各方向幅值平方和的平方根），再
逐图线性归一化到 [0, 1]。输入是 ``[N, C, H, W]``、取值 ``[0, 1]`` 的批量
张量；``source`` 为三通道灰度复制图时，单通道引导图会自动扩展。引导滤波
输出是浮点结果，线性外推可能轻微越界，送入分类器前通常需要 clamp 到
[0, 1]（实验脚本已这样做）。

典型用法::

    from defense.gabor import make_gabor_bank
    from defense.guided import gabor_views, guided_filter

    bank = make_gabor_bank(224, 224, wavelengths=[12, 16, 24], orientations=6)
    views = gabor_views(images, bank)             # [N, S, H, W]，逐图归一化
    q = guided_filter(views[:, 1:2], images, radius=1, eps=1e-5)

掌纹 ROI 的局部对比度很低（细节幅度约 1%），所以实际用于识别率实验时
``eps`` 要比自然图像常用的 1e-2 小得多（本项目的实验脚本默认 1e-5）；
``radius`` 则决定平滑强度，窗口越大越能压制强攻击，但越容易丢掉细纹理。
"""

import torch
import torch.nn.functional as F

from defense.gabor import gabor_magnitude

POOL_MODES = ('energy', 'mean', 'max')


def box_mean(images, radius):
    """半径为 ``radius`` 的方窗均值滤波，使用反射填充保持尺寸不变。"""
    if images.dim() != 4:
        raise ValueError(f'期望 [N, C, H, W] 输入，实际为 {tuple(images.shape)}')
    if radius < 1:
        raise ValueError(f'窗口半径必须为正整数，实际为 {radius}')
    height, width = images.shape[-2:]
    if 2 * radius + 1 > min(height, width):
        raise ValueError(f'窗口半径 {radius} 超出图像尺寸 {height}×{width}')
    kernel = 2 * radius + 1
    padded = F.pad(images, (radius,) * 4, mode='reflect')
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1)


def normalize_guide(guide, eps=1e-8):
    """逐图、逐通道把引导图线性归一化到 [0, 1]，避免常数图除零。"""
    if guide.dim() != 4:
        raise ValueError(f'期望 [N, C, H, W] 输入，实际为 {tuple(guide.shape)}')
    flat = guide.flatten(2)
    low = flat.amin(dim=2, keepdim=True)
    high = flat.amax(dim=2, keepdim=True)
    scaled = (flat - low) / (high - low).clamp_min(eps)
    return scaled.reshape_as(guide)


@torch.no_grad()
def gabor_views(images, bank, pool='energy', normalize=True, filter_chunk=8):
    """返回每个尺度的 Gabor 视图 ``[N, S, H, W]``。

    ``pool`` 控制同一尺度内各方向的合并方式：

    * ``energy``：``sqrt(sum(magnitude²))``，标准 Gabor 能量（默认）；
    * ``mean``：各方向幅度均值；
    * ``max``：各方向最大幅度（对应 ``dominant_orientation`` 的 max 规则）。

    与 :func:`defense.gabor.gabor_magnitude` 一样，输入会转成灰度并在频域
    计算，滤波器组一次构造、按批复用；``filter_chunk`` 只影响显存占用。
    """
    if pool not in POOL_MODES:
        raise ValueError(f'不支持的方向合并方式 {pool!r}，可选 {", ".join(POOL_MODES)}')
    magnitude = gabor_magnitude(images, bank, filter_chunk=filter_chunk)
    count, height, width = magnitude.shape[0], magnitude.shape[-2], magnitude.shape[-1]
    scores = magnitude.reshape(count, bank.num_scales, bank.num_orientations,
                               height, width)
    if pool == 'energy':
        view = scores.pow(2).sum(dim=2).sqrt()
    elif pool == 'mean':
        view = scores.mean(dim=2)
    else:
        view = scores.max(dim=2).values
    return normalize_guide(view) if normalize else view


@torch.no_grad()
def guided_filter(guide, source, radius, eps=1e-2):
    """He 等人的引导滤波：用 ``guide`` 引导平滑 ``source``。

    参数
    ----
    guide  : ``[N, 1, H, W]`` 或 ``[N, C, H, W]``，引导图；
    source : ``[N, C, H, W]``，待平滑图像；
    radius : 方窗半径（像素）；
    eps    : 正则项，防止平坦区域除零；函数默认 1e-2 适合自然图像。掌纹
             ROI 对比度低，识别率实验用 1e-5 左右，避免把细节整体压平。
    """
    if eps <= 0:
        raise ValueError(f'正则项 eps 必须为正数，实际为 {eps}')
    if guide.dim() != 4 or source.dim() != 4:
        raise ValueError('guide 与 source 都需要是 [N, C, H, W] 张量')
    if guide.shape[-2:] != source.shape[-2:]:
        raise ValueError(f'引导图与输入尺寸不一致：{tuple(guide.shape[-2:])} vs '
                         f'{tuple(source.shape[-2:])}')
    if guide.shape[0] != source.shape[0]:
        raise ValueError('引导图与输入的批量大小不一致')
    if guide.shape[1] == 1 and source.shape[1] > 1:
        guide = guide.expand(-1, source.shape[1], -1, -1)
    elif guide.shape[1] != source.shape[1]:
        raise ValueError(f'引导图通道数 {guide.shape[1]} 与输入 {source.shape[1]} 不匹配')

    guide = guide.to(dtype=source.dtype)
    mean_guide = box_mean(guide, radius)
    mean_source = box_mean(source, radius)
    corr_guide_source = box_mean(guide * source, radius)
    corr_guide = box_mean(guide * guide, radius)

    variance = corr_guide - mean_guide * mean_guide
    covariance = corr_guide_source - mean_guide * mean_source
    slope = covariance / (variance + eps)
    intercept = mean_source - slope * mean_guide
    return box_mean(slope, radius) * guide + box_mean(intercept, radius)


@torch.no_grad()
def gabor_guided_transform(images, bank, wavelengths, radius=1, eps=1e-5,
                           pool='energy', filter_chunk=8):
    """对一批图像做单/多尺度 Gabor 引导滤波，返回同形状的 [0, 1] 图像。

    ``wavelengths`` 是使用的 Gabor 尺度（像素），可以是一个数或序列；
    ``bank`` 需要包含这些尺度。多个尺度分别滤波后取平均。输出可能轻微
    越界，函数内已 clamp 到 [0, 1]，可直接用于展示或分类。
    """
    if isinstance(wavelengths, (int, float)):
        wavelengths = (wavelengths,)
    scales = [int(round(float(value))) for value in bank.wavelengths.reshape(
        bank.num_scales, bank.num_orientations)[:, 0]]
    indices = []
    for wavelength in wavelengths:
        value = int(round(float(wavelength)))
        if value not in scales:
            raise ValueError(f'滤波器组不含 λ={value}，可选 {scales}')
        indices.append(scales.index(value))
    if not indices:
        raise ValueError('至少需要一个 Gabor 尺度')

    views = gabor_views(images, bank, pool, filter_chunk=filter_chunk)
    outputs = [guided_filter(views[:, index:index + 1], images, radius, eps=eps)
               for index in indices]
    result = torch.stack(outputs).mean(dim=0) if len(outputs) > 1 else outputs[0]
    return result.clamp(0.0, 1.0)


def scaled_radius(wavelength, ratio=0.5, minimum=1):
    """把 Gabor 波长换算成引导滤波窗口半径，默认取半个波长。"""
    if wavelength <= 0:
        raise ValueError(f'波长必须为正数，实际为 {wavelength}')
    if ratio <= 0:
        raise ValueError(f'半径比例必须为正数，实际为 {ratio}')
    return max(int(minimum), int(round(ratio * wavelength)))
