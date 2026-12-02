"""在归一化前分析单通道图像。输入形状为批量×1×高×宽。"""

import math

import torch
import torch.nn.functional as F

from defense.spectral import frequency_radius
from utils.paired_metrics import distribution, mean_pixels


def smooth(image, kernel):
    """以反射边界卷积各通道，返回同尺寸的局部统计。"""
    radius = kernel.shape[-1] // 2
    padded = F.pad(image, (radius,) * 4, mode='reflect')
    return F.conv2d(
        padded, kernel.expand(image.shape[1], 1, -1, -1), groups=image.shape[1]
    )


def gaussian(image):
    """按输入设备建立标准差为 1.5 的 11×11 归一化高斯核。"""
    t = torch.arange(-5, 6, device=image.device, dtype=image.dtype)
    w = (-t.square() / 4.5).exp()
    w = w / w.sum()
    return w[:, None] * w


def describe(x):
    """由像素批量生成独立可观测的局部纹理、梯度和亮度统计图。"""
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    gx, gy = smooth(x, k), smooth(x, k.T)
    kernel = gaussian(x)
    moments = smooth(torch.cat([gx * gx, gy * gy, gx * gy, x, x * x], 1), kernel)
    xx, yy, xy, mu, second = moments.split(1, dim=1)
    coherence = torch.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-12)
    angle = torch.atan2(gy, gx)
    mag = torch.hypot(gx, gy)
    h, w = x.shape[-2:]
    pad = F.pad(x, (1,) * 4, mode='reflect')
    lbp = torch.zeros_like(x, dtype=torch.uint8)
    for bit, (i, j) in enumerate(
        ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    ):
        lbp |= (pad[:, :, i : i + h, j : j + w] >= x).byte() << bit
    bins = (x * 16).long().clamp_max(15)
    indicators = bins == torch.arange(16, device=x.device)[None, :, None, None]
    p = F.avg_pool2d(F.pad(indicators.float(), (3,) * 4, mode='reflect'), 7, stride=1)
    entropy = -(p * p.clamp_min(1e-12).log2()).sum(1, keepdim=True)
    return dict(
        x=x,
        mag=mag,
        angle=angle,
        coherence=coherence,
        orientation=0.5 * torch.atan2(2 * xy, xx - yy),
        lbp=lbp,
        entropy=entropy,
        variance=(second - mu.square()).clamp_min(0),
        mu=mu,
    )


def spectrum(x):
    """返回二维正交傅里叶变换移至中心后的逐频点能量。"""
    return (
        torch.fft.fftshift(torch.fft.fft2(x, norm='ortho'), dim=(-2, -1)).abs().square()
    )


def compare_images(a, b, eps, histogram_limit=None):
    """由两组描述图及像素预算计算逐图指标、径向能量与残差能量图。"""
    x, y = a['x'], b['x']
    d = y - x
    flat = d.flatten(1)
    mse = mean_pixels(d.square())
    ux, uy = a['mu'], b['mu']
    cov = smooth(x * y, gaussian(x)) - ux * uy
    ssim = (
        (2 * ux * uy + 0.01**2)
        * (2 * cov + 0.03**2)
        / (
            (ux.square() + uy.square() + 0.01**2)
            * (a['variance'] + b['variance'] + 0.03**2)
        )
    )
    cx = x.flatten(1) - mean_pixels(x)[:, None]
    cy = y.flatten(1) - mean_pixels(y)[:, None]
    linf = flat.abs().amax(1)
    result = dict(
        mae=mean_pixels(d.abs()),
        mse=mse,
        rmse=mse.sqrt(),
        psnr=-10 * mse.log10(),
        ssim=mean_pixels(ssim),
        pearson=F.cosine_similarity(cx, cy),
        l0=(flat != 0).sum(1),
        l1=flat.abs().sum(1),
        l2=flat.norm(dim=1),
        linf=linf,
        over_budget=linf > eps + 1e-7,
        positive=mean_pixels(d > 0),
        negative=mean_pixels(d < 0),
        zero=mean_pixels(d == 0),
    )
    limit = round(eps * 255) if histogram_limit is None else histogram_limit
    rounded = (255 * d).round()
    for level in range(-limit, limit + 1):
        result[f'delta_bin_{level}'] = mean_pixels(rounded == level)
    result['delta_outside_bins'] = mean_pixels(rounded.abs() > limit)
    for key in ('mag', 'coherence', 'entropy', 'variance'):
        diff = b[key] - a[key]
        result.update(
            {
                f'clean_{key}': mean_pixels(a[key]),
                f'adv_{key}': mean_pixels(b[key]),
                f'{key}_mae': mean_pixels(diff.abs()),
                f'{key}_delta': mean_pixels(diff),
                f'{key}_sd': diff.flatten(1).std(1, unbiased=False),
            }
        )
    result['mag_rmse'] = mean_pixels((b['mag'] - a['mag']).square()).sqrt()
    result['mag_change'] = result['mag_mae'] / (result['clean_mag'] + 1e-12)
    valid = (a['mag'] > 1 / 255) & (b['mag'] > 1 / 255)
    count = valid.flatten(1).sum(1)
    angle = a['angle'] - b['angle']
    result['angle_valid_fraction'] = mean_pixels(valid)
    result['angle_degrees'] = (
        (torch.atan2(angle.sin(), angle.cos()).abs() * valid).flatten(1).sum(1)
        * (180 / math.pi)
        / count
    )

    def angle_hist(view):
        """由有效位置的方向编码返回带掩膜的逐图方向直方图。"""
        code = ((view['angle'] + math.pi) * (18 / (2 * math.pi))).long().clamp(0, 17)
        hist = distribution(torch.where(valid, code, 18), 19)[:, :18]
        return hist / hist.sum(1, keepdim=True)

    result['angle_hist_tv'] = (angle_hist(a) - angle_hist(b)).abs().sum(1) / 2
    result['lbp_change'] = mean_pixels(a['lbp'] != b['lbp'])
    result['lbp_hist_tv'] = (
        distribution(a['lbp'], 256) - distribution(b['lbp'], 256)
    ).abs().sum(1) / 2
    for side, view in [('clean', a), ('adv', b)]:
        hist = distribution((view['coherence'] * 10).long().clamp(0, 9), 10)
        result.update({f'{side}_coherence_bin_{i}': hist[:, i] for i in range(10)})
    energy = spectrum(d)
    radius = frequency_radius(*x.shape[-2:], device=x.device)
    total = energy.flatten(1).sum(1)
    result['fft_energy'] = total
    for name, mask in [
        ('low', radius < 1 / 3),
        ('mid', (radius >= 1 / 3) & (radius < 2 / 3)),
        ('high', radius >= 2 / 3),
    ]:
        result['fft_' + name] = energy[:, :, mask].sum((1, 2)) / total
    bins = (radius / math.sqrt(2) * 32).long().clamp_max(31).flatten()
    radial = x.new_zeros(len(x), 32)
    radial.scatter_add_(1, bins.expand(len(x), -1), energy.flatten(1))
    return result, radial / total[:, None], energy
