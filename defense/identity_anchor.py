"""基于 Gabor 身份锚点的测试时深度特征修正。

方法分三步，全部在推理阶段完成，不更新模型参数：

1. **注册**：对每张已注册的干净掌纹提取两部分表示——

   * Gabor 描述子：多尺度、多方向的竞争方向编码（默认 CompCode 实部
     最小判决）按分块方向直方图汇总，逐图 L2 归一化后逐张保留，用于检索；
   * 深度向量：冻结 CNN 分类层之前的嵌入，逐图 L2 归一化后按身份求均值，
     再归一化，得到该身份的深度原型 ``p_c``。

2. **检索**：对输入图像提取同一套 Gabor 描述子，与注册描述子做余弦匹配，
   取得分最高的注册图，其身份即身份锚点 ``c*``。

3. **修正**：设查询深度特征为 ``z``、锚点身份的单位原型为 ``p``，只调整
   特征方向、保留原长度：

   .. math::

       z_{corr} = \\|z\\|_2
       \\frac{(1-\\alpha)\\hat z + \\alpha p}
            {\\|(1-\\alpha)\\hat z + \\alpha p\\|_2},
       \\qquad \\hat z = \\frac{z}{\\|z\\|_2}.

   ``alpha=0`` 退化为原始特征，``alpha=1`` 只保留原型方向而沿用查询特征的
   长度。修正后的向量送入原分类头重新预测。推理时不需要攻击类型、扰动
   预算、真实身份或干净图像。

输入约定：注册与查询数据集都应输出 ``[N, 3, H, W]``、取值 ``[0, 1]`` 的
像素张量（与 ``data.dataset`` 的评估变换一致），ImageNet 归一化在本模块
内部完成。Gabor 描述子始终在 ``[0, 1]`` 像素空间计算。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from defense.features import EmbeddingExtractor, final_classifier
from defense.gabor import (
    COMPETITION_RULES, DEFAULT_ORIENTATIONS, DEFAULT_WAVELENGTHS,
    REAL_DOMINANCE, compete_orientation, make_gabor_bank,
    orientation_histogram,
)
from utils.features import normalize_images

DEFAULT_GRID = 4
DEFAULT_DOMINANCE = REAL_DOMINANCE
ANCHOR_RULES = COMPETITION_RULES
LEGACY_DOMINANCE = 'max'  # 旧图库未记录规则时沿用当时的幅值最大
DEFAULT_ALPHA = 0.75


def build_gabor_bank(image_size, wavelengths=DEFAULT_WAVELENGTHS,
                     orientations=DEFAULT_ORIENTATIONS, grid=DEFAULT_GRID,
                     dominance=DEFAULT_DOMINANCE, sigma_ratio=0.56,
                     gamma=0.5, pad_ratio=3.0, device=None,
                     dtype=torch.float32):
    """构造方法使用的 Gabor 滤波器组，并检查分块网格与竞争规则。

    参数与 :func:`defense.gabor.make_gabor_bank` 相同；``grid`` 是方向
    直方图的分块数，``dominance`` 可选实部最小（real_min）或幅值竞争（max/min）。
    """
    if dominance not in ANCHOR_RULES:
        raise ValueError(f'不支持的主方向规则 {dominance!r}，'
                         f'可选 {", ".join(ANCHOR_RULES)}')
    if grid < 1 or grid > image_size:
        raise ValueError(f'分块数 grid={grid} 超出图像尺寸 {image_size}')
    return make_gabor_bank(
        image_size, image_size, wavelengths=wavelengths,
        orientations=orientations, sigma_ratio=sigma_ratio, gamma=gamma,
        pad_ratio=pad_ratio, device=device, dtype=dtype)


@torch.no_grad()
def gabor_descriptors(images, bank, grid=DEFAULT_GRID,
                      dominance=DEFAULT_DOMINANCE, filter_chunk=8):
    """把一批像素图编码为 L2 归一化的 Gabor 身份描述子 ``[N, D]``。

    描述子是每个尺度、每个分块的方向编码直方图拼接后整体归一化，
    维度为 ``num_scales × grid × grid × num_orientations``。默认竞争规则
    ``real_min`` 采用经典 CompCode 的实部最小判决。输入必须是 ``[0, 1]``
    像素图；如果误传了 ImageNet 归一化后的张量，这里会直接报错。
    """
    if images.numel() and (images.min() < -1e-3 or images.max() > 1 + 1e-3):
        raise ValueError('Gabor 描述子需要 [0, 1] 像素图，'
                         '请勿传入 ImageNet 归一化后的张量')
    codes = compete_orientation(images, bank, dominance, filter_chunk)
    histogram = orientation_histogram(codes, bank, grid=grid)
    values = histogram.reshape(histogram.shape[0], -1)
    return F.normalize(values, dim=1)


@dataclass
class IdentityGallery:
    """注册身份的 Gabor 描述子、深度原型及其标签。

    ``descriptors`` 逐张保留，``[Ng, Dg]``；``descriptor_labels`` 是每张
    注册图的身份标签 ``[Ng]``。``prototypes`` 是每个注册身份的单位深度
    原型 ``[C, Dz]``，``prototype_labels`` 是对应的有序标签 ``[C]``。
    """

    descriptors: torch.Tensor
    descriptor_labels: torch.Tensor
    prototypes: torch.Tensor
    prototype_labels: torch.Tensor
    dominance: str | None = None  # 旧图库没有记录方向规则

    @property
    def num_identities(self):
        return int(self.prototype_labels.numel())

    @property
    def num_images(self):
        return int(self.descriptors.shape[0])

    def to(self, device):
        """返回一个张量都位于 ``device`` 上的副本。"""
        return IdentityGallery(
            descriptors=self.descriptors.to(device),
            descriptor_labels=self.descriptor_labels.to(device),
            prototypes=self.prototypes.to(device),
            prototype_labels=self.prototype_labels.to(device),
            dominance=self.dominance,
        )

    def prototype_index(self, labels):
        """把身份标签映射到 ``prototypes`` 的行号，未知标签会报错。"""
        labels = labels.to(self.prototype_labels.device)
        if self.prototype_labels.numel() == 0:
            raise ValueError('身份图库为空')
        position = torch.searchsorted(self.prototype_labels, labels)
        position = position.clamp(max=self.prototype_labels.numel() - 1)
        matched = self.prototype_labels[position] == labels
        if not bool(matched.all()):
            missing = torch.unique(labels[~matched]).cpu().tolist()
            raise KeyError(f'身份图库中没有标签 {missing[:10]}'
                           f'{" 等" if len(missing) > 10 else ""}')
        return position

    def prototypes_for(self, labels):
        """返回标签对应的单位深度原型 ``[N, Dz]``，未知标签报错。"""
        return self.prototypes[self.prototype_index(labels)]

    def prototypes_and_mask(self, labels):
        """返回 ``(原型 [N, Dz], 是否注册 [N])``，未知标签返回零向量。

        用于诊断性 oracle：如果注册集没有覆盖某个查询身份（例如用
        ``--gallery-limit`` 抽样时），对应的行由掩码标记，评估时应排除。
        """
        labels = labels.to(self.prototype_labels.device)
        if self.prototype_labels.numel() == 0:
            raise ValueError('身份图库为空')
        position = torch.searchsorted(self.prototype_labels, labels)
        position = position.clamp(max=self.prototype_labels.numel() - 1)
        matched = self.prototype_labels[position] == labels
        prototypes = self.prototypes[position] * matched[:, None]
        return prototypes, matched

    @torch.no_grad()
    def retrieve(self, descriptors, chunk=2048):
        """Gabor 余弦检索，返回 ``(标签, 注册图行号, 分数)``。

        相似度矩阵按查询分块计算，6000×6000 的完整矩阵不会一次驻留显存。
        """
        if descriptors.dim() != 2:
            raise ValueError(f'期望 [N, D] 描述子，实际为 {tuple(descriptors.shape)}')
        if descriptors.shape[1] != self.descriptors.shape[1]:
            raise ValueError(
                f'查询描述子维度 {descriptors.shape[1]} 与注册描述子 '
                f'{self.descriptors.shape[1]} 不一致')
        descriptors = F.normalize(descriptors.to(self.descriptors.device), dim=1)

        labels, indices, scores = [], [], []
        for start in range(0, descriptors.shape[0], chunk):
            similarity = descriptors[start:start + chunk] @ self.descriptors.T
            best_score, best_index = similarity.max(dim=1)
            labels.append(self.descriptor_labels[best_index])
            indices.append(best_index)
            scores.append(best_score)
        return torch.cat(labels), torch.cat(indices), torch.cat(scores)

    def save(self, path):
        """把图库保存为 npz，便于复用耗时的注册结果。"""
        path = Path(path)
        if path.suffix.lower() != '.npz':
            path = path.with_suffix('.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            descriptors=self.descriptors.detach().cpu().numpy(),
            descriptor_labels=self.descriptor_labels.detach().cpu().numpy(),
            prototypes=self.prototypes.detach().cpu().numpy(),
            prototype_labels=self.prototype_labels.detach().cpu().numpy(),
            dominance=self.dominance or '',
        )
        return path

    @classmethod
    def load(cls, path, device=None):
        """读取 :meth:`save` 写出的 npz。"""
        with np.load(path) as data:
            gallery = cls(
                descriptors=torch.from_numpy(data['descriptors']),
                descriptor_labels=torch.from_numpy(data['descriptor_labels']),
                prototypes=torch.from_numpy(data['prototypes']),
                prototype_labels=torch.from_numpy(data['prototype_labels']),
                dominance=(str(data['dominance'].item()) or None) if 'dominance' in data else None,
            )
        return gallery.to(device) if device is not None else gallery


@torch.no_grad()
def register_gallery(model, dataset, bank, device, batch_size=64,
                     num_workers=0, grid=DEFAULT_GRID,
                     dominance=DEFAULT_DOMINANCE, filter_chunk=8,
                     desc='注册身份'):
    """从干净注册集建立 Gabor 描述子库与深度原型。

    ``dataset`` 必须输出 ``[N, 3, H, W]``、取值 ``[0, 1]`` 的像素图。
    每个身份的深度原型由该身份所有注册图单位嵌入的均值再归一化得到。
    """
    if len(dataset) == 0:
        raise ValueError('注册数据集为空')
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    descriptors, embeddings, labels = [], [], []
    with EmbeddingExtractor(model) as extractor:
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            descriptors.append(
                gabor_descriptors(images, bank, grid, dominance, filter_chunk).cpu())
            embeddings.append(extractor(normalize_images(images)).cpu())
            labels.append(targets)
    descriptors = torch.cat(descriptors).float()
    embeddings = F.normalize(torch.cat(embeddings).float(), dim=1, eps=1e-12)
    labels = torch.cat(labels)

    unique_labels, inverse, counts = torch.unique(
        labels, return_inverse=True, return_counts=True)
    sums = torch.zeros(unique_labels.numel(), embeddings.shape[1])
    sums.index_add_(0, inverse, embeddings)
    prototypes = F.normalize(sums / counts[:, None], dim=1, eps=1e-12)

    return IdentityGallery(
        descriptors=descriptors.to(device),
        descriptor_labels=labels.to(device),
        prototypes=prototypes.to(device),
        prototype_labels=unique_labels.to(device),
        dominance=dominance,
    )


def correct_features(features, prototypes, alpha=DEFAULT_ALPHA):
    """按 ``(1-alpha)·ẑ + alpha·p`` 修正方向并保留原特征长度。

    ``features`` 与 ``prototypes`` 形状相同 ``[N, D]``，原型应当已 L2
    归一化。返回 ``[N, D]``；``alpha=0`` 精确返回原特征。
    """
    if features.shape != prototypes.shape:
        raise ValueError(f'特征 {tuple(features.shape)} 与原型 '
                         f'{tuple(prototypes.shape)} 形状不一致')
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f'alpha 必须在 [0, 1] 内，实际为 {alpha}')

    norms = features.norm(dim=1, keepdim=True)
    unit = features / norms.clamp_min(1e-12)
    mixed = (1.0 - alpha) * unit + alpha * prototypes
    mixed_norm = mixed.norm(dim=1, keepdim=True)
    direction = torch.where(mixed_norm > 1e-12, mixed / mixed_norm,
                            prototypes)
    return norms * direction


@dataclass
class CorrectionOutput:
    """一次前向的修正结果，供评估脚本直接汇总。"""

    embeddings: torch.Tensor          # [N, D] 原始深度特征
    corrected: torch.Tensor           # [N, D] 修正后的深度特征
    logits: torch.Tensor              # [N, C] 原始分类
    corrected_logits: torch.Tensor    # [N, C] 修正后分类
    anchor_labels: torch.Tensor       # [N] Gabor 检索到的身份
    anchor_scores: torch.Tensor       # [N] 检索余弦分数
    anchor_indices: torch.Tensor      # [N] 命中的注册图行号
    prototypes: torch.Tensor          # [N, D] 锚点身份原型
    cosine_before: torch.Tensor       # [N] cos(ẑ, p)
    cosine_after: torch.Tensor        # [N] cos(z_corr/‖z_corr‖, p)


class AnchorCorrectionDefense:
    """注册、检索、原型修正的推理封装。

    典型用法::

        gallery = register_gallery(model, session1_dataset, bank, device)
        defense = AnchorCorrectionDefense(model, gallery, bank)
        output = defense.analyse(images, alpha=0.75)
        prediction = output.corrected_logits.argmax(1)
    """

    def __init__(self, model, gallery, bank, grid=DEFAULT_GRID,
                 dominance=None, filter_chunk=8):
        if dominance is None:
            dominance = gallery.dominance or LEGACY_DOMINANCE
        if gallery.dominance is not None and dominance != gallery.dominance:
            raise ValueError('查询方向判决与注册图库不一致')
        if gallery.descriptors.shape[1] != _descriptor_dim(bank, grid):
            raise ValueError('图库描述子维度与当前 Gabor 配置不一致')
        self.model = model.eval()
        self.gallery = gallery
        self.bank = bank
        self.grid = grid
        self.dominance = dominance
        self.filter_chunk = filter_chunk
        self.classifier = final_classifier(model)

    @classmethod
    def register(cls, model, dataset, bank, device, **kwargs):
        """从注册数据集建立图库并返回推理封装。"""
        grid = kwargs.pop('grid', DEFAULT_GRID)
        dominance = kwargs.pop('dominance', DEFAULT_DOMINANCE)
        filter_chunk = kwargs.pop('filter_chunk', 8)
        batch_size = kwargs.pop('batch_size', 64)
        num_workers = kwargs.pop('num_workers', 0)
        desc = kwargs.pop('desc', '注册身份')
        if kwargs:
            raise TypeError(f'未知参数：{", ".join(kwargs)}')
        gallery = register_gallery(
            model, dataset, bank, device, batch_size=batch_size,
            num_workers=num_workers, grid=grid, dominance=dominance,
            filter_chunk=filter_chunk, desc=desc)
        return cls(model, gallery, bank, grid=grid, dominance=dominance,
                   filter_chunk=filter_chunk)

    @torch.no_grad()
    def encode(self, images):
        """执行 Gabor 检索与 CNN 前向，返回不依赖 ``alpha`` 的中间结果。

        返回字段：``embeddings``、``anchor_labels``、``anchor_scores``、
        ``anchor_indices``、``prototypes`` 和 ``cosine_before``。多个
        ``alpha`` 共享这一次前向，只需在特征空间重复修正。
        """
        device = next(self.model.parameters()).device
        images = images.to(device)
        descriptors = gabor_descriptors(
            images, self.bank, self.grid, self.dominance, self.filter_chunk)
        anchor_labels, anchor_indices, anchor_scores = self.gallery.retrieve(
            descriptors)
        prototypes = self.gallery.prototypes_for(anchor_labels)

        with EmbeddingExtractor(self.model) as extractor:
            embeddings = extractor(normalize_images(images))
        unit = F.normalize(embeddings, dim=1, eps=1e-12)
        return {
            'embeddings': embeddings,
            'anchor_labels': anchor_labels,
            'anchor_scores': anchor_scores,
            'anchor_indices': anchor_indices,
            'prototypes': prototypes,
            'cosine_before': (unit * prototypes).sum(dim=1),
        }

    @torch.no_grad()
    def analyse(self, images, alpha=DEFAULT_ALPHA):
        """对一批像素图执行检索 + 修正，返回 :class:`CorrectionOutput`。

        修正结果与原始分类都来自同一次模型前向；``alpha`` 只在特征空间
        做线性混合，不需要重新跑 CNN。
        """
        encoded = self.encode(images)
        embeddings = encoded['embeddings']
        prototypes = encoded['prototypes']
        corrected = correct_features(embeddings, prototypes, alpha)
        corrected_unit = F.normalize(corrected, dim=1, eps=1e-12)
        return CorrectionOutput(
            embeddings=embeddings,
            corrected=corrected,
            logits=self.classifier(embeddings),
            corrected_logits=self.classifier(corrected),
            anchor_labels=encoded['anchor_labels'],
            anchor_scores=encoded['anchor_scores'],
            anchor_indices=encoded['anchor_indices'],
            prototypes=prototypes,
            cosine_before=encoded['cosine_before'],
            cosine_after=(corrected_unit * prototypes).sum(dim=1),
        )


def _descriptor_dim(bank, grid):
    """统一的描述子维度定义，供图库一致性检查使用。"""
    return bank.num_scales * grid * grid * bank.num_orientations
