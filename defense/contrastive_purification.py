"""Gabor 身份锚点对比净化（Gabor Identity-Anchored Contrastive Purification）。

这是 ``defense.identity_anchor`` 之外的独立推理方法，不修改原有的
"Gabor 检索 + 深度原型修正" 路径。核心思想借鉴 CSR 的对比矫正：

* **正锚点**：Gabor 检索到的身份 ``c*`` 的**真实干净图库特征** ``z+``，
  而不是类原型；
* **负锚点**：对抗样本自身的深度特征 ``z-``；
* 在输入空间做 PGD，最大化"靠近 ``z+``、远离 ``z-``"，同时用 Gabor 响应
  一致性和输入邻近约束；
* 最后把矫正后的图像送回**原模型**分类，而不是在特征层强制路由到锚点。

与 CSR 的区别：CSR 用低通图特征作正锚点，掌纹身份信息在脊线结构里，
低通可能破坏身份；这里用 Gabor 身份检索到的干净图库特征作正锚点。

推理流程：:

    x_adv
      -> Gabor 描述子检索得到 c*（锚点身份）与置信度
      -> 取 c* 的干净图库中离查询最近的深度特征 z+
      -> z- = f(x_adv)
      -> 输入空间对比 PGD 得到 x_corr
      -> 原模型 f(x_corr) 分类

输入约定：``[N, 3, H, W]``、取值 ``[0, 1]`` 的像素图；ImageNet 归一化在本
模块内部完成。Gabor 描述子/响应始终在 ``[0, 1]`` 像素空间计算。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from defense.features import EmbeddingExtractor, final_classifier
from defense.identity_anchor import DEFAULT_DOMINANCE, DEFAULT_GRID, gabor_descriptors
from defense.lowpass import apply_lowpass
from utils.features import normalize_images

DEFAULT_GABOR_POOL = 4
DEFAULT_STEPS = 5
DEFAULT_PURIFY_EPS = 4.0 / 255.0
DEFAULT_STEP_SIZE = 1.0 / 255.0
DEFAULT_LAMBDA_NEG = 0.5
DEFAULT_MU_GABOR = 0.1
DEFAULT_NU_PROX = 0.0
DEFAULT_CLS_WEIGHT = 0.0
DEFAULT_MARGIN_TAU = 1.0


def gabor_pooled(images, bank, pool=DEFAULT_GABOR_POOL, filter_chunk=8):
    """可微的多尺度 Gabor 响应签名，返回 L2 归一化的 ``[N, K*pool*pool]``。

    ``defense.gabor.gabor_magnitude`` 被 ``torch.no_grad`` 包裹，不能用于
    对输入求梯度。这里复用同一个滤波器组，在 FFT 域重算幅度响应，再池化
    成固定大小的签名，作为对比净化中的身份一致性项。
    """
    if images.dim() != 4:
        raise ValueError(f'期望 [N, C, H, W] 输入，实际为 {tuple(images.shape)}')
    if images.shape[1] != 1:
        images = images.mean(dim=1, keepdim=True)
    if images.shape[-2:] != (bank.height, bank.width):
        raise ValueError(
            f'图像尺寸 {tuple(images.shape[-2:])} 与滤波器组 '
            f'{bank.height}×{bank.width} 不一致')

    padded = F.pad(images, (bank.pad,) * 4, mode='reflect')
    spectrum = torch.fft.fft2(padded)
    top, left = bank.pad, bank.pad
    bottom, right = top + bank.height, left + bank.width
    chunks = []
    for start in range(0, bank.num_filters, filter_chunk):
        stop = min(start + filter_chunk, bank.num_filters)
        response = torch.fft.ifft2(spectrum * bank.masks[start:stop][None])
        chunks.append(response[..., top:bottom, left:right].abs())
    magnitude = torch.cat(chunks, dim=1)
    pooled = F.adaptive_avg_pool2d(magnitude, (pool, pool)).flatten(1)
    return F.normalize(pooled, dim=1, eps=1e-12)


@dataclass
class ContrastiveGallery:
    """逐图保留的 Gabor 描述子、干净深度特征和 Gabor 响应签名。"""

    descriptors: torch.Tensor        # [Ng, Dg]，L2 归一化
    descriptor_labels: torch.Tensor   # [Ng]
    features: torch.Tensor            # [Ng, Dz]，L2 归一化的干净深度特征
    feature_labels: torch.Tensor      # [Ng]
    prototypes: torch.Tensor          # [C, Dz]
    prototype_labels: torch.Tensor    # [C]
    gabor_vectors: torch.Tensor       # [Ng, Dv]，L2 归一化的池化 Gabor 签名
    dominance: str                    # 查询判决规则
    gabor_pool: int                   # 签名池化尺寸

    @property
    def num_images(self):
        return int(self.descriptors.shape[0])

    @property
    def num_identities(self):
        return int(self.prototype_labels.numel())

    def to(self, device):
        return ContrastiveGallery(
            descriptors=self.descriptors.to(device),
            descriptor_labels=self.descriptor_labels.to(device),
            features=self.features.to(device),
            feature_labels=self.feature_labels.to(device),
            prototypes=self.prototypes.to(device),
            prototype_labels=self.prototype_labels.to(device),
            gabor_vectors=self.gabor_vectors.to(device),
            dominance=self.dominance,
            gabor_pool=self.gabor_pool,
        )

    @torch.no_grad()
    def retrieve(self, descriptors, chunk=2048):
        """Gabor 余弦检索，返回 ``(标签, 注册图行号, 分数)``。"""
        if descriptors.dim() != 2:
            raise ValueError(f'期望 [N, D] 描述子，实际为 {tuple(descriptors.shape)}')
        descriptors = F.normalize(descriptors.to(self.descriptors.device), dim=1)
        labels, indices, scores = [], [], []
        for start in range(0, descriptors.shape[0], chunk):
            similarity = descriptors[start:start + chunk] @ self.descriptors.T
            best_score, best_index = similarity.max(dim=1)
            labels.append(self.descriptor_labels[best_index])
            indices.append(best_index)
            scores.append(best_score)
        return torch.cat(labels), torch.cat(indices), torch.cat(scores)

    @torch.no_grad()
    def positive_anchors(self, anchor_labels, query_features, k=1):
        """从锚点身份的干净图库中选离查询最近的 ``k`` 张作为正锚点。

        返回 ``(z_pos, g_pos, gallery_indices)``，三者都已 L2 归一化；
        ``query_features`` 应为单位向量 ``[N, Dz]``。
        """
        if k < 1:
            raise ValueError(f'positive k 必须为正整数，实际为 {k}')
        query = F.normalize(query_features, dim=1, eps=1e-12)
        similarity = query @ self.features.T                       # [N, Ng]
        mask = self.feature_labels[None, :] == anchor_labels[:, None]
        similarity = similarity.masked_fill(~mask, float('-inf'))
        k = min(k, int(mask.sum(dim=1).min().item()))
        if k < 1:
            raise ValueError('锚点身份在干净图库中没有可用特征')
        topk = similarity.topk(k, dim=1)
        indices = topk.indices                                   # [N, k]
        weights = torch.softmax(topk.values, dim=1)              # [N, k]
        z_pos = (self.features[indices] * weights[..., None]).sum(dim=1)
        g_pos = (self.gabor_vectors[indices] * weights[..., None]).sum(dim=1)
        return (F.normalize(z_pos, dim=1, eps=1e-12),
                F.normalize(g_pos, dim=1, eps=1e-12), indices)

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != '.npz':
            path = path.with_suffix('.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            descriptors=self.descriptors.detach().cpu().numpy(),
            descriptor_labels=self.descriptor_labels.detach().cpu().numpy(),
            features=self.features.detach().cpu().numpy(),
            feature_labels=self.feature_labels.detach().cpu().numpy(),
            prototypes=self.prototypes.detach().cpu().numpy(),
            prototype_labels=self.prototype_labels.detach().cpu().numpy(),
            gabor_vectors=self.gabor_vectors.detach().cpu().numpy(),
            dominance=self.dominance,
            gabor_pool=self.gabor_pool,
        )
        return path

    @classmethod
    def load(cls, path, device=None):
        with np.load(path) as data:
            gallery = cls(
                descriptors=torch.from_numpy(data['descriptors']),
                descriptor_labels=torch.from_numpy(data['descriptor_labels']),
                features=torch.from_numpy(data['features']),
                feature_labels=torch.from_numpy(data['feature_labels']),
                prototypes=torch.from_numpy(data['prototypes']),
                prototype_labels=torch.from_numpy(data['prototype_labels']),
                gabor_vectors=torch.from_numpy(data['gabor_vectors']),
                dominance=str(data['dominance'].item()),
                gabor_pool=int(data['gabor_pool'].item()),
            )
        return gallery.to(device) if device is not None else gallery


@torch.no_grad()
def register_contrastive_gallery(model, dataset, bank, device, batch_size=16,
                                 num_workers=0, grid=DEFAULT_GRID,
                                 dominance=DEFAULT_DOMINANCE, filter_chunk=8,
                                 gabor_pool=DEFAULT_GABOR_POOL, desc='注册对比图库'):
    """建立对比净化所需的图库：逐图描述子、干净特征和 Gabor 签名。"""
    if len(dataset) == 0:
        raise ValueError('注册数据集为空')
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    descriptors, features, gabor_vectors, labels = [], [], [], []
    with EmbeddingExtractor(model) as extractor:
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            descriptors.append(
                gabor_descriptors(images, bank, grid, dominance, filter_chunk).cpu())
            features.append(extractor(normalize_images(images)).cpu())
            gabor_vectors.append(
                gabor_pooled(images, bank, gabor_pool, filter_chunk).cpu())
            labels.append(targets)

    descriptors = F.normalize(torch.cat(descriptors).float(), dim=1, eps=1e-12)
    features = F.normalize(torch.cat(features).float(), dim=1, eps=1e-12)
    gabor_vectors = F.normalize(torch.cat(gabor_vectors).float(), dim=1, eps=1e-12)
    labels = torch.cat(labels)

    unique_labels, inverse, counts = torch.unique(
        labels, return_inverse=True, return_counts=True)
    sums = torch.zeros(unique_labels.numel(), features.shape[1])
    sums.index_add_(0, inverse, features)
    prototypes = F.normalize(sums / counts[:, None], dim=1, eps=1e-12)

    return ContrastiveGallery(
        descriptors=descriptors.to(device),
        descriptor_labels=labels.to(device),
        features=features.to(device),
        feature_labels=labels.to(device),
        prototypes=prototypes.to(device),
        prototype_labels=unique_labels.to(device),
        gabor_vectors=gabor_vectors.to(device),
        dominance=dominance,
        gabor_pool=gabor_pool,
    )


class GradEmbeddingExtractor:
    """前向模型并保留分类层输入的梯度图，供输入空间净化使用。"""

    def __init__(self, model):
        self.model = model.eval()
        self.classifier = final_classifier(model)
        self.embedding_dim = self.classifier.in_features
        self._captured = None
        self._handle = self.classifier.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        self._captured = inputs[0]

    def __call__(self, images):
        self._captured = None
        logits = self.model(images)
        if self._captured is None:
            raise RuntimeError('没有捕获到嵌入特征，请检查模型前向路径')
        return logits, self._captured

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


@dataclass
class PurificationOutput:
    """一次对比净化的结果与诊断量。"""

    corrected_images: torch.Tensor      # [N, 3, H, W]，取值 [0, 1]
    logits: torch.Tensor                # [N, C] 净化后的分类
    baseline_logits: torch.Tensor       # [N, C] 净化前的分类
    embeddings: torch.Tensor            # [N, D] 净化前深度特征
    corrected_embeddings: torch.Tensor  # [N, D] 净化后深度特征
    anchor_labels: torch.Tensor         # [N]
    anchor_scores: torch.Tensor         # [N]
    anchor_indices: torch.Tensor        # [N]
    positive_features: torch.Tensor     # [N, D]
    positive_gabor: torch.Tensor        # [N, Dv]
    cosine_before: torch.Tensor         # cos(z_adv, z+)
    cosine_after: torch.Tensor          # cos(z_corr, z+)
    cosine_negative_after: torch.Tensor # cos(z_corr, z-)
    gabor_before: torch.Tensor          # cos(g(x_adv), g+)
    gabor_after: torch.Tensor           # cos(g(x_corr), g+)
    steps_used: torch.Tensor            # [N]，最佳步编号
    active: torch.Tensor                # [N]，是否执行了净化


class ContrastivePurificationDefense:
    """注册图库 + Gabor 检索 + 输入空间对比净化。"""

    def __init__(self, model, gallery, bank, grid=DEFAULT_GRID,
                 dominance=None, filter_chunk=8, gabor_pool=None):
        if dominance is None:
            dominance = gallery.dominance or DEFAULT_DOMINANCE
        if gallery.dominance is not None and dominance != gallery.dominance:
            raise ValueError('查询方向判决与注册图库不一致')
        if gabor_pool is None:
            gabor_pool = gallery.gabor_pool
        if gabor_pool != gallery.gabor_pool:
            raise ValueError('Gabor 签名池化尺寸与注册图库不一致')
        expected = bank.num_scales * grid * grid * bank.num_orientations
        if gallery.descriptors.shape[1] != expected:
            raise ValueError(
                f'图库描述子维度 {gallery.descriptors.shape[1]} 与当前 '
                f'Gabor 配置 {expected} 不一致')
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.gallery = gallery
        self.bank = bank
        self.grid = grid
        self.dominance = dominance
        self.filter_chunk = filter_chunk
        self.gabor_pool = gabor_pool
        self.classifier = final_classifier(model)
        self.extractor = GradEmbeddingExtractor(model)

    def close(self):
        self.extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @torch.no_grad()
    def encode(self, images):
        """Gabor 检索 + 原模型前向，返回锚点和原始嵌入。"""
        device = next(self.model.parameters()).device
        images = images.to(device)
        descriptors = gabor_descriptors(
            images, self.bank, self.grid, self.dominance, self.filter_chunk)
        anchor_labels, anchor_indices, anchor_scores = self.gallery.retrieve(
            descriptors)
        logits, embeddings = self.extractor(normalize_images(images))
        return {
            'images': images,
            'logits': logits,
            'embeddings': embeddings,
            'anchor_labels': anchor_labels,
            'anchor_indices': anchor_indices,
            'anchor_scores': anchor_scores,
        }

    @staticmethod
    def _margin(logits, labels):
        target = logits.gather(1, labels[:, None]).squeeze(1)
        other = logits.masked_fill(
            F.one_hot(labels, logits.shape[1]).bool(), float('-inf')).max(dim=1).values
        return target - other

    @torch.no_grad()
    def _detect(self, images, threshold, lpf_radius):
        """CSR 式的低通一致性检测；返回 True 表示需要净化。"""
        low = apply_lowpass(images, lpf_radius)
        _, original = self.extractor(normalize_images(images))
        _, filtered = self.extractor(normalize_images(low))
        similarity = F.cosine_similarity(original, filtered, dim=1)
        return similarity < threshold

    def purify(self, images, steps=DEFAULT_STEPS,
               purify_eps=DEFAULT_PURIFY_EPS, step_size=DEFAULT_STEP_SIZE,
               lambda_neg=DEFAULT_LAMBDA_NEG, mu_gabor=DEFAULT_MU_GABOR,
               nu_prox=DEFAULT_NU_PROX, cls_weight=DEFAULT_CLS_WEIGHT,
               margin_tau=DEFAULT_MARGIN_TAU, positive_k=1,
               detect_thresh=None, lpf_radius=40.0):
        """对比净化一批图像，返回 :class:`PurificationOutput`。

        参数中的 ``purify_eps``/``step_size`` 单位是像素值（不是 1/255）；
        脚本入口会把 ``--purify-eps 4`` 转成 ``4/255``。
        """
        encoded = self.encode(images)
        x_adv = encoded['images'].detach()
        anchor_labels = encoded['anchor_labels']
        anchor_scores = encoded['anchor_scores']
        anchor_indices = encoded['anchor_indices']
        baseline_logits = encoded['logits']
        embeddings = encoded['embeddings']
        unit = F.normalize(embeddings, dim=1, eps=1e-12)

        z_pos, g_pos, _ = self.gallery.positive_anchors(
            anchor_labels, unit, k=positive_k)
        z_neg = unit.detach()

        active = torch.ones(x_adv.shape[0], dtype=torch.bool, device=x_adv.device)
        if detect_thresh is not None:
            active = self._detect(x_adv, detect_thresh, lpf_radius)
            if not bool(active.any()):
                cosine = (unit * z_pos).sum(dim=1)
                gabor = (
                    (gabor_pooled(x_adv, self.bank, self.gabor_pool,
                                  self.filter_chunk) * g_pos).sum(dim=1)
                    if mu_gabor > 0 else torch.zeros_like(anchor_scores))
                return PurificationOutput(
                    corrected_images=x_adv.detach(),
                    logits=baseline_logits.detach(),
                    baseline_logits=baseline_logits.detach(),
                    embeddings=embeddings.detach(),
                    corrected_embeddings=embeddings.detach(),
                    anchor_labels=anchor_labels.detach(),
                    anchor_scores=anchor_scores.detach(),
                    anchor_indices=anchor_indices.detach(),
                    positive_features=z_pos.detach(),
                    positive_gabor=g_pos.detach(),
                    cosine_before=cosine.detach(),
                    cosine_after=cosine.detach(),
                    cosine_negative_after=torch.ones_like(cosine),
                    gabor_before=gabor.detach(),
                    gabor_after=gabor.detach(),
                    steps_used=torch.zeros_like(anchor_scores, dtype=torch.long),
                    active=active.detach(),
                )

        x = x_adv.clone().detach().requires_grad_(True)
        best_x = x_adv.clone()
        best_score = torch.full((x_adv.shape[0],), float('-inf'), device=x_adv.device)
        best_step = torch.zeros(x_adv.shape[0], dtype=torch.long, device=x_adv.device)
        run_gabor = mu_gabor > 0
        gabor_before = (
            (gabor_pooled(x_adv, self.bank, self.gabor_pool, self.filter_chunk)
             * g_pos).sum(dim=1) if run_gabor else torch.zeros_like(anchor_scores))

        for step in range(max(1, steps)):
            logits, hidden = self.extractor(normalize_images(x))
            current = F.normalize(hidden, dim=1, eps=1e-12)
            s_pos = (current * z_pos).sum(dim=1)
            s_neg = (current * z_neg).sum(dim=1)
            if run_gabor:
                g_current = gabor_pooled(
                    x, self.bank, self.gabor_pool, self.filter_chunk)
                s_gabor = (g_current * g_pos).sum(dim=1)
            else:
                s_gabor = torch.zeros_like(s_pos)

            margin = self._margin(logits, anchor_labels)
            score = s_pos - lambda_neg * (1.0 - s_neg) + mu_gabor * s_gabor
            if cls_weight:
                score = score + cls_weight * margin
            better = score > best_score
            if bool(better.any()):
                best_x[better] = x.detach()[better]
                best_score[better] = score.detach()[better]
                best_step[better] = step

            predicted = logits.argmax(dim=1)
            if bool(((predicted == anchor_labels) & (margin >= margin_tau)).all()):
                break

            loss = (1.0 - s_pos).mean() - lambda_neg * (1.0 - s_neg).mean()
            if run_gabor:
                loss = loss + mu_gabor * (1.0 - s_gabor).mean()
            if nu_prox:
                loss = loss + nu_prox * (x - x_adv).pow(2).mean()
            if cls_weight:
                loss = loss + cls_weight * F.cross_entropy(logits, anchor_labels)
            if not loss.requires_grad:
                break
            gradient = torch.autograd.grad(loss, x)[0]
            with torch.no_grad():
                x = x - step_size * gradient.sign()
                x = torch.clamp(
                    x_adv + torch.clamp(x - x_adv, -purify_eps, purify_eps), 0.0, 1.0)
            x = x.detach().requires_grad_(True)

        # 最后一个更新后的点也参与 best-step 选择。
        with torch.no_grad():
            logits, hidden = self.extractor(normalize_images(x))
            current = F.normalize(hidden, dim=1, eps=1e-12)
            s_pos = (current * z_pos).sum(dim=1)
            s_neg = (current * z_neg).sum(dim=1)
            if run_gabor:
                g_current = gabor_pooled(
                    x, self.bank, self.gabor_pool, self.filter_chunk)
                s_gabor = (g_current * g_pos).sum(dim=1)
            else:
                s_gabor = torch.zeros_like(s_pos)
            margin = self._margin(logits, anchor_labels)
            score = s_pos - lambda_neg * (1.0 - s_neg) + mu_gabor * s_gabor
            if cls_weight:
                score = score + cls_weight * margin
            better = score > best_score
            if bool(better.any()):
                best_x[better] = x[better]
                best_score[better] = score[better]
                best_step[better] = steps

        corrected = torch.where(active[:, None, None, None], best_x, x_adv)
        with torch.no_grad():
            final_logits, final_embeddings = self.extractor(normalize_images(corrected))
            final_unit = F.normalize(final_embeddings, dim=1, eps=1e-12)
            cosine_after = (final_unit * z_pos).sum(dim=1)
            cosine_negative_after = (final_unit * z_neg).sum(dim=1)
            gabor_after = (
                (gabor_pooled(corrected, self.bank, self.gabor_pool,
                              self.filter_chunk) * g_pos).sum(dim=1)
                if run_gabor else gabor_before.clone())
        cosine_before = (unit * z_pos).sum(dim=1)

        return PurificationOutput(
            corrected_images=corrected.detach(),
            logits=final_logits.detach(),
            baseline_logits=baseline_logits.detach(),
            embeddings=embeddings.detach(),
            corrected_embeddings=final_embeddings.detach(),
            anchor_labels=anchor_labels.detach(),
            anchor_scores=anchor_scores.detach(),
            anchor_indices=anchor_indices.detach(),
            positive_features=z_pos.detach(),
            positive_gabor=g_pos.detach(),
            cosine_before=cosine_before.detach(),
            cosine_after=cosine_after.detach(),
            cosine_negative_after=cosine_negative_after.detach(),
            gabor_before=gabor_before.detach(),
            gabor_after=gabor_after.detach(),
            steps_used=best_step.detach(),
            active=active.detach(),
        )

