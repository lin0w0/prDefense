"""身份条件子空间矫正（Anchor-Conditional Subspace Correction, ACSC）。

与 ``identity_anchor`` 的原型修正不同，这里不把特征拉向类原型或某个图库
样本，而是：

1. 用 Gabor 检索得到锚点身份 ``c*``；
2. 取 ``c*`` 的干净特征均值 ``μ``、局部 PCA 子空间 ``U`` 和干净残差范数
   分位数 ``ρ``；
3. 把查询特征 ``z`` 投影到该子空间，得到 ``z_parallel`` 和残差 ``r``；
4. 只把残差收缩到干净残差的量级：
   ``z_corr = z_parallel + min(1, ρ/||r||) * r``；
5. 门控决定是否修正以及修正强度；最终标签仍由原模型对 ``z_corr`` 的
   argmax 给出，Gabor 标签不会被复制到输出。

锚点只负责“选哪个干净子空间”，不负责“输出哪个身份”。
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from defense.contrastive_purification import ContrastiveGallery
from defense.features import EmbeddingExtractor, final_classifier
from defense.identity_anchor import DEFAULT_DOMINANCE, DEFAULT_GRID, gabor_descriptors
from defense.lowpass import apply_lowpass
from utils.features import normalize_images


@dataclass
class SubspaceStats:
    """每个身份的干净特征均值、PCA 基和残差范数目标。"""

    means: torch.Tensor          # [C, D]
    bases: list                  # list of [r, D]；秩可能因身份样本数不同
    residual_norms: torch.Tensor  # [C]，干净残差范数的分位数
    labels: torch.Tensor         # [C]，升序

    def to(self, device):
        return SubspaceStats(
            means=self.means.to(device),
            bases=[basis.to(device) for basis in self.bases],
            residual_norms=self.residual_norms.to(device),
            labels=self.labels.to(device),
        )

    def index(self, label):
        position = int(torch.searchsorted(self.labels, label).item())
        if position >= self.labels.numel() or int(self.labels[position]) != int(label):
            return None
        return position


def build_subspace_stats(gallery: ContrastiveGallery, rank=8, quantile=0.95):
    """从逐图干净特征构建每个身份的局部 PCA 子空间统计。"""
    features = gallery.features.detach().cpu().float()
    labels = gallery.feature_labels.detach().cpu()
    unique = torch.unique(labels).sort().values
    means, bases, residual_norms = [], [], []
    for label in unique:
        index = (labels == label).nonzero(as_tuple=True)[0]
        matrix = features[index]                       # [n, D]
        # 以单位原型为中心：分类头的类中心更接近归一化均值，而不是原始均值。
        mean = F.normalize(matrix.mean(dim=0), dim=0)
        centered = matrix - mean
        count = matrix.shape[0]
        if count > 1:
            rank_here = min(rank, count - 1)
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            basis = vh[:rank_here]
            residual = centered - (centered @ basis.T) @ basis
        else:
            basis = torch.empty(0, matrix.shape[1])
            residual = centered
        norms = residual.norm(dim=1)
        target = torch.quantile(norms, quantile) if norms.numel() else torch.tensor(0.0)
        means.append(mean)
        bases.append(basis)
        residual_norms.append(target)
    return SubspaceStats(
        means=torch.stack(means),
        bases=bases,
        residual_norms=torch.stack(residual_norms),
        labels=unique,
    )


@dataclass
class SubspaceOutput:
    baseline_logits: torch.Tensor
    corrected_logits: torch.Tensor
    embeddings: torch.Tensor
    corrected_embeddings: torch.Tensor
    anchor_labels: torch.Tensor
    anchor_scores: torch.Tensor
    anchor_margin: torch.Tensor
    topk_vote: torch.Tensor
    scale_vote: torch.Tensor
    corruption: torch.Tensor
    model_margin: torch.Tensor
    gate: torch.Tensor
    alpha: torch.Tensor
    residual_before: torch.Tensor
    residual_after: torch.Tensor


class SubspaceCorrectionDefense:
    """Gabor 检索 + 身份条件子空间残差收缩 + 门控。"""

    def __init__(self, model, gallery: ContrastiveGallery, stats: SubspaceStats,
                 bank, grid=DEFAULT_GRID, dominance=None, filter_chunk=8,
                 topk=10, lpf_radius=40.0):
        if dominance is None:
            dominance = gallery.dominance or DEFAULT_DOMINANCE
        if gallery.dominance is not None and dominance != gallery.dominance:
            raise ValueError('查询方向判决与注册图库不一致')
        expected = bank.num_scales * grid * grid * bank.num_orientations
        if gallery.descriptors.shape[1] != expected:
            raise ValueError(
                f'图库描述子维度 {gallery.descriptors.shape[1]} 与当前 '
                f'Gabor 配置 {expected} 不一致')
        self.model = model.eval()
        self.gallery = gallery
        self.stats = stats
        self.bank = bank
        self.grid = grid
        self.dominance = dominance
        self.filter_chunk = filter_chunk
        self.topk = topk
        self.lpf_radius = lpf_radius
        self.classifier = final_classifier(model)
        self.extractor = EmbeddingExtractor(model)

    def close(self):
        self.extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @torch.no_grad()
    def encode(self, images):
        """检索、模型前向、低通一致性和可靠性信号。"""
        device = next(self.model.parameters()).device
        images = images.to(device)
        descriptors = gabor_descriptors(
            images, self.bank, self.grid, self.dominance, self.filter_chunk)

        similarity = descriptors @ self.gallery.descriptors.T       # [N, Ng]
        k = min(self.topk, similarity.shape[1])
        topk = similarity.topk(k, dim=1)
        labels = self.gallery.descriptor_labels[topk.indices]       # [N, k]
        anchor_labels = labels[:, 0]
        anchor_scores = topk.values[:, 0]
        anchor_margin = (
            topk.values[:, 0] - topk.values[:, 1]
            if k > 1 else torch.zeros_like(anchor_scores))
        topk_vote = (labels == anchor_labels[:, None]).float().mean(dim=1)

        num_scales = self.bank.num_scales
        gallery_scales = self.gallery.descriptors.reshape(
            self.gallery.descriptors.shape[0], num_scales, -1)
        query_scales = descriptors.reshape(descriptors.shape[0], num_scales, -1)
        scale_matches = []
        for scale in range(num_scales):
            scores = query_scales[:, scale] @ gallery_scales[:, scale].T
            best = scores.argmax(dim=1)
            scale_matches.append(self.gallery.descriptor_labels[best])
        scale_vote = (
            torch.stack(scale_matches, dim=1) == anchor_labels[:, None]
        ).float().mean(dim=1)

        logits, embeddings = self.extractor.logits_and_embeddings(
            normalize_images(images))
        low = apply_lowpass(images, self.lpf_radius)
        _, low_embeddings = self.extractor.logits_and_embeddings(
            normalize_images(low))
        similarity_lpf = F.cosine_similarity(embeddings, low_embeddings, dim=1)
        corruption = 1.0 - similarity_lpf

        top2 = logits.topk(min(2, logits.shape[1]), dim=1).values
        model_margin = (
            top2[:, 0] - top2[:, 1] if top2.shape[1] > 1
            else torch.zeros_like(top2[:, 0]))
        return {
            'images': images,
            'descriptors': descriptors,
            'logits': logits,
            'embeddings': embeddings,
            'anchor_labels': anchor_labels,
            'anchor_scores': anchor_scores,
            'anchor_margin': anchor_margin,
            'topk_vote': topk_vote,
            'scale_vote': scale_vote,
            'corruption': corruption,
            'model_margin': model_margin,
        }

    @torch.no_grad()
    def correct(self, images, margin_thresh, vote_thresh, scale_vote_thresh,
                corruption_thresh, alpha_max=0.75):
        """门控 + 子空间残差收缩；最终标签来自原模型 argmax。"""
        encoded = self.encode(images)
        anchor_labels = encoded['anchor_labels']
        embeddings = encoded['embeddings']
        reliable = (
            (encoded['anchor_margin'] >= margin_thresh)
            & (encoded['topk_vote'] >= vote_thresh)
            & (encoded['scale_vote'] >= scale_vote_thresh)
        )
        adversarial = encoded['corruption'] >= corruption_thresh
        gate = reliable & adversarial
        alpha = gate.float() * alpha_max

        corrected = embeddings.clone()
        residual_before = torch.zeros(embeddings.shape[0], device=embeddings.device)
        residual_after = torch.zeros_like(residual_before)
        for index in range(embeddings.shape[0]):
            if not bool(gate[index]):
                continue
            position = self.stats.index(anchor_labels[index])
            if position is None:
                alpha[index] = 0.0
                continue
            mean = self.stats.means[position]
            basis = self.stats.bases[position]
            target = self.stats.residual_norms[position]
            feature = embeddings[index]
            norm = feature.norm().clamp_min(1e-12)
            unit = feature / norm
            centered = unit - mean
            if basis.numel():
                parallel = mean + (centered @ basis.T) @ basis
            else:
                parallel = mean
            residual = unit - parallel
            residual_norm = residual.norm()
            residual_before[index] = residual_norm
            gamma = torch.clamp(target / residual_norm.clamp_min(1e-12),
                                max=1.0)
            shrunk = parallel + gamma * residual
            mixed = (1.0 - alpha[index]) * unit + alpha[index] * shrunk
            mixed = mixed / mixed.norm().clamp_min(1e-12)
            corrected[index] = mixed * norm
            residual_after[index] = (mixed - parallel).norm()

        corrected_logits = self.classifier(corrected)
        return SubspaceOutput(
            baseline_logits=encoded['logits'].detach(),
            corrected_logits=corrected_logits.detach(),
            embeddings=embeddings.detach(),
            corrected_embeddings=corrected.detach(),
            anchor_labels=anchor_labels.detach(),
            anchor_scores=encoded['anchor_scores'].detach(),
            anchor_margin=encoded['anchor_margin'].detach(),
            topk_vote=encoded['topk_vote'].detach(),
            scale_vote=encoded['scale_vote'].detach(),
            corruption=encoded['corruption'].detach(),
            model_margin=encoded['model_margin'].detach(),
            gate=gate.detach(),
            alpha=alpha.detach(),
            residual_before=residual_before.detach(),
            residual_after=residual_after.detach(),
        )


@torch.no_grad()
def calibrate_thresholds(defense, dataset, device, batch_size=32, num_workers=0,
                         margin_quantile=0.05, corruption_quantile=0.99,
                         vote_thresh=0.8, scale_vote_thresh=0.8):
    """只用干净查询校准锚点 margin 和扰动阈值。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    margins, corruptions = [], []
    for images, _ in tqdm(loader, desc='门控校准', leave=False):
        encoded = defense.encode(images.to(device))
        margins.append(encoded['anchor_margin'].cpu())
        corruptions.append(encoded['corruption'].cpu())
    margins = torch.cat(margins)
    corruptions = torch.cat(corruptions)
    return {
        'margin_thresh': float(torch.quantile(margins, margin_quantile).item()),
        'vote_thresh': float(vote_thresh),
        'scale_vote_thresh': float(scale_vote_thresh),
        'corruption_thresh': float(torch.quantile(
            corruptions, corruption_quantile).item()),
    }
