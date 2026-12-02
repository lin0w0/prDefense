"""逐样本的张量距离、分类与相似性指标。"""

import torch
import torch.nn.functional as F


def mean_pixels(x):
    """对批量张量的所有非批次维取均值，返回逐样本向量。"""
    return x.flatten(1).float().mean(1)


def vector_metrics(clean, other):
    """展平两个批量特征并返回逐样本距离、余弦与变化率。"""
    a, b = clean.flatten(1), other.flatten(1)
    diff = b - a
    l2 = diff.norm(dim=1)
    mae = mean_pixels(diff.abs())
    return dict(
        l2=l2,
        rel_l2=l2 / (a.norm(dim=1) + 1e-12),
        cosine=F.cosine_similarity(a, b).clamp(-1, 1),
        mae=mae,
        change=mae / (mean_pixels(a.abs()) + 1e-12),
    )


def distribution(values, bins):
    """统计每张图的整数编码，返回归一化直方图。"""
    codes = values.flatten(1).long()
    offsets = torch.arange(len(codes), device=codes.device)[:, None] * bins
    counts = torch.bincount((codes + offsets).flatten(), minlength=len(codes) * bins)
    return counts.reshape(-1, bins) / codes.shape[1]


def predictions(logits, labels):
    """从分类分数与真实标签计算逐样本准确性、置信度及间隔。"""
    prob = logits.softmax(1)
    idx = labels[:, None]
    true = logits.gather(1, idx).squeeze(1)
    best = logits.argmax(1)
    other = logits.scatter(1, idx, -torch.inf).amax(1)
    return dict(
        pred=best,
        correct=best.eq(labels),
        top5=logits.topk(min(5, logits.shape[1])).indices.eq(idx).any(1),
        confidence=prob.amax(1),
        true_prob=prob.gather(1, idx).squeeze(1),
        true_logit=true,
        margin=true - other,
    )
