"""比较两个统一特征字典，不访问网络或具体节点。"""

from utils.paired_metrics import predictions, vector_metrics


def compare_stages(clean, other, labels):
    """从同构特征字典与身份标签返回逐样本特征和分类指标。"""
    result = {}
    for name, feature in clean.items():
        a, b = feature.tensor, other[name].tensor
        views = {name: (a, b)}
        if feature.kind == 'map':
            views[name + '_gap'] = (a.mean((-2, -1)), b.mean((-2, -1)))
        for prefix, pair in views.items():
            for key, value in vector_metrics(*pair).items():
                result[f'f_{prefix}_{key}'] = value
        if feature.kind == 'logits':
            x, y = predictions(a, labels), predictions(b, labels)
            for key in x:
                result['clean_' + key] = x[key]
                result['adv_' + key] = y[key]
            result.update(
                margin_delta=y['margin'] - x['margin'],
                true_prob_delta=y['true_prob'] - x['true_prob'],
                flipped=x['pred'] != y['pred'],
                success=x['correct'] & ~y['correct'],
            )
    return result
