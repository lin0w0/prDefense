"""把已登记模型的内部层转换为有序特征字典。"""

from dataclasses import dataclass

from torch import Tensor
from torchvision.models.feature_extraction import create_feature_extractor

from utils.features import normalize_images

STAGES = {
    'resnet18': [
        ('conv1', 'conv1', 'map'),
        ('layer1', 'layer1', 'map'),
        ('layer2', 'layer2', 'map'),
        ('layer3', 'layer3', 'map'),
        ('layer4', 'layer4', 'map'),
        ('avgpool', 'avgpool', 'embedding'),
        ('fc', 'logits', 'logits'),
    ],
}


@dataclass
class Feature:
    """保存特征张量、语义类型、非批量维度和层级顺序；名称为字典键。"""

    tensor: Tensor
    kind: str
    shape: tuple
    order: int


class StageAdapter:
    """给定已加载的模型与架构名，建立一次前向的多层提取器。"""

    def __init__(self, model, architecture):
        """从架构登记表查找节点并构建评估图。"""
        if architecture not in STAGES:
            raise ValueError(f'该架构尚未登记特征节点：{architecture}')
        self.stages = STAGES[architecture]
        self.extract = create_feature_extractor(
            model.eval(), return_nodes={node: name for node, name, _ in self.stages}
        ).eval()

    def __call__(self, pixels):
        """将未归一化的批量像素转换为有序特征字典。"""
        values = self.extract(normalize_images(pixels))
        return {
            name: Feature(values[name], kind, tuple(values[name].shape[1:]), order)
            for order, (_, name, kind) in enumerate(self.stages)
        }
