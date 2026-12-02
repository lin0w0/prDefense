"""ResNet18 最后两个残差块的中间响应与无参数降采样对照。"""

import torch.nn.functional as F
from torchvision.models.feature_extraction import create_feature_extractor

from utils.features import normalize_images


class Stage4Probe:
    """提取真实节点，并在同一个末级输入上构造两个7×7参照。"""

    def __init__(self, model):
        """核对捷径的采样方式，登记两个块的输出节点。"""
        conv = model.layer4[0].downsample[0]
        if (conv.kernel_size, conv.stride, conv.padding) != ((1, 1), (2, 2), (0, 0)):
            raise ValueError('当前捷径与预定偶数格采样不一致')
        self.shortcut = model.layer4[0].downsample
        self.graph = create_feature_extractor(
            model.eval(),
            return_nodes={
                'layer3': 'input',
                'layer4.0.downsample': 'shortcut',
                'layer4.0': 'block0',
                'layer4.1': 'block1',
            },
        ).eval()

    def __call__(self, pixels):
        """返回真实网络的四个节点及从 layer3 构造的两个只读对照。"""
        out = self.graph(normalize_images(pixels))
        x = out['input']
        return dict(
            input=x,
            stride=x[..., ::2, ::2],
            pool=F.avg_pool2d(x, 2, 2),
            shortcut=out['shortcut'],
            block0=out['block0'],
            block1=out['block1'],
        )
