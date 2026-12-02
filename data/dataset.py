"""同济掌纹数据集的加载与预处理，与两个训练项目保持一致。"""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT / 'data' / 'resources'
IMAGE_SIZE = 224
IMAGES_PER_ID = 10
NUM_CLASSES = 600
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transform(training=False):
    """三通道 224×224 输入；只有训练时才随机水平翻转。"""
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations.extend([
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(operations)


class PalmprintDataset(Dataset):
    """按 (图像路径, 标签) 清单读取掌纹图像。"""

    def __init__(self, samples, transform=None):
        if not samples:
            raise ValueError('数据集为空')
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert('L')
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def make_session_dataset(session=2, root=None, training=False, limit=None):
    """按 00001–06000 的文件编号生成清单，标签为 (编号-1)//10。

    session 2 是训练脚本的验证批次，也是本项目默认的评估批次。
    root 目录下需有 Tongji/ROI/session{1,2}；limit 只取前若干张，便于快速自检。
    """
    if session not in (1, 2):
        raise ValueError('采集批次必须为 1 或 2')
    if limit is not None and limit <= 0:
        raise ValueError('limit 必须为正整数')

    directory = (Path(root).resolve() if root is not None
                 else DEFAULT_ROOT) / 'Tongji' / 'ROI' / f'session{session}'
    total = NUM_CLASSES * IMAGES_PER_ID
    if limit is not None:
        total = min(total, limit)

    samples = []
    for i in range(1, total + 1):
        path = directory / f'{i:05d}.bmp'
        if not path.is_file():
            raise FileNotFoundError(f'{directory} 缺少 {path.name}，请检查数据目录')
        samples.append((path, (i - 1) // IMAGES_PER_ID))
    return PalmprintDataset(samples, get_image_transform(training))
