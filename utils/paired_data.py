"""按同济编号验证配对，读取图像并沿用训练尺寸及灰度约定。"""

import json
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from data.dataset import IMAGE_SIZE, IMAGES_PER_ID, NUM_CLASSES, get_image_transform

RESIZE = get_image_transform().transforms[0]


def index_images(directory, suffix):
    """以数值编号索引目录中的候选文件，保留重复项和无效名称。"""
    index = defaultdict(list)
    for p in sorted(directory.rglob('*' + suffix)):
        key = int(p.stem) if p.stem.isascii() and p.stem.isdecimal() else p.stem
        index[key].append(p)
    return index


def pair_manifest(clean_dir, adv_root, config):
    """按编号和来源元数据核对完整目录，返回配对报告及各条件路径表。"""
    clean = index_images(clean_dir, '.bmp')
    expected = set(range(1, NUM_CLASSES * IMAGES_PER_ID + 1))
    records, groups = [], {}
    for attack in config['attacks']:
        for eps in config['eps']:
            directory = (
                adv_root
                / attack
                / config['model']
                / f'eps{eps}'
                / f'session{config["session"]}'
            )
            adv = index_images(directory, '.png')
            info_path = directory / 'run_info.json'
            info = (
                json.loads(info_path.read_text(encoding='utf-8-sig'))
                if info_path.exists()
                else {}
            )
            meta_ok = (
                info.get('attack') == attack
                and info.get('model') == config['model']
                and info.get('session') == clean_dir.name
                and np.isclose(info.get('params', {}).get('epsilon', -1), eps / 255)
            )
            pairs = {}
            for key in sorted(expected | clean.keys() | adv.keys(), key=str):
                left, right = clean.get(key, []), adv.get(key, [])
                errors = []
                if key not in expected:
                    errors.append('无效编号')
                for name, paths in [('干净', left), ('对抗', right)]:
                    if len(paths) != 1:
                        errors.append(name + ('缺失' if not paths else '重复'))
                if not meta_ok:
                    errors.append('来源元数据不一致或缺失')
                if not errors:
                    pairs[key] = (left[0], right[0])
                records.append(
                    dict(
                        attack=attack,
                        eps=eps,
                        sample_id=key,
                        status='、'.join(errors) or '已配对',
                        clean_path='|'.join(map(str, left)),
                        adv_path='|'.join(map(str, right)),
                    )
                )
            groups[attack, eps] = pairs
    return records, groups


def read_pixels(path, clean):
    """读取单张图；干净图沿用训练缩放，对抗图验证尺寸后直接转张量。"""
    try:
        with Image.open(path) as img:
            if img.size != ((128, 128) if clean else (IMAGE_SIZE, IMAGE_SIZE)):
                raise ValueError(f'尺寸异常 {img.size}')
            img = img.convert('L')
            return to_tensor(RESIZE(img) if clean else img)
    except (ValueError, OSError) as error:
        raise ValueError(f'读取图像失败 {path}：{error}') from error


def identity(key):
    """根据项目的每身份图像数将文件编号转换为标签。"""
    return (key - 1) // IMAGES_PER_ID


def noise_batch(clean, ids, seed, eps):
    """按编号和种子生成可跨批次复现的连续均匀噪声对照。"""
    values = [
        np.random.default_rng(np.random.SeedSequence([seed, i, eps]))
        .uniform(-eps / 255, eps / 255, tuple(clean.shape[1:]))
        .astype('float32')
        for i in ids
    ]
    return (clean + torch.as_tensor(np.stack(values), device=clean.device)).clamp(0, 1)
