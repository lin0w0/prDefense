"""分析已有对抗样本与干净掌纹的成对差异。"""

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
import torchvision
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from data.dataset import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from evaluations.paired_features import compare_stages
from evaluations.paired_images import compare_images, describe
from evaluations.paired_report import write_report
from models.manager import load_config, load_pretrained, resolve_path, select_device
from models.stage_adapter import Feature, StageAdapter
from utils.features import normalize_images
from utils.paired_data import RESIZE, identity, noise_batch, pair_manifest, read_pixels
from utils.paired_plots import plots, sample_plot
from utils.paired_results import save_info, save_table, summarize


def configuration():
    """合并项目根目录下的 YAML 和命令行覆盖项，返回配置字典。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/paired_analysis.yaml')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--attack', dest='attacks', nargs='+')
    parser.add_argument('--eps', type=int, nargs='+')
    parser.add_argument('--device')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--noise', action=argparse.BooleanOptionalAction, default=None)
    args = vars(parser.parse_args())
    cfg = yaml.safe_load(resolve_path(args.pop('config')).read_text(encoding='utf-8'))
    cfg.update({k: v for k, v in args.items() if v is not None})
    if min(cfg.get('limit', 1), cfg['batch_size'], *cfg['eps']) < 1:
        raise ValueError('样本数量、批量和预算必须为正数')
    return cfg


def self_check(adapter, model, x):
    """以真实输入和模拟特征验证归一化、字典比较与自比较误差。"""
    y = torch.zeros(len(x), dtype=torch.long, device=x.device)
    feat = adapter(x)
    logits = next(f.tensor for f in feat.values() if f.kind == 'logits')
    torch.testing.assert_close(logits, model(normalize_images(x)))
    fake = {'模拟特征': Feature(x, 'map', tuple(x.shape[1:]), 0)}
    for features in (fake, feat):
        for key, value in compare_stages(features, features, y).items():
            if key.endswith(('rel_l2', '_mae', '_change')):
                assert value.abs().max() == 0, key
    desc = describe(x)
    metrics, _, _ = compare_images(desc, desc, 1 / 255)
    assert metrics['linf'].max() == 0
    torch.testing.assert_close(
        metrics['ssim'], torch.ones_like(metrics['ssim']), atol=1e-4, rtol=0
    )
    return {k: dict(kind=f.kind, shape=f.shape, order=f.order) for k, f in feat.items()}


@torch.inference_mode()
def main():
    """执行配置中的所有条件，写入独立目录并生成分组统计与图表。"""
    cfg = configuration()
    registry = load_config(resolve_path(cfg['registry']))
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    device = select_device(cfg['device'])
    stamp = datetime.now().astimezone()
    out = resolve_path(cfg['output']) / stamp.strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(f'结果目录 {out}', flush=True)
    clean_dir = (
        resolve_path(cfg.get('data_root', registry['evaluation']['data_root']))
        / 'Tongji'
        / 'ROI'
        / f'session{cfg["session"]}'
    )
    adv_root = resolve_path(cfg.get('adv_root', registry['attacks']['output_dir']))
    records, groups = pair_manifest(clean_dir, adv_root, cfg)
    audit = pd.DataFrame(records)
    save_table(audit, out / 'pairing_report.csv')
    if audit.empty or not audit.status.eq('已配对').all():
        raise ValueError(f'配对未通过，请查看 {out}/pairing_report.csv')
    first = next(iter(groups.values()))
    ids = sorted(first)
    if cfg.get('limit'):
        ids = sorted(
            np.random.default_rng(cfg['seed'])
            .choice(ids, min(len(ids), cfg['limit']), replace=False)
            .tolist()
        )
    conditions = list(groups)
    if cfg['noise']:
        conditions.extend(('noise', eps) for eps in cfg['eps'])
    model, meta = load_pretrained(cfg['model'], device, config=registry)
    adapter = StageAdapter(model, meta['architecture'])
    sample = read_pixels(first[ids[0]][0], True)[None].to(device)
    stages = self_check(adapter, model, sample)
    info = dict(
        config=cfg,
        model=meta,
        stages=stages,
        time=stamp.isoformat(),
        device=str(device),
        hardware=torch.cuda.get_device_name(device)
        if device.type == 'cuda'
        else platform.processor(),
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        pillow=PIL.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        samples_per_condition=len(ids),
        clean_dir=clean_dir,
        adv_root=adv_root,
        resize=str(RESIZE),
        size=IMAGE_SIZE,
        normalize=dict(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        seed=cfg['seed'],
        preprocessing='干净 BMP 转 L 后缩放；PNG 直接转 L，均在张量归一化前比较；推理时复制为三通道。',
        quantization='PNG 是生成器四舍五入到 8 位后的结果；均匀噪声保留连续值。',
        frequency='正交二维 FFT，含直流；半径除以半短边，低于 1/3、1/3 至 2/3、其余。零能量的占比未定义。',
        texture='Sobel /8，双侧梯度幅值大于 1/255 比方向；反射边界；结构张量与方差使用 11×11 高斯 σ=1.5；局部熵 7×7、16 等宽箱；LBP 为八邻域大于等于中心。',
        sources={
            f'{a}_{e}': json.loads(
                (next(iter(p.values()))[1].parent / 'run_info.json').read_text(
                    encoding='utf-8-sig'
                )
            )
            for (a, e), p in groups.items()
        },
    )
    save_info(info, out / 'run_info.json')
    frames, radials, maps, valid_counts = [], {}, {}, {}
    for start in range(0, len(ids), cfg['batch_size']):
        batch = ids[start : start + cfg['batch_size']]
        x = torch.stack([read_pixels(first[i][0], True) for i in batch]).to(device)
        labels = torch.tensor([identity(i) for i in batch], device=device)
        a, fx = describe(x), adapter(x)
        for attack, eps in conditions:
            key = (attack, eps)
            if attack == 'noise':
                y = noise_batch(x, batch, cfg['seed'], eps)
            else:
                y = torch.stack(
                    [read_pixels(groups[key][i][1], False) for i in batch]
                ).to(device)
            b = describe(y)
            metrics, radial, energy = compare_images(a, b, eps / 255, max(cfg['eps']))
            metrics.update(compare_stages(fx, adapter(y), labels))
            matrix = (
                torch.stack([v.double() for v in metrics.values()], 1).cpu().numpy()
            )
            frame = pd.DataFrame(matrix, columns=list(metrics))
            for col, val in [
                ('label', labels.tolist()),
                ('sample_id', batch),
                ('eps', eps),
                ('attack', attack),
                ('model', cfg['model']),
            ]:
                frame.insert(0, col, val)
            frames.append(frame)
            total = energy.sum((-2, -1), keepdim=True)
            norm = (energy / total).nan_to_num().sum(0)[0].double()
            maps[key] = maps.get(key, 0) + norm
            radials[key] = radials.get(key, 0) + radial.nansum(0).double()
            valid_counts[key] = valid_counts.get(key, 0) + int((total > 0).sum())
            if start == 0:
                sample_plot(
                    a,
                    b,
                    energy,
                    f'{attack} ε={eps}/255，编号 {batch[0]:05d}',
                    out / f'sample_{attack}_{eps}.png',
                    eps,
                )
        if start % (cfg['batch_size'] * 20) == 0:
            print(f'已完成每组 {start + len(batch)}/{len(ids)} 张', flush=True)
    frame = pd.concat(frames, ignore_index=True)
    save_table(frame, out / 'sample_level_results.csv')
    radial_rows = []
    for (attack, eps), curve in radials.items():
        count = valid_counts[attack, eps]
        for i, share in enumerate((curve / max(count, 1)).tolist()):
            radial_rows.append(
                dict(
                    attack=attack,
                    eps=eps,
                    radius=(i + 0.5) * 2**0.5 / 32,
                    share=share if count else np.nan,
                    n=count,
                )
            )
    radial = pd.DataFrame(radial_rows)
    save_table(radial, out / 'radial.csv')
    maps = {k: v.cpu().numpy() / max(valid_counts[k], 1) for k, v in maps.items()}
    np.savez_compressed(
        out / 'mean_energy_spectra.npz', **{f'{a}_{e}': v for (a, e), v in maps.items()}
    )
    summary, layers, corr = summarize(frame, out)
    plots(frame, layers, corr, radial, maps, out)
    write_report(frame, corr, info, out)
    print(
        summary[
            [
                'attack',
                'eps',
                'n',
                'clean_correct_mean',
                'adv_correct_mean',
                'asr',
                'over_budget_mean',
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == '__main__':
    main()
