"""评估 Gabor 身份锚点对比净化（GIACP）。

在项目根目录运行：

    python scripts/evaluate_contrastive_purification.py
    python scripts/evaluate_contrastive_purification.py --model resnet18 --attack cw --epsilon 4
    python scripts/evaluate_contrastive_purification.py --limit 600 --balance-classes
    python scripts/evaluate_contrastive_purification.py --steps 3 --mu-gabor 0.1
    python scripts/evaluate_contrastive_purification.py --per-image

方法（详见 ``defense/contrastive_purification.py``）：

1. 用 session1 干净图注册：逐图 Gabor 描述子、干净深度特征、池化 Gabor 签名；
2. 对查询图做 Gabor 检索得到锚点身份 c*，取 c* 的干净图库中离查询最近的
   深度特征作为正锚点 z+，查询自身特征作为负锚点 z-；
3. 在输入空间做 PGD，最大化 cos(f(x), z+) 并压低 cos(f(x), z-)，同时约束
   Gabor 签名一致和输入邻近；
4. 把矫正后的图像送回原模型分类，而不是在特征层强制路由。

输出（默认 ``results/contrastive_purification/``）：

    session<批次>_<时间>_results.csv   一行一个「模型 × 条件」
    session<批次>_<时间>_table.csv     按条件汇总的宽表
    session<批次>_<时间>_per_image.csv 逐图明细（--per-image）
    session<批次>_<时间>_run_info.json 参数、图库与方法定义
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data.dataset import IMAGE_SIZE, IMAGES_PER_ID  # noqa: E402
from defense.contrastive_purification import (  # noqa: E402
    DEFAULT_CLS_WEIGHT, DEFAULT_GABOR_POOL, DEFAULT_LAMBDA_NEG, DEFAULT_MARGIN_TAU,
    DEFAULT_MU_GABOR, DEFAULT_NU_PROX, DEFAULT_PURIFY_EPS, DEFAULT_STEP_SIZE,
    DEFAULT_STEPS, ContrastiveGallery, ContrastivePurificationDefense,
    register_contrastive_gallery,
)
from defense.gabor import DEFAULT_ORIENTATIONS, DEFAULT_WAVELENGTHS  # noqa: E402
from defense.identity_anchor import (  # noqa: E402
    ANCHOR_RULES, DEFAULT_DOMINANCE, DEFAULT_GRID, build_gabor_bank,
)
from defense.features import EmbeddingExtractor  # noqa: E402
from evaluations.metrics import summarize  # noqa: E402
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, load_pretrained, resolve_path, select_device,
)
from utils.attack_runs import (  # noqa: E402
    find_attack_runs, make_adv_dataset, make_pixel_dataset, run_label,
)
from utils.features import normalize_images  # noqa: E402

DEFAULT_ATTACKS = ('pgd', 'bim', 'cw', 'cw-l2', 'apgd')


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append',
                        help='模型名称，可重复；默认评估配置中的全部模型')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='模型登记与数据集配置文件')
    parser.add_argument('--session', type=int, default=None,
                        help='查询采集批次，默认读取配置（2）')
    parser.add_argument('--gallery-session', type=int, default=1,
                        help='注册采集批次，默认 1（训练批次）')
    parser.add_argument('--data-root', type=Path, help='包含 Tongji/ROI 的数据根目录')
    parser.add_argument('--adv-root', type=Path,
                        help='对抗样本根目录，默认读取 attacks.output_dir')
    parser.add_argument('--attack', action='append', choices=DEFAULT_ATTACKS,
                        help='要评估的攻击，可重复；默认全部')
    parser.add_argument('--epsilon', type=float,
                        help='只保留某个 epsN 预算，单位 1/255；默认全部预算')
    parser.add_argument('--limit', type=int, help='查询集只取 N 张，便于快速自检')
    parser.add_argument('--balance-classes', action='store_true',
                        help='配合 --limit 按类别均匀抽样')
    parser.add_argument('--gallery-limit', type=int,
                        help='注册集只取 N 张；正式实验不要设置')
    parser.add_argument('--gallery-balance-classes', action='store_true',
                        help='配合 --gallery-limit 按类别均匀抽样')
    parser.add_argument('--no-clean', action='store_true', help='不评估干净查询集')
    parser.add_argument('--no-attacks', action='store_true', help='不评估对抗样本')
    parser.add_argument('--gallery-cache', type=Path,
                        help='图库缓存目录；存在 gallery_<模型>.npz 时直接读取')

    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS,
                        help='输入空间 PGD 步数，默认 5')
    parser.add_argument('--purify-eps', type=float, default=DEFAULT_PURIFY_EPS * 255,
                        help='净化预算，单位 1/255，默认 4')
    parser.add_argument('--step-size', type=float, default=DEFAULT_STEP_SIZE * 255,
                        help='每步符号梯度步长，单位 1/255，默认 1')
    parser.add_argument('--lambda-neg', type=float, default=DEFAULT_LAMBDA_NEG,
                        help='负锚点排斥权重，默认 0.5')
    parser.add_argument('--mu-gabor', type=float, default=DEFAULT_MU_GABOR,
                        help='Gabor 一致性权重，默认 0.1；0 表示关闭')
    parser.add_argument('--nu-prox', type=float, default=DEFAULT_NU_PROX,
                        help='输入邻近 L2 正则权重，默认 0')
    parser.add_argument('--cls-weight', type=float, default=DEFAULT_CLS_WEIGHT,
                        help='锚点分类交叉熵权重，默认 0')
    parser.add_argument('--margin-tau', type=float, default=DEFAULT_MARGIN_TAU,
                        help='锚点类 early-stop 的 logit margin，默认 1.0')
    parser.add_argument('--positive-k', type=int, default=1,
                        help='正锚点取锚点身份中最近的 k 张干净图，默认 1')
    parser.add_argument('--detect-thresh', type=float,
                        help='低通一致性检测阈值；缺省不做检测，所有样本都净化')
    parser.add_argument('--lpf-radius', type=float, default=40.0,
                        help='检测用高斯低通半径，默认 40')

    parser.add_argument('--gabor-wavelengths', type=float, nargs='+',
                        default=list(DEFAULT_WAVELENGTHS),
                        help='Gabor 波长 λ，默认 4/6/8/12/16/24')
    parser.add_argument('--gabor-orientations', type=int,
                        default=DEFAULT_ORIENTATIONS, help='Gabor 方向数，默认 6')
    parser.add_argument('--gabor-grid', type=int, default=DEFAULT_GRID,
                        help='方向直方图分块数，默认 4')
    parser.add_argument('--gabor-dominance', default=DEFAULT_DOMINANCE,
                        choices=ANCHOR_RULES, help='默认 real_min 取实部最小')
    parser.add_argument('--gabor-sigma-ratio', type=float, default=0.56,
                        help='Gabor 包络标准差 / λ，默认 0.56')
    parser.add_argument('--gabor-gamma', type=float, default=0.5,
                        help='Gabor 包络长宽比，默认 0.5')
    parser.add_argument('--gabor-pad-ratio', type=float, default=3.0,
                        help='Gabor 反射填充宽度 = pad_ratio × 最大包络标准差')
    parser.add_argument('--gabor-pool', type=int, default=DEFAULT_GABOR_POOL,
                        help='Gabor 签名的池化网格，默认 4')
    parser.add_argument('--filter-chunk', type=int, default=8,
                        help='一次逆变换的 Gabor 滤波器数量，默认 8（与原方法一致）')
    parser.add_argument('--gallery-batch-size', type=int, default=16,
                        help='注册图库时的批量，默认 16')

    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='净化推理批量，默认 16')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 工作进程数')
    parser.add_argument('--per-image', action='store_true', help='另存逐图明细')
    parser.add_argument('--save-images', type=Path,
                        help='把矫正后的图像另存到该目录')
    parser.add_argument('--output', type=Path, help='结果输出目录')
    parser.add_argument('--no-save', action='store_true', help='只打印结果，不写文件')
    return parser.parse_args()


def conditions_for(model, attacks, adv_root, session, epsilon, include_clean):
    """列出单个模型的干净/对抗条件。"""
    conditions = []
    if include_clean:
        conditions.append({
            'attack': 'clean', 'run': 'clean', 'label': '干净样本',
            'source': 'clean', 'session_dir': None,
        })
    for attack in attacks:
        for run_dir, session_dir in find_attack_runs(
                adv_root, model, attack, session, epsilon):
            conditions.append({
                'attack': attack, 'run': run_dir.name,
                'label': run_label(attack, run_dir, session_dir),
                'source': 'adversarial', 'session_dir': session_dir,
            })
    return conditions


@torch.no_grad()
def collect_clean_features(model, dataset, device, batch_size, num_workers):
    """提取查询干净集的深度特征，作为评测用的 oracle 干净参考。"""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    features, names = [], []
    with EmbeddingExtractor(model) as extractor:
        for images, _ in tqdm(loader, desc='干净参考特征', leave=False):
            images = images.to(device)
            features.append(F.normalize(
                extractor(normalize_images(images)).float(), dim=1).cpu())
            names.extend(Path(path).stem for path, _ in dataset.samples[
                len(names):len(names) + images.shape[0]])
    return dict(zip(names, torch.cat(features)))


def clean_cosines(dataset, offset, count, embeddings, clean_map):
    """按文件名取干净参考特征，返回与 embeddings 的余弦。"""
    names = [Path(path).stem for path, _ in dataset.samples[offset:offset + count]]
    reference = torch.stack([clean_map[name] for name in names]).to(embeddings.device)
    return F.cosine_similarity(F.normalize(embeddings, dim=1), reference, dim=1)


def evaluate_condition(defense, dataset, clean_map, args, device, image_dir=None):
    """净化一个条件并返回汇总、逐图数据。"""
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    baseline_logits, purified_logits, labels = [], [], []
    anchors, anchor_scores, cos_before, cos_after, cos_neg = [], [], [], [], []
    gabor_before, gabor_after, steps, active = [], [], [], []
    cos_before_clean, cos_after_clean = [], []
    per_image = []
    offset = 0

    for images, targets in tqdm(loader, desc='净化', leave=False):
        output = defense.purify(
            images,
            steps=args.steps,
            purify_eps=args.purify_eps / 255.0,
            step_size=args.step_size / 255.0,
            lambda_neg=args.lambda_neg,
            mu_gabor=args.mu_gabor,
            nu_prox=args.nu_prox,
            cls_weight=args.cls_weight,
            margin_tau=args.margin_tau,
            positive_k=args.positive_k,
            detect_thresh=args.detect_thresh,
            lpf_radius=args.lpf_radius,
        )
        count = images.shape[0]
        baseline_logits.append(output.baseline_logits.cpu())
        purified_logits.append(output.logits.cpu())
        labels.append(targets)
        anchors.append(output.anchor_labels.cpu())
        anchor_scores.append(output.anchor_scores.cpu())
        cos_before.append(output.cosine_before.cpu())
        cos_after.append(output.cosine_after.cpu())
        cos_neg.append(output.cosine_negative_after.cpu())
        gabor_before.append(output.gabor_before.cpu())
        gabor_after.append(output.gabor_after.cpu())
        steps.append(output.steps_used.cpu())
        active.append(output.active.cpu())
        cos_before_clean.append(
            clean_cosines(dataset, offset, count, output.embeddings, clean_map).cpu())
        cos_after_clean.append(
            clean_cosines(dataset, offset, count,
                          output.corrected_embeddings, clean_map).cpu())

        if args.per_image or args.save_images:
            base_pred = output.baseline_logits.argmax(1).cpu()
            purified_pred = output.logits.argmax(1).cpu()
            for index in range(count):
                name = Path(dataset.samples[offset + index][0]).stem
                per_image.append({
                    'filename': name,
                    'label': int(targets[index]),
                    'anchor_label': int(output.anchor_labels[index]),
                    'anchor_score': float(output.anchor_scores[index]),
                    'baseline_pred': int(base_pred[index]),
                    'baseline_correct': bool(base_pred[index] == targets[index]),
                    'purified_pred': int(purified_pred[index]),
                    'purified_correct': bool(purified_pred[index] == targets[index]),
                    'cos_before_pos': float(output.cosine_before[index]),
                    'cos_after_pos': float(output.cosine_after[index]),
                    'cos_after_neg': float(output.cosine_negative_after[index]),
                    'cos_before_clean': float(cos_before_clean[-1][index]),
                    'cos_after_clean': float(cos_after_clean[-1][index]),
                    'gabor_before': float(output.gabor_before[index]),
                    'gabor_after': float(output.gabor_after[index]),
                    'steps': int(output.steps_used[index]),
                    'active': bool(output.active[index]),
                })
                if image_dir is not None:
                    from torchvision.transforms import functional as TF
                    target = image_dir / f'{name}.png'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    TF.to_pil_image(output.corrected_images[index].cpu()).save(target)
        offset += count

    baseline = torch.cat(baseline_logits)
    purified = torch.cat(purified_logits)
    labels = torch.cat(labels)
    anchors = torch.cat(anchors)
    base_summary = summarize(baseline, labels, images_per_id=IMAGES_PER_ID)
    purified_summary = summarize(purified, labels, images_per_id=IMAGES_PER_ID)
    anchor_correct = anchors == labels
    purified_correct = purified.argmax(1) == labels
    given_anchor = (
        purified_correct[anchor_correct].float().mean().item()
        if bool(anchor_correct.any()) else float('nan'))

    summary = {
        'images': int(labels.numel()),
        'baseline_top1_pct': base_summary['top1_pct'],
        'anchor_top1_pct': 100.0 * anchor_correct.float().mean().item(),
        'purified_top1_pct': purified_summary['top1_pct'],
        'purified_given_anchor_top1_pct': 100.0 * given_anchor
        if given_anchor == given_anchor else float('nan'),
        'group_top1_pct': purified_summary.get('group_top1_pct', float('nan')),
        'cos_before_pos_mean': torch.cat(cos_before).mean().item(),
        'cos_after_pos_mean': torch.cat(cos_after).mean().item(),
        'cos_after_neg_mean': torch.cat(cos_neg).mean().item(),
        'cos_before_clean_mean': torch.cat(cos_before_clean).mean().item(),
        'cos_after_clean_mean': torch.cat(cos_after_clean).mean().item(),
        'gabor_before_mean': torch.cat(gabor_before).mean().item(),
        'gabor_after_mean': torch.cat(gabor_after).mean().item(),
        'steps_mean': torch.cat(steps).float().mean().item(),
        'active_pct': 100.0 * torch.cat(active).float().mean().item(),
    }
    return summary, per_image


def main():
    args = parse_args()
    config = load_config(args.config)
    settings = config['evaluation']
    attack_settings = config.get('attacks', {})
    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(
        settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(
        attack_settings.get('output_dir', 'outputs/adv'))
    output_dir = args.output or resolve_path('results/contrastive_purification')
    names = args.model or list(config['models'])
    attacks = [] if args.no_attacks else (args.attack or list(DEFAULT_ATTACKS))
    device = select_device(args.device)

    unknown = [name for name in names if name not in config['models']]
    if unknown:
        raise SystemExit(f'配置中没有模型 {", ".join(unknown)}')

    bank = build_gabor_bank(
        IMAGE_SIZE, wavelengths=args.gabor_wavelengths,
        orientations=args.gabor_orientations, grid=args.gabor_grid,
        dominance=args.gabor_dominance, sigma_ratio=args.gabor_sigma_ratio,
        gamma=args.gabor_gamma, pad_ratio=args.gabor_pad_ratio, device=device)

    gallery_dataset = make_pixel_dataset(
        args.gallery_session, data_root, limit=args.gallery_limit,
        balance_classes=args.gallery_balance_classes)
    clean_dataset = make_pixel_dataset(
        session, data_root, limit=args.limit, balance_classes=args.balance_classes)
    print(f'设备 {device}；查询 session{session}，注册 session{args.gallery_session}')
    print(f'注册集 {len(gallery_dataset)} 张，查询集 {len(clean_dataset)} 张')

    models = {name: load_pretrained(name, device=device, config=config)[0]
              for name in names}
    results, per_image_rows = [], []
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        print(f'\n[{name}] 准备图库')
        cache = None
        if args.gallery_cache:
            cache = args.gallery_cache / f'gallery_{name}.npz'
        if cache is not None and cache.is_file():
            gallery = ContrastiveGallery.load(cache, device=device)
            print(f'  从 {cache} 读取图库')
        else:
            gallery = register_contrastive_gallery(
                models[name], gallery_dataset, bank, device,
                batch_size=args.gallery_batch_size, num_workers=args.num_workers,
                grid=args.gabor_grid, dominance=args.gabor_dominance,
                filter_chunk=args.filter_chunk, gabor_pool=args.gabor_pool,
                desc=f'{name}-注册')
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                gallery.save(cache)
                print(f'  图库写入 {cache}')
        if gallery.gabor_pool != args.gabor_pool:
            raise SystemExit('图库缓存与 --gabor-pool 不一致，请删除缓存或改用相同参数')

        with ContrastivePurificationDefense(
                models[name], gallery, bank, grid=args.gabor_grid,
                dominance=args.gabor_dominance, filter_chunk=args.filter_chunk,
                gabor_pool=gallery.gabor_pool) as defense:
            clean_map = collect_clean_features(
                models[name], clean_dataset, device,
                args.gallery_batch_size, args.num_workers)
            conditions = conditions_for(
                name, attacks, adv_root, session, args.epsilon,
                include_clean=not args.no_clean)
            if not conditions:
                raise SystemExit(
                    '没有可评估的条件（检查 --no-clean/--no-attacks 与对抗样本目录）')
            for condition in conditions:
                print(f'  {condition["label"]}（{condition["run"]}）')
                if condition['session_dir'] is None:
                    dataset = clean_dataset
                else:
                    dataset = make_adv_dataset(clean_dataset, condition['session_dir'])
                image_dir = (args.save_images / name
                             / f'{condition["attack"]}_{condition["run"]}'
                             if args.save_images else None)
                summary, per_image = evaluate_condition(
                    defense, dataset, clean_map, args, device, image_dir=image_dir)
                row = {
                    'model': name,
                    'session': session,
                    'condition': f'{condition["attack"]}_{condition["run"]}',
                    'source': condition['source'],
                    'attack': condition['attack'],
                    'run': condition['run'],
                    'run_label': condition['label'],
                    **summary,
                }
                results.append(row)
                if per_image:
                    for item in per_image:
                        item.update({
                            'model': name, 'attack': condition['attack'],
                            'run': condition['run'],
                            'run_label': condition['label'],
                        })
                    per_image_rows.extend(per_image)
                print({key: (round(value, 4) if isinstance(value, float) else value)
                       for key, value in row.items()})

    frame = pd.DataFrame(results)
    if args.no_save:
        print(frame.to_string(index=False))
        return
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_path = output_dir / f'session{session}_{stamp}_results.csv'
    frame.to_csv(results_path, index=False, float_format='%.5f')
    table = frame.pivot(
        index='condition', columns='model',
        values=['baseline_top1_pct', 'anchor_top1_pct', 'purified_top1_pct'])
    table.columns = [f'{model}_{metric}' for metric, model in table.columns]
    table.to_csv(output_dir / f'session{session}_{stamp}_table.csv',
                 float_format='%.5f')
    if args.per_image:
        pd.DataFrame(per_image_rows).to_csv(
            output_dir / f'session{session}_{stamp}_per_image.csv', index=False)
    info = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'session': session,
        'gallery_session': args.gallery_session,
        'models': names,
        'attacks': attacks,
        'epsilon': args.epsilon,
        'limit': args.limit,
        'gabor': {
            'wavelengths': args.gabor_wavelengths,
            'orientations': args.gabor_orientations,
            'grid': args.gabor_grid,
            'dominance': args.gabor_dominance,
            'pool': args.gabor_pool,
        },
        'purification': {
            'steps': args.steps,
            'purify_eps': args.purify_eps,
            'step_size': args.step_size,
            'lambda_neg': args.lambda_neg,
            'mu_gabor': args.mu_gabor,
            'nu_prox': args.nu_prox,
            'cls_weight': args.cls_weight,
            'margin_tau': args.margin_tau,
            'positive_k': args.positive_k,
            'detect_thresh': args.detect_thresh,
            'lpf_radius': args.lpf_radius,
        },
    }
    (output_dir / f'session{session}_{stamp}_run_info.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'结果写入 {results_path}')


if __name__ == '__main__':
    main()
