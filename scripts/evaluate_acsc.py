"""评估身份条件子空间矫正（ACSC）+ 门控。

在项目根目录运行：

    python scripts/evaluate_acsc.py --model resnet18 --limit 600 --balance-classes
    python scripts/evaluate_acsc.py --model resnet18 --attack cw --epsilon 4
    python scripts/evaluate_acsc.py --limit 600 --balance-classes --per-image

方法：

1. Gabor 检索得到锚点 c*；
2. 用 c* 的干净特征均值、局部 PCA 子空间和干净残差范数分位数；
3. 把查询特征投影到该子空间，只把离流形残差收缩到干净量级；
4. 门控根据锚点 margin / top-k 投票 / 分尺度投票 / 低通一致性决定是否修正；
5. 最终标签始终是原模型对修正后特征的 argmax，不复制 Gabor 标签。

输出（默认 results/acsc/）：
    session<批次>_<时间>_results.csv
    session<批次>_<时间>_table.csv
    session<批次>_<时间>_per_image.csv（--per-image）
    session<批次>_<时间>_run_info.json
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
    ContrastiveGallery, register_contrastive_gallery,
)
from defense.features import EmbeddingExtractor  # noqa: E402
from defense.gabor import DEFAULT_ORIENTATIONS, DEFAULT_WAVELENGTHS  # noqa: E402
from defense.identity_anchor import (  # noqa: E402
    ANCHOR_RULES, DEFAULT_DOMINANCE, DEFAULT_GRID, build_gabor_bank,
)
from defense.subspace_correction import (  # noqa: E402
    SubspaceCorrectionDefense, build_subspace_stats, calibrate_thresholds,
)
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
                        help='模型名称，可重复；默认配置中的全部模型')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--session', type=int, default=None)
    parser.add_argument('--gallery-session', type=int, default=1)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--adv-root', type=Path)
    parser.add_argument('--attack', action='append', choices=DEFAULT_ATTACKS)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--balance-classes', action='store_true')
    parser.add_argument('--gallery-limit', type=int)
    parser.add_argument('--gallery-balance-classes', action='store_true')
    parser.add_argument('--no-clean', action='store_true')
    parser.add_argument('--no-attacks', action='store_true')
    parser.add_argument('--gallery-cache', type=Path,
                        help='图库缓存目录；存在 gallery_<模型>.npz 时直接读取')

    parser.add_argument('--subspace-rank', type=int, default=8,
                        help='每个身份的局部 PCA 维数，默认 8')
    parser.add_argument('--residual-quantile', type=float, default=0.95,
                        help='干净残差范数的目标分位，默认 0.95')
    parser.add_argument('--topk', type=int, default=10,
                        help='锚点可靠性使用的 top-k 检索数，默认 10')
    parser.add_argument('--alpha-max', type=float, default=0.75,
                        help='门控打开时的最大修正强度，默认 0.75')
    parser.add_argument('--margin-thresh', type=float,
                        help='锚点 top1-top2 margin 阈值；缺省由干净查询校准')
    parser.add_argument('--vote-thresh', type=float, default=0.8,
                        help='top-k 身份投票阈值，默认 0.8')
    parser.add_argument('--scale-vote-thresh', type=float, default=0.8,
                        help='分尺度投票阈值，默认 0.8')
    parser.add_argument('--corruption-thresh', type=float,
                        help='低通不一致阈值；缺省由干净查询校准')
    parser.add_argument('--no-calibrate', action='store_true',
                        help='不校准，直接使用给定阈值')
    parser.add_argument('--margin-quantile', type=float, default=0.05,
                        help='干净锚点 margin 的下分位，默认 0.05')
    parser.add_argument('--corruption-quantile', type=float, default=0.99,
                        help='干净低通不一致的上分位，默认 0.99')

    parser.add_argument('--gabor-wavelengths', type=float, nargs='+',
                        default=list(DEFAULT_WAVELENGTHS))
    parser.add_argument('--gabor-orientations', type=int,
                        default=DEFAULT_ORIENTATIONS)
    parser.add_argument('--gabor-grid', type=int, default=DEFAULT_GRID)
    parser.add_argument('--gabor-dominance', default=DEFAULT_DOMINANCE,
                        choices=ANCHOR_RULES)
    parser.add_argument('--gabor-sigma-ratio', type=float, default=0.56)
    parser.add_argument('--gabor-gamma', type=float, default=0.5)
    parser.add_argument('--gabor-pad-ratio', type=float, default=3.0)
    parser.add_argument('--filter-chunk', type=int, default=8)
    parser.add_argument('--lpf-radius', type=float, default=40.0)

    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--per-image', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-save', action='store_true')
    return parser.parse_args()


def conditions_for(model, attacks, adv_root, session, epsilon, include_clean):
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
    names = [Path(path).stem for path, _ in dataset.samples[offset:offset + count]]
    reference = torch.stack([clean_map[name] for name in names]).to(embeddings.device)
    return F.cosine_similarity(F.normalize(embeddings, dim=1), reference, dim=1)


def evaluate_condition(defense, dataset, clean_map, args, device):
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    baseline_logits, corrected_logits, labels = [], [], []
    anchors, gates, alphas = [], [], []
    corruption, anchor_margin, topk_vote, scale_vote = [], [], [], []
    residual_before, residual_after = [], []
    cos_before_clean, cos_after_clean = [], []
    per_image = []
    offset = 0

    for images, targets in tqdm(loader, desc='ACSC', leave=False):
        output = defense.correct(
            images,
            margin_thresh=args._thresholds['margin_thresh'],
            vote_thresh=args._thresholds['vote_thresh'],
            scale_vote_thresh=args._thresholds['scale_vote_thresh'],
            corruption_thresh=args._thresholds['corruption_thresh'],
            alpha_max=args.alpha_max,
        )
        count = images.shape[0]
        baseline_logits.append(output.baseline_logits.cpu())
        corrected_logits.append(output.corrected_logits.cpu())
        labels.append(targets)
        anchors.append(output.anchor_labels.cpu())
        gates.append(output.gate.cpu())
        alphas.append(output.alpha.cpu())
        corruption.append(output.corruption.cpu())
        anchor_margin.append(output.anchor_margin.cpu())
        topk_vote.append(output.topk_vote.cpu())
        scale_vote.append(output.scale_vote.cpu())
        residual_before.append(output.residual_before.cpu())
        residual_after.append(output.residual_after.cpu())
        cos_before_clean.append(
            clean_cosines(dataset, offset, count, output.embeddings, clean_map).cpu())
        cos_after_clean.append(
            clean_cosines(dataset, offset, count,
                          output.corrected_embeddings, clean_map).cpu())

        if args.per_image:
            base_pred = output.baseline_logits.argmax(1).cpu()
            corr_pred = output.corrected_logits.argmax(1).cpu()
            for index in range(count):
                name = Path(dataset.samples[offset + index][0]).stem
                per_image.append({
                    'filename': name,
                    'label': int(targets[index]),
                    'anchor_label': int(output.anchor_labels[index]),
                    'anchor_correct': bool(output.anchor_labels[index] == targets[index]),
                    'anchor_score': float(output.anchor_scores[index]),
                    'anchor_margin': float(output.anchor_margin[index]),
                    'topk_vote': float(output.topk_vote[index]),
                    'scale_vote': float(output.scale_vote[index]),
                    'corruption': float(output.corruption[index]),
                    'gate': bool(output.gate[index]),
                    'alpha': float(output.alpha[index]),
                    'baseline_pred': int(base_pred[index]),
                    'baseline_correct': bool(base_pred[index] == targets[index]),
                    'acsc_pred': int(corr_pred[index]),
                    'acsc_correct': bool(corr_pred[index] == targets[index]),
                    'cos_before_clean': float(cos_before_clean[-1][index]),
                    'cos_after_clean': float(cos_after_clean[-1][index]),
                    'residual_before': float(output.residual_before[index]),
                    'residual_after': float(output.residual_after[index]),
                })
        offset += count

    baseline = torch.cat(baseline_logits)
    corrected = torch.cat(corrected_logits)
    labels = torch.cat(labels)
    anchors = torch.cat(anchors)
    gates = torch.cat(gates)
    base_summary = summarize(baseline, labels, images_per_id=IMAGES_PER_ID)
    acsc_summary = summarize(corrected, labels, images_per_id=IMAGES_PER_ID)
    anchor_correct = anchors == labels
    acsc_correct = corrected.argmax(1) == labels
    anchor_wrong = ~anchor_correct
    given_anchor = (
        acsc_correct[anchor_correct].float().mean().item()
        if bool(anchor_correct.any()) else float('nan'))
    anchor_wrong_correct = int((acsc_correct & anchor_wrong).sum().item())
    residual_before_t = torch.cat(residual_before)
    residual_after_t = torch.cat(residual_after)
    gated = gates
    residual_before_mean = (
        residual_before_t[gated].mean().item() if bool(gated.any()) else float('nan'))
    residual_after_mean = (
        residual_after_t[gated].mean().item() if bool(gated.any()) else float('nan'))

    summary = {
        'images': int(labels.numel()),
        'baseline_top1_pct': base_summary['top1_pct'],
        'anchor_top1_pct': 100.0 * anchor_correct.float().mean().item(),
        'acsc_top1_pct': acsc_summary['top1_pct'],
        'acsc_given_anchor_top1_pct': 100.0 * given_anchor
        if given_anchor == given_anchor else float('nan'),
        'group_top1_pct': acsc_summary.get('group_top1_pct', float('nan')),
        'pred_anchor_pct': 100.0 * (
            corrected.argmax(1) == anchors).float().mean().item(),
        'anchor_wrong_acsc_correct': anchor_wrong_correct,
        'anchor_wrong_total': int(anchor_wrong.sum().item()),
        'gate_pct': 100.0 * gates.float().mean().item(),
        'alpha_mean': torch.cat(alphas).mean().item(),
        'corruption_mean': torch.cat(corruption).mean().item(),
        'anchor_margin_mean': torch.cat(anchor_margin).mean().item(),
        'topk_vote_mean': torch.cat(topk_vote).mean().item(),
        'scale_vote_mean': torch.cat(scale_vote).mean().item(),
        'residual_before_mean': residual_before_mean,
        'residual_after_mean': residual_after_mean,
        'cos_before_clean_mean': torch.cat(cos_before_clean).mean().item(),
        'cos_after_clean_mean': torch.cat(cos_after_clean).mean().item(),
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
    output_dir = args.output or resolve_path('results/acsc')
    names = args.model or list(config['models'])
    attacks = [] if args.no_attacks else (args.attack or list(DEFAULT_ATTACKS))
    device = select_device(args.device)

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
        print(f'\n[{name}] 准备图库与子空间')
        cache = None
        if args.gallery_cache:
            cache = args.gallery_cache / f'gallery_{name}.npz'
        if cache is not None and cache.is_file():
            gallery = ContrastiveGallery.load(cache, device=device)
            print(f'  从 {cache} 读取图库')
        else:
            gallery = register_contrastive_gallery(
                models[name], gallery_dataset, bank, device,
                batch_size=32, num_workers=args.num_workers,
                grid=args.gabor_grid, dominance=args.gabor_dominance,
                filter_chunk=args.filter_chunk, gabor_pool=4,
                desc=f'{name}-注册')
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                gallery.save(cache)
        if gallery.descriptors.shape[1] != (
                bank.num_scales * args.gabor_grid * args.gabor_grid
                * bank.num_orientations):
            raise SystemExit('图库缓存与当前 Gabor 配置不一致')

        stats = build_subspace_stats(
            gallery, rank=args.subspace_rank,
            quantile=args.residual_quantile).to(device)
        with SubspaceCorrectionDefense(
                models[name], gallery, stats, bank, grid=args.gabor_grid,
                dominance=args.gabor_dominance, filter_chunk=args.filter_chunk,
                topk=args.topk, lpf_radius=args.lpf_radius) as defense:
            if args.no_calibrate:
                thresholds = {
                    'margin_thresh': args.margin_thresh or 0.0,
                    'vote_thresh': args.vote_thresh,
                    'scale_vote_thresh': args.scale_vote_thresh,
                    'corruption_thresh': args.corruption_thresh or 0.0,
                }
            else:
                thresholds = calibrate_thresholds(
                    defense, clean_dataset, device,
                    batch_size=args.batch_size, num_workers=args.num_workers,
                    margin_quantile=args.margin_quantile,
                    corruption_quantile=args.corruption_quantile,
                    vote_thresh=args.vote_thresh,
                    scale_vote_thresh=args.scale_vote_thresh)
                if args.margin_thresh is not None:
                    thresholds['margin_thresh'] = args.margin_thresh
                if args.corruption_thresh is not None:
                    thresholds['corruption_thresh'] = args.corruption_thresh
            args._thresholds = thresholds
            print('  门控阈值:', {key: round(value, 5)
                                  for key, value in thresholds.items()})

            clean_map = collect_clean_features(
                models[name], clean_dataset, device,
                args.batch_size, args.num_workers)
            conditions = conditions_for(
                name, attacks, adv_root, session, args.epsilon,
                include_clean=not args.no_clean)
            if not conditions:
                raise SystemExit('没有可评估的条件')
            for condition in conditions:
                print(f'  {condition["label"]}（{condition["run"]}）')
                if condition['session_dir'] is None:
                    dataset = clean_dataset
                else:
                    dataset = make_adv_dataset(clean_dataset, condition['session_dir'])
                summary, per_image = evaluate_condition(
                    defense, dataset, clean_map, args, device)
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
                            'model': name,
                            'attack': condition['attack'],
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
        values=['baseline_top1_pct', 'anchor_top1_pct', 'acsc_top1_pct'])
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
        'subspace_rank': args.subspace_rank,
        'residual_quantile': args.residual_quantile,
        'topk': args.topk,
        'alpha_max': args.alpha_max,
        'thresholds': {key: float(value) for key, value in args._thresholds.items()},
        'gabor': {
            'wavelengths': args.gabor_wavelengths,
            'orientations': args.gabor_orientations,
            'grid': args.gabor_grid,
            'dominance': args.gabor_dominance,
        },
    }
    (output_dir / f'session{session}_{stamp}_run_info.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'结果写入 {results_path}')


if __name__ == '__main__':
    main()
