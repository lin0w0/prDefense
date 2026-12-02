"""评估 Gabor 身份锚点 + 深度原型修正的测试时防御。

在项目根目录运行：

    python scripts/evaluate_anchor_correction.py
    python scripts/evaluate_anchor_correction.py --model resnet18 --attack cw --epsilon 4
    python scripts/evaluate_anchor_correction.py --limit 600 --balance-classes
    python scripts/evaluate_anchor_correction.py --sweep-alphas --no-attacks
    python scripts/evaluate_anchor_correction.py --per-image

流程：

1. 用 ``session1`` 干净图注册：逐图保存 Gabor 方向直方图描述子；同一身份
   的深度向量逐图 L2 归一化、求均值、再归一化，得到身份深度原型。
2. 对 ``session2`` 的干净图与 ``outputs/adv`` 中的对抗样本提取 Gabor
   描述子，余弦检索得到身份锚点，同时从同一输入提取 CNN 深度特征。
3. 用锚点原型修正特征方向、保留原长度，再由原分类头预测。默认
   ``alpha=0.75``，可用 ``--alpha`` 指定一次或多次，``--sweep-alphas``
   追加 0/0.25/0.5/0.75/1 的扫描。

报告中的 ``锚点 Top-1`` 是 Gabor 检索本身的身份准确率；``oracle`` 用真实
标签的原型修正，只作为诊断上界，实际部署不可用。所有方法都不更新模型
参数，推理时也不知道攻击类型、扰动预算或干净图像。

输出（默认 ``results/anchor_correction/``）：

    session<批次>_<时间>_results.csv   一行一个「条件 × alpha × 模型」
    session<批次>_<时间>_table.csv     按条件汇总的宽表
    session<批次>_<时间>_per_image.csv 逐图明细（``--per-image``）
    session<批次>_<时间>_run_info.json 参数与应用信息
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from data.dataset import IMAGE_SIZE, IMAGES_PER_ID  # noqa: E402
from defense.gabor import DEFAULT_ORIENTATIONS, DEFAULT_WAVELENGTHS  # noqa: E402
from defense.identity_anchor import (  # noqa: E402
    DEFAULT_ALPHA, DEFAULT_DOMINANCE, DEFAULT_GRID, AnchorCorrectionDefense,
    build_gabor_bank, correct_features,
)
from evaluations.metrics import summarize  # noqa: E402
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, load_pretrained, resolve_path, select_device,
)
from utils.attack_runs import (  # noqa: E402
    find_attack_runs, make_adv_dataset, make_pixel_dataset, run_label,
)

DEFAULT_ATTACKS = ('pgd', 'bim', 'cw', 'apgd')
SWEEP_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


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

    parser.add_argument('--alpha', action='append', nargs='+', type=float,
                        help=f'修正强度，可一次给多个，也可重复；默认 {DEFAULT_ALPHA}')
    parser.add_argument('--sweep-alphas', action='store_true',
                        help='追加 0/0.25/0.5/0.75/1 的 alpha 扫描')
    parser.add_argument('--no-oracle', action='store_true',
                        help='不计算使用真实标签原型的诊断上界')

    parser.add_argument('--gabor-wavelengths', type=float, nargs='+',
                        default=list(DEFAULT_WAVELENGTHS),
                        help='Gabor 波长 λ，默认 4/6/8/12/16/24')
    parser.add_argument('--gabor-orientations', type=int,
                        default=DEFAULT_ORIENTATIONS, help='Gabor 方向数，默认 6')
    parser.add_argument('--gabor-grid', type=int, default=DEFAULT_GRID,
                        help='方向直方图分块数，默认 4')
    parser.add_argument('--gabor-dominance', default=DEFAULT_DOMINANCE,
                        choices=('max', 'min'), help='方向码竞争规则，默认 max')
    parser.add_argument('--gabor-sigma-ratio', type=float, default=0.56,
                        help='Gabor 包络标准差 / λ，默认 0.56')
    parser.add_argument('--gabor-gamma', type=float, default=0.5,
                        help='Gabor 包络长宽比，默认 0.5')
    parser.add_argument('--gabor-pad-ratio', type=float, default=3.0,
                        help='Gabor 反射填充宽度 = pad_ratio × 最大包络标准差')
    parser.add_argument('--filter-chunk', type=int, default=8,
                        help='一次逆变换的 Gabor 滤波器数量，默认 8')

    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=32, help='推理批量，默认 32')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 工作进程数')
    parser.add_argument('--per-image', action='store_true', help='另存逐图明细')
    parser.add_argument('--output', type=Path, help='结果输出目录')
    parser.add_argument('--no-save', action='store_true', help='只打印结果，不写文件')
    return parser.parse_args()


def resolve_alphas(args):
    """整理 alpha 列表：显式值 + 可选扫描，去重并检查范围。"""
    alphas = ([value for group in args.alpha for value in group]
              if args.alpha else [DEFAULT_ALPHA])
    if args.sweep_alphas:
        alphas.extend(SWEEP_ALPHAS)
    values = sorted({round(float(value), 6) for value in alphas})
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise SystemExit(f'--alpha 必须在 [0, 1] 内，实际为 {value}')
    return values


def gather_conditions(names, attacks, adv_root, session, epsilon, include_clean):
    """收集跨模型的攻击运行，按（攻击, 运行）分组，缺失模型时跳过。"""
    runs, order = [], []
    index = {}
    for name in names:
        for attack in attacks:
            for run_dir, session_dir in find_attack_runs(
                    adv_root, name, attack, session, epsilon):
                key = (attack, run_dir.name)
                if key not in index:
                    index[key] = {
                        'attack': attack,
                        'run': run_dir.name,
                        'label': run_label(attack, run_dir, session_dir),
                        'session_dirs': {},
                    }
                    order.append(key)
                index[key]['session_dirs'][name] = session_dir
    conditions = []
    if include_clean:
        conditions.append({
            'attack': 'clean', 'run': 'clean', 'label': '干净样本',
            'source': 'clean', 'session_dirs': None,
        })
    for key in order:
        entry = index[key]
        conditions.append({
            'attack': entry['attack'], 'run': entry['run'],
            'label': entry['label'], 'source': 'adversarial',
            'session_dirs': entry['session_dirs'],
        })
    return conditions


@torch.no_grad()
def evaluate_condition(defense, dataset, alphas, device, batch_size,
                       num_workers, oracle=True, desc='评估'):
    """对一个条件收集原始/修正后的 logits 与检索诊断。

    每个批次只做一次 CNN 前向；不同 ``alpha`` 复用同一组特征，只在特征
    空间重复修正并过分类头。
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    labels = []
    baseline_logits = []
    anchor_labels, anchor_scores, norms, cosine_before = [], [], [], []
    corrected_logits = {value: [] for value in alphas}
    oracle_logits = {value: [] for value in alphas}
    oracle_masks = []
    cosine_after = {value: [] for value in alphas}

    for images, targets in tqdm(loader, desc=desc, leave=False):
        encoded = defense.encode(images)
        features = encoded['embeddings']
        prototypes = encoded['prototypes']
        target_device = targets.to(device)
        if oracle:
            oracle_prototypes, oracle_mask = (
                defense.gallery.prototypes_and_mask(target_device))
            oracle_masks.append(oracle_mask.cpu())

        labels.append(targets)
        baseline_logits.append(defense.classifier(features).float().cpu())
        anchor_labels.append(encoded['anchor_labels'].cpu())
        anchor_scores.append(encoded['anchor_scores'].cpu())
        norms.append(features.norm(dim=1).cpu())
        cosine_before.append(encoded['cosine_before'].cpu())

        for value in alphas:
            corrected = correct_features(features, prototypes, value)
            corrected_logits[value].append(
                defense.classifier(corrected).float().cpu())
            cosine_after[value].append(
                (F.normalize(corrected, dim=1, eps=1e-12) * prototypes)
                .sum(dim=1).cpu())
            if oracle:
                oracle_corrected = correct_features(
                    features, oracle_prototypes, value)
                oracle_logits[value].append(
                    defense.classifier(oracle_corrected).float().cpu())

    result = {
        'labels': torch.cat(labels),
        'baseline_logits': torch.cat(baseline_logits),
        'anchor_labels': torch.cat(anchor_labels),
        'anchor_scores': torch.cat(anchor_scores),
        'norms': torch.cat(norms),
        'cosine_before': torch.cat(cosine_before),
        'corrected_logits': {key: torch.cat(value)
                             for key, value in corrected_logits.items()},
        'cosine_after': {key: torch.cat(value)
                         for key, value in cosine_after.items()},
        'oracle_logits': ({key: torch.cat(value)
                           for key, value in oracle_logits.items()}
                          if oracle else None),
        'oracle_mask': torch.cat(oracle_masks) if oracle else None,
    }
    return result


def metric_rows(model_name, condition, session, result, alphas):
    """把一个条件的评估结果摊平成「条件 × alpha」的指标行。"""
    labels = result['labels']
    baseline = summarize(result['baseline_logits'], labels,
                         images_per_id=IMAGES_PER_ID)
    anchor_correct = result['anchor_labels'] == labels
    anchor_correct_count = int(anchor_correct.sum())
    baseline_pred = result['baseline_logits'].argmax(1)

    rows = []
    for value in alphas:
        logits = result['corrected_logits'][value]
        corrected = summarize(logits, labels, images_per_id=IMAGES_PER_ID)
        corrected_pred = logits.argmax(1)
        given_anchor = (corrected_pred[anchor_correct] == labels[anchor_correct])
        baseline_given_anchor = (
            baseline_pred[anchor_correct] == labels[anchor_correct])
        oracle_top1 = np.nan
        oracle_images = 0
        if result['oracle_logits'] is not None:
            oracle_mask = result['oracle_mask']
            if bool(oracle_mask.any()):
                oracle_top1 = summarize(
                    result['oracle_logits'][value][oracle_mask],
                    labels[oracle_mask])['top1_pct']
                oracle_images = int(oracle_mask.sum())

        rows.append({
            'model': model_name,
            'session': session,
            'source': condition['source'],
            'attack': condition['attack'],
            'run': condition['run'],
            'run_label': condition['label'],
            'alpha': value,
            'images': int(labels.numel()),
            'anchor_top1_pct': 100.0 * anchor_correct_count / labels.numel(),
            'anchor_score_mean': result['anchor_scores'].mean().item(),
            'anchor_correct_images': anchor_correct_count,
            'baseline_top1_pct': baseline['top1_pct'],
            'baseline_top5_pct': baseline[f"top{baseline['top_k']}_pct"],
            'corrected_top1_pct': corrected['top1_pct'],
            'corrected_top5_pct': corrected[f"top{corrected['top_k']}_pct"],
            'corrected_given_anchor_top1_pct': (
                100.0 * given_anchor.float().mean().item()
                if anchor_correct_count else np.nan),
            'baseline_given_anchor_top1_pct': (
                100.0 * baseline_given_anchor.float().mean().item()
                if anchor_correct_count else np.nan),
            'oracle_top1_pct': oracle_top1,
            'oracle_images': oracle_images,
            'cosine_before_mean': result['cosine_before'].mean().item(),
            'cosine_after_mean': result['cosine_after'][value].mean().item(),
            'feature_norm_mean': result['norms'].mean().item(),
            'group_top1_pct': corrected.get('group_top1_pct', np.nan),
            'group_total': corrected.get('group_total', np.nan),
        })
    return rows


def per_image_rows(model_name, condition, dataset, result, alphas):
    """逐图明细：同一张图在不同 alpha 下的预测与检索结果。"""
    filenames = [path.name for path, _ in dataset.samples]
    labels = result['labels']
    baseline_pred = result['baseline_logits'].argmax(1)
    oracle_present = result['oracle_logits'] is not None
    rows = []
    for index, filename in enumerate(filenames):
        for value in alphas:
            corrected_pred = result['corrected_logits'][value][index].argmax().item()
            row = {
                'model': model_name,
                'source': condition['source'],
                'attack': condition['attack'],
                'run': condition['run'],
                'run_label': condition['label'],
                'alpha': value,
                'filename': filename,
                'label': int(labels[index]),
                'anchor_label': int(result['anchor_labels'][index]),
                'anchor_score': result['anchor_scores'][index].item(),
                'anchor_correct': bool(result['anchor_labels'][index] == labels[index]),
                'baseline_pred': int(baseline_pred[index]),
                'baseline_correct': bool(baseline_pred[index] == labels[index]),
                'corrected_pred': int(corrected_pred),
                'corrected_correct': bool(corrected_pred == labels[index]),
                'cosine_before': result['cosine_before'][index].item(),
                'cosine_after': result['cosine_after'][value][index].item(),
                'feature_norm': result['norms'][index].item(),
            }
            if oracle_present:
                covered = bool(result['oracle_mask'][index])
                row['oracle_covered'] = covered
                if covered:
                    oracle_pred = (result['oracle_logits'][value][index]
                                   .argmax().item())
                    row['oracle_pred'] = int(oracle_pred)
                    row['oracle_correct'] = bool(oracle_pred == labels[index])
                else:
                    row['oracle_pred'] = np.nan
                    row['oracle_correct'] = np.nan
            rows.append(row)
    return rows


def print_table(rows, alphas, models):
    """按条件打印：原始、Gabor 锚点、各 alpha 修正与 oracle 上界。"""
    frame = pd.DataFrame(rows)
    for (source, attack, run), group in frame.groupby(
            ['source', 'attack', 'run'], sort=False):
        label = group['run_label'].iloc[0]
        images = int(group['images'].iloc[0])
        print(f'\n[{label}] 样本 {images}')
        header = (f"{'模型':<10}{'alpha':>8}{'原始':>9}{'锚点':>9}"
                  f"{'修正':>9}{'锚点内':>9}{'oracle':>9}")
        print(header)
        print('-' * len(header))
        for name in models:
            matched = group[group['model'] == name]
            if matched.empty:
                continue
            anchor = matched['anchor_top1_pct'].iloc[0]
            baseline = matched['baseline_top1_pct'].iloc[0]
            for value in alphas:
                entry = matched[matched['alpha'] == value].iloc[0]
                given = entry['corrected_given_anchor_top1_pct']
                oracle = entry['oracle_top1_pct']
                print(f"{name:<10}{value:>8.2f}{baseline:>9.2f}{anchor:>9.2f}"
                      f"{entry['corrected_top1_pct']:>9.2f}"
                      f"{('-' if pd.isna(given) else f'{given:.2f}'):>9}"
                      f"{('-' if pd.isna(oracle) else f'{oracle:.2f}'):>9}")


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit('--batch-size 必须为正整数')
    if args.filter_chunk < 1:
        raise SystemExit('--filter-chunk 必须为正整数')
    if args.gabor_grid < 1 or args.gabor_grid > IMAGE_SIZE:
        raise SystemExit(f'--gabor-grid 必须在 [1, {IMAGE_SIZE}] 内')
    if args.session not in (None, 1, 2):
        raise SystemExit('--session 必须为 1 或 2')
    if args.gallery_session not in (1, 2):
        raise SystemExit('--gallery-session 必须为 1 或 2')
    if args.gallery_session == (args.session or 2) and args.no_clean:
        raise SystemExit('注册集与查询集相同且跳过干净评估时没有可评估的条件')

    alphas = resolve_alphas(args)
    config = load_config(args.config)
    settings = config['evaluation']
    attack_settings = config.get('attacks', {})

    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(
        settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(
        attack_settings.get('output_dir', 'outputs/adv'))
    output_dir = args.output or resolve_path('results/anchor_correction')
    names = args.model or list(config['models'])
    attacks = [] if args.no_attacks else (args.attack or list(DEFAULT_ATTACKS))
    device = select_device(args.device)

    unknown = [name for name in names if name not in config['models']]
    if unknown:
        raise SystemExit(f'配置中没有模型 {", ".join(unknown)}；'
                         f'可选 {", ".join(config["models"])}')

    print(f'设备：{device}，查询：session{session}，注册：session{args.gallery_session}')
    print(f'修正强度 alpha：{", ".join(f"{value:g}" for value in alphas)}')
    if session == args.gallery_session:
        print('警告：查询集与注册集来自同一 session，注册身份会出现在查询集中，'
              '指标只能用于流程自检。')

    conditions = gather_conditions(
        names, attacks, adv_root, session, args.epsilon,
        include_clean=not args.no_clean)
    if not conditions:
        raise SystemExit('没有可评估的条件（检查 --no-clean/--no-attacks 与对抗样本目录）')

    gallery_dataset = make_pixel_dataset(
        args.gallery_session, data_root, limit=args.gallery_limit,
        balance_classes=args.gallery_balance_classes)
    print(f'注册集：{len(gallery_dataset)} 张（session{args.gallery_session}）')

    bank = build_gabor_bank(
        IMAGE_SIZE, wavelengths=args.gabor_wavelengths,
        orientations=args.gabor_orientations, grid=args.gabor_grid,
        dominance=args.gabor_dominance, sigma_ratio=args.gabor_sigma_ratio,
        gamma=args.gabor_gamma, pad_ratio=args.gabor_pad_ratio, device=device)
    scale_wavelengths = [float(value) for value in bank.wavelengths.reshape(
        bank.num_scales, bank.num_orientations)[:, 0]]
    descriptor_dim = (bank.num_scales * args.gabor_grid * args.gabor_grid
                      * bank.num_orientations)
    print(f'Gabor 描述子：λ={", ".join(f"{value:g}" for value in scale_wavelengths)}，'
          f'{bank.num_orientations} 方向，{args.gabor_grid}×{args.gabor_grid} 分块，'
          f'{descriptor_dim} 维；竞争规则 {args.gabor_dominance}')

    clean_dataset = make_pixel_dataset(
        session, data_root, limit=args.limit,
        balance_classes=args.balance_classes)
    covered = len({label for _, label in clean_dataset.samples})
    print(f'查询集：{len(clean_dataset)} 张，覆盖 {covered} 类')

    models = {name: load_pretrained(name, device=device)[0] for name in names}
    rows, image_rows = [], []

    for name in names:
        print(f'\n[{name}] 注册身份')
        defense = AnchorCorrectionDefense.register(
            models[name], gallery_dataset, bank, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
            grid=args.gabor_grid, dominance=args.gabor_dominance,
            filter_chunk=args.filter_chunk, desc=f'{name}-注册')
        print(f'  已注册 {defense.gallery.num_identities} 个身份、'
              f'{defense.gallery.num_images} 张图')

        for condition in conditions:
            if condition['session_dirs'] is None:
                dataset = clean_dataset
            else:
                session_dir = condition['session_dirs'].get(name)
                if session_dir is None:
                    print(f"  跳过 {condition['label']}：缺少 {name} 的对抗样本")
                    continue
                dataset = make_adv_dataset(clean_dataset, session_dir)
            result = evaluate_condition(
                defense, dataset, alphas, device, args.batch_size,
                args.num_workers, oracle=not args.no_oracle,
                desc=f"{name}-{condition['run']}")
            rows.extend(metric_rows(
                name, condition, session, result, alphas))
            if args.per_image:
                image_rows.extend(per_image_rows(
                    name, condition, dataset, result, alphas))
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    print_table(rows, alphas, names)

    if args.no_save:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    prefix = output_dir / f'session{session}_{stamp}'
    columns = ['model', 'session', 'source', 'attack', 'run', 'run_label',
               'alpha', 'images', 'anchor_top1_pct', 'anchor_score_mean',
               'anchor_correct_images', 'baseline_top1_pct', 'baseline_top5_pct',
               'corrected_top1_pct', 'corrected_top5_pct',
               'corrected_given_anchor_top1_pct',
               'baseline_given_anchor_top1_pct', 'oracle_top1_pct',
               'oracle_images', 'cosine_before_mean', 'cosine_after_mean',
               'feature_norm_mean',
               'group_top1_pct', 'group_total']
    result_path = prefix.with_name(prefix.name + '_results.csv')
    pd.DataFrame(rows)[columns].to_csv(
        result_path, index=False, encoding='utf-8-sig')

    # 宽表：一行一个条件，每个模型给出原始 / 锚点 / 默认 alpha 修正。
    wide_rows = []
    frame = pd.DataFrame(rows)
    for (source, attack, run), group in frame.groupby(
            ['source', 'attack', 'run'], sort=False):
        row = {
            'source': source,
            'attack': attack,
            'run': run,
            'run_label': group['run_label'].iloc[0],
            'images': int(group['images'].iloc[0]),
        }
        for name in names:
            matched = group[group['model'] == name]
            if matched.empty:
                continue
            row[f'{name}_anchor_top1_pct'] = matched['anchor_top1_pct'].iloc[0]
            row[f'{name}_baseline_top1_pct'] = matched['baseline_top1_pct'].iloc[0]
            for value in alphas:
                entry = matched[matched['alpha'] == value]
                row[f'{name}_alpha{value:g}_top1_pct'] = (
                    entry['corrected_top1_pct'].iloc[0] if len(entry) else np.nan)
                row[f'{name}_oracle{value:g}_top1_pct'] = (
                    entry['oracle_top1_pct'].iloc[0] if len(entry) else np.nan)
        wide_rows.append(row)
    table_path = prefix.with_name(prefix.name + '_table.csv')
    pd.DataFrame(wide_rows).to_csv(
        table_path, index=False, encoding='utf-8-sig')

    saved = [result_path, table_path]
    if args.per_image:
        image_path = prefix.with_name(prefix.name + '_per_image.csv')
        pd.DataFrame(image_rows).to_csv(
            image_path, index=False, encoding='utf-8-sig')
        saved.append(image_path)

    run_info = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'session': session,
        'gallery_session': args.gallery_session,
        'gallery_images': len(gallery_dataset),
        'query_images': len(clean_dataset),
        'limit': args.limit,
        'balance_classes': args.balance_classes,
        'gallery_limit': args.gallery_limit,
        'gallery_balance_classes': args.gallery_balance_classes,
        'models': names,
        'attacks': attacks,
        'epsilon': args.epsilon,
        'device': str(device),
        'alpha': alphas,
        'oracle': not args.no_oracle,
        'gabor': {
            'wavelengths': scale_wavelengths,
            'orientations': args.gabor_orientations,
            'grid': args.gabor_grid,
            'dominance': args.gabor_dominance,
            'sigma_ratio': args.gabor_sigma_ratio,
            'gamma': args.gabor_gamma,
            'pad_ratio': args.gabor_pad_ratio,
            'descriptor_dim': descriptor_dim,
            'filter_chunk': args.filter_chunk,
        },
        'method': {
            'gallery': 'Gabor 方向直方图逐图保留，余弦 top-1 检索身份锚点',
            'prototype': '同身份深度向量逐图 L2 归一化后求均值再归一化',
            'correction': 'z_corr = ||z|| * normalize((1-alpha)*z_hat + alpha*p)',
            'oracle': '使用真实标签原型，仅作诊断上界',
        },
    }
    info_path = prefix.with_name(prefix.name + '_run_info.json')
    with info_path.open('w', encoding='utf-8') as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)
    saved.append(info_path)

    print('\n汇总文件：')
    for path in saved:
        print(f'  {path}')


if __name__ == '__main__':
    main()
