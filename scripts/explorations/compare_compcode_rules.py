"""在配对查询上比较幅值最大、幅值最小与 CompCode 实部最小三种方向判决。

三种规则共用同一滤波器组和分块方向直方图，只在“选哪个方向”的竞争步骤
不同。脚本同时编码 session1 图库和 session2 查询（干净样本及同编号对抗
样本），用余弦最近邻得到 Rank-1，并给出每种规则独有的正确样本数。

在项目根目录运行：
    python scripts/explorations/compare_compcode_rules.py
    python scripts/explorations/compare_compcode_rules.py --attack pgd --epsilon 4
    python scripts/explorations/compare_compcode_rules.py --all-runs
    python scripts/explorations/compare_compcode_rules.py --attack pgd cw --epsilon 1 4
    python scripts/explorations/compare_compcode_rules.py --adv-root outputs/adv_repro
    python scripts/explorations/compare_compcode_rules.py --model vgg16 --batch-size 4
    python scripts/explorations/compare_compcode_rules.py --no-adv

默认对 resnet18 和 vgg16 两个模型、每个模型的全部攻击与预算（包括
CW-L2）运行；图库与干净查询只编码一次。``--model`` / ``--attack`` /
``--epsilon`` 都可重复或用空格分隔多个值，用于手动收窄条件；
``--all-runs`` 保留为强制全量的显式写法。

输出（默认 results/compcode_rule_ablation/）：
    paired_predictions.csv / summary.csv              两个模型的合并表
    paired_predictions_<模型>.csv / summary_<模型>.csv  每个模型单独保存
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from defense.gabor import (  # noqa: E402
    REAL_DOMINANCE,
    dominant_orientation,
    gabor_response,
    orientation_histogram,
)
from defense.identity_anchor import (  # noqa: E402
    DEFAULT_GRID,
    build_gabor_bank,
    gabor_descriptors,
)
from models.manager import select_device  # noqa: E402
from utils.attack_runs import (  # noqa: E402
    find_attack_runs,
    make_adv_dataset,
    make_pixel_dataset,
    run_label,
)

RULE_NAMES = ("magnitude_max", "magnitude_min", REAL_DOMINANCE)
DEFAULT_ATTACKS = ("pgd", "bim", "cw", "cw-l2", "apgd")
MODEL_NAMES = ("resnet18", "vgg16")


def encode(dataset, bank, device, batch_size, filter_chunk=8, check=False, desc=None):
    """返回三种规则的描述子 [N, 3, D] 与标签 [N]。

    ``gabor_response`` 只算一次复响应，幅值最大/最小和实部最小分别从
    ``abs()`` 和 ``real`` 得到，保证三种规则的输入完全相同。
    """
    vectors, targets = [], []
    loader = DataLoader(dataset, batch_size=batch_size)
    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device)
        response = gabor_response(images, bank, filter_chunk=filter_chunk)
        magnitude = response.abs()
        batch = []
        for signal, rule in (
            (magnitude, "max"),
            (magnitude, "min"),
            (response.real, "min"),
        ):
            codes = dominant_orientation(signal, bank, rule)
            histogram = orientation_histogram(codes, bank, grid=DEFAULT_GRID)
            batch.append(F.normalize(histogram.flatten(1), dim=1))
        if check:
            # 确保这里的三种实现与主流程的 gabor_descriptors 完全一致。
            torch.testing.assert_close(
                batch[0],
                gabor_descriptors(
                    images, bank, dominance="max", filter_chunk=filter_chunk
                ),
            )
            torch.testing.assert_close(
                batch[1],
                gabor_descriptors(
                    images, bank, dominance="min", filter_chunk=filter_chunk
                ),
            )
            torch.testing.assert_close(
                batch[2],
                gabor_descriptors(
                    images, bank, dominance=REAL_DOMINANCE, filter_chunk=filter_chunk
                ),
            )
        vectors.append(torch.stack(batch, dim=1).cpu())
        targets.append(labels)
    return torch.cat(vectors).to(device), torch.cat(targets).to(device)


def predict(queries, gallery, labels, chunk=512):
    """按规则分组做余弦最近邻，返回 [N, 2] 的预测标签。"""
    predictions = []
    for start in range(0, queries.shape[0], chunk):
        part = queries[start : start + chunk]
        scores = torch.einsum("nkd,mkd->nkm", part, gallery)  # [n, 2, Ng]
        predictions.append(labels[scores.argmax(2)])
    return torch.cat(predictions)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gallery-session", type=int, default=1, help="注册批次，默认 1"
    )
    parser.add_argument("--session", type=int, default=2, help="查询批次，默认 2")
    parser.add_argument(
        "--attack",
        action="extend",
        nargs="+",
        choices=DEFAULT_ATTACKS,
        help="对抗攻击名，可重复或空格分隔；默认全部",
    )
    parser.add_argument(
        "--model",
        action="extend",
        nargs="+",
        choices=MODEL_NAMES,
        help="生成对抗样本的模型目录，可传多个；默认两个模型都跑",
    )
    parser.add_argument(
        "--epsilon",
        action="extend",
        nargs="+",
        type=float,
        help="epsN 预算，可重复或空格分隔；默认全部",
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="强制枚举全部攻击/预算（已是默认；用于覆盖 --attack/--epsilon）",
    )
    parser.add_argument(
        "--adv-root", type=Path, help="对抗样本根目录，默认 outputs/adv"
    )
    parser.add_argument(
        "--no-adv", action="store_true", help="只比较干净查询，不读取对抗样本"
    )
    parser.add_argument(
        "--limit", type=int, help="查询集最多取 N 张（快速自检；正式实验不要设置）"
    )
    parser.add_argument(
        "--gallery-limit", type=int, help="图库最多取 N 张，默认与 --limit 相同"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="编码 Gabor 响应时的批量，默认 8"
    )
    parser.add_argument(
        "--filter-chunk",
        type=int,
        default=8,
        help="一次逆变换的滤波器数量，仅影响显存占用",
    )
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda[:编号]")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "results/compcode_rule_ablation",
        help="结果输出目录",
    )
    return parser.parse_args()


def gather_runs(adv_root, model, session, attacks, epsilons):
    """枚举一个模型下的攻击运行，按 session 目录去重。"""
    runs, seen = [], set()
    for attack in attacks:
        if epsilons:
            found = []
            for epsilon in epsilons:
                found.extend(
                    find_attack_runs(adv_root, model, attack, session, epsilon)
                )
        else:
            found = find_attack_runs(adv_root, model, attack, session, None)
        for run_dir, session_dir in found:
            key = session_dir.resolve()
            if key in seen:
                continue
            seen.add(key)
            runs.append((attack, run_dir, session_dir))
    return runs


def write_model_outputs(output, model, details, summary):
    """每个模型单独落一份结果，避免两个模型互相覆盖。"""
    pd.concat(details, ignore_index=True).to_csv(
        output / f"paired_predictions_{model}.csv", index=False
    )
    pd.DataFrame(summary).to_csv(
        output / f"summary_{model}.csv", index=False, float_format="%.5f"
    )


@torch.inference_mode()
def main():
    args = parse_args()
    device = select_device(args.device)
    bank = build_gabor_bank(224, device=device)
    models = args.model or list(MODEL_NAMES)

    print(
        f"设备 {device}；注册 session{args.gallery_session}，"
        f"查询 session{args.session}；模型 {' / '.join(models)}",
        flush=True,
    )
    gallery_limit = args.gallery_limit if args.gallery_limit is not None else args.limit
    gallery, gallery_labels = encode(
        make_pixel_dataset(args.gallery_session, limit=gallery_limit),
        bank,
        device,
        args.batch_size,
        args.filter_chunk,
        check=True,
        desc=f"图库 session{args.gallery_session}",
    )
    print(f"图库 {gallery.shape[0]} 张描述子，维度 {gallery.shape[2]}", flush=True)

    clean_dataset = make_pixel_dataset(args.session, limit=args.limit)
    clean_queries, clean_labels = encode(
        clean_dataset,
        bank,
        device,
        args.batch_size,
        args.filter_chunk,
        desc="clean",
    )
    clean_predictions = predict(clean_queries, gallery, gallery_labels)
    clean_frame = pd.DataFrame(
        {
            "condition": "clean",
            "sample": [path.stem for path, _ in clean_dataset.samples],
            "label": clean_labels.cpu().numpy(),
            RULE_NAMES[0]: clean_predictions[:, 0].cpu().numpy(),
            RULE_NAMES[1]: clean_predictions[:, 1].cpu().numpy(),
            RULE_NAMES[2]: clean_predictions[:, 2].cpu().numpy(),
        }
    )
    clean_correct = clean_predictions.eq(clean_labels[:, None])

    attacks, epsilons = [], None
    adv_root = args.adv_root or PROJECT / "outputs/adv"
    if not args.no_adv:
        if args.all_runs:
            attacks, epsilons = list(DEFAULT_ATTACKS), None
        else:
            attacks = args.attack or list(DEFAULT_ATTACKS)
            epsilons = args.epsilon

    args.output.mkdir(parents=True, exist_ok=True)
    all_details, all_summary = [], []
    total_adv = 0

    for model in models:
        print(f"\n=== {model} ===", flush=True)
        model_details, model_summary = [], []

        clean = clean_frame.copy()
        clean.insert(0, "model", model)
        model_details.append(clean)
        model_summary.append(
            {
                "condition": "clean",
                "images": len(clean_dataset),
                **{
                    rule: clean_correct[:, index].float().mean().mul(100).item()
                    for index, rule in enumerate(RULE_NAMES)
                },
                "only_magnitude_max": int(
                    (
                        clean_correct[:, 0]
                        & ~clean_correct[:, 1]
                        & ~clean_correct[:, 2]
                    ).sum()
                ),
                "only_magnitude_min": int(
                    (
                        ~clean_correct[:, 0]
                        & clean_correct[:, 1]
                        & ~clean_correct[:, 2]
                    ).sum()
                ),
                "only_real_min": int(
                    (
                        ~clean_correct[:, 0]
                        & ~clean_correct[:, 1]
                        & clean_correct[:, 2]
                    ).sum()
                ),
                "real_min_only_vs_max": int(
                    (clean_correct[:, 2] & ~clean_correct[:, 0]).sum()
                ),
                "max_only_vs_real_min": int(
                    (clean_correct[:, 0] & ~clean_correct[:, 2]).sum()
                ),
                "model": model,
                "attack": "clean",
                "run": "clean",
                "label": "干净",
            }
        )

        runs = []
        if not args.no_adv:
            runs = gather_runs(adv_root, model, args.session, attacks, epsilons)
            if not runs:
                print(
                    f"  警告：{adv_root}/{model} 下没有匹配的攻击运行，"
                    f"只保存干净结果。",
                    flush=True,
                )

        for attack, run_dir, session_dir in runs:
            name = f"{attack}_{model}_{run_dir.name}"
            dataset = make_adv_dataset(clean_dataset, session_dir)
            print(f"编码 {name}（{len(dataset)} 张）", flush=True)
            queries, labels = encode(
                dataset,
                bank,
                device,
                args.batch_size,
                args.filter_chunk,
                desc=f"{model} {name}",
            )
            predictions = predict(queries, gallery, gallery_labels)
            correct = predictions.eq(labels[:, None])
            frame = pd.DataFrame(
                {
                    "condition": name,
                    "sample": [path.stem for path, _ in dataset.samples],
                    "label": labels.cpu().numpy(),
                    RULE_NAMES[0]: predictions[:, 0].cpu().numpy(),
                    RULE_NAMES[1]: predictions[:, 1].cpu().numpy(),
                    RULE_NAMES[2]: predictions[:, 2].cpu().numpy(),
                }
            )
            frame.insert(0, "model", model)
            model_details.append(frame)
            row = {
                "condition": name,
                "images": len(dataset),
                **{
                    rule: correct[:, index].float().mean().mul(100).item()
                    for index, rule in enumerate(RULE_NAMES)
                },
                "only_magnitude_max": int(
                    (correct[:, 0] & ~correct[:, 1] & ~correct[:, 2]).sum()
                ),
                "only_magnitude_min": int(
                    (~correct[:, 0] & correct[:, 1] & ~correct[:, 2]).sum()
                ),
                "only_real_min": int(
                    (~correct[:, 0] & ~correct[:, 1] & correct[:, 2]).sum()
                ),
                "real_min_only_vs_max": int(
                    (correct[:, 2] & ~correct[:, 0]).sum()
                ),
                "max_only_vs_real_min": int(
                    (correct[:, 0] & ~correct[:, 2]).sum()
                ),
                "model": model,
                "attack": attack,
                "run": run_dir.name,
                "label": run_label(attack, run_dir, session_dir),
            }
            model_summary.append(row)
            # print(row, flush=True)
            total_adv += 1

        write_model_outputs(args.output, model, model_details, model_summary)
        all_details.extend(model_details)
        all_summary.extend(model_summary)

    pd.concat(all_details, ignore_index=True).to_csv(
        args.output / "paired_predictions.csv", index=False
    )
    pd.DataFrame(all_summary).to_csv(
        args.output / "summary.csv", index=False, float_format="%.5f"
    )
    if not args.no_adv and total_adv == 0:
        raise SystemExit(
            f"模型 {', '.join(models)} 在 {adv_root} 下都没有找到匹配的攻击运行"
        )
    print(f"结果写入 {args.output}（合并表 + 每个模型的单独表）")


if __name__ == "__main__":
    main()
