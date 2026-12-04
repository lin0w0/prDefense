"""与 Zhang 等（2017）CR_CompCode 原方法的配对对照。

在项目根目录运行。按作者发布的 MATLAB 参数（``learn_from/CR_CompCode``）
提取论文描述子，并读取已保存的对抗样本；本脚本不生成攻击。
"""
import argparse
from pathlib import Path
import sys

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Grayscale, Resize, ToTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import PalmprintDataset  # noqa: E402
from defense.features import EmbeddingExtractor, final_classifier  # noqa: E402
from defense.identity_anchor import (  # noqa: E402
    DEFAULT_DOMINANCE, build_gabor_bank, correct_features, gabor_descriptors,
)
from models.manager import load_pretrained, select_device  # noqa: E402
from utils.attack_runs import (  # noqa: E402
    PIXEL_TRANSFORM, make_adv_dataset, make_pixel_dataset,
)
from utils.features import normalize_images  # noqa: E402

# 预测时的查询分块大小；沿用生成现有汇总表时的取值，便于逐样本复现。
PREDICT_CHUNK = 96


def paper_filters(device):
    axis = torch.arange(-17, 18, dtype=torch.float64, device=device)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    disk = x.square() + y.square() <= 17 ** 2
    kernels = []
    for theta in torch.arange(6, dtype=axis.dtype, device=device) * (torch.pi / 6):
        along = x * theta.cos() + y * theta.sin()
        across = -x * theta.sin() + y * theta.cos()
        gaussian = torch.exp(-0.5 * ((along / 4.85).square() +
                                     (across / (4.85 * 1.92)).square()))
        kernel = gaussian * torch.cos((2 * torch.pi / 14.1) * along)
        kernels.append((kernel - kernel[disk].mean()) * disk)
    return torch.fft.rfft2(torch.stack(kernels), s=(162, 162))


def paper_features(images, filters):
    # 与 CompeteCode.m 一致：零填充下的线性卷积。
    spectrum = torch.fft.rfft2(images.double(), s=(162, 162))
    response = torch.fft.irfft2(spectrum * filters, s=(162, 162))
    codes = response[:, :, 17:145, 17:145].argmin(1)
    # createCCFeature.m 去掉一像素边缘，再按 9×9 个块统计直方图。
    patches = codes[:, 1:127, 1:127].reshape(-1, 9, 14, 9, 14)
    hist = torch.stack([(patches == k).sum((2, 4)) for k in range(6)], dim=-1)
    return F.normalize(hist.flatten(1).double(), dim=1)


class Matchers:
    def __init__(self, gallery, labels):
        order = labels.argsort(stable=True)
        self.labels = labels[order]
        self.gallery = gallery[order]
        self.classes, counts = self.labels.unique_consecutive(return_counts=True)
        if not counts.eq(counts[0]).all():
            raise ValueError('This benchmark requires equal gallery sizes per palm')
        d = self.gallery.double()
        # (A^T A + lambda I)^-1 A^T = A^T (A A^T + lambda I)^-1.
        gram = d.T @ d
        gram.diagonal().add_(1.35)
        self.projection = torch.linalg.solve(gram, d.T)
        self.groups = d.reshape(len(counts), int(counts[0]), -1)
        self.class_grams = self.groups @ self.groups.transpose(1, 2)

    def predict(self, queries):
        queries = F.normalize(queries, dim=1)
        cosine = queries @ self.gallery.T
        nearest = self.labels[cosine.argmax(1)]
        weights = (queries.double() @ self.projection).reshape(len(queries), *self.groups.shape[:2])
        # Expand ||y - A_i x_i||^2. The omitted ||y||^2 is common to all classes.
        cross = (queries.double() @ self.groups.flatten(0, 1).T).reshape_as(weights)
        residual = (weights * (torch.einsum('bci,cij->bcj', weights, self.class_grams)
                               - 2 * cross)).sum(-1)
        return nearest, self.classes[residual.argmin(1)]


def extract(dataset, extractor, bank, filters, batch_size, shared_roi=False):
    paper_input = Compose([Resize((128, 128)), Grayscale(), ToTensor()])
    resize_to_paper = Resize((128, 128))

    def both(image):
        current_image = resize_to_paper(image) if shared_roi else image
        return paper_input(image), PIXEL_TRANSFORM(current_image)
    loader = DataLoader(PalmprintDataset(dataset.samples, both), batch_size=batch_size)
    device = filters.device
    accumulated = [[], [], [], []]
    for (native, current), labels in loader:
        current = current.to(device)
        values = (paper_features(native.to(device), filters),
                  gabor_descriptors(current, bank, dominance=DEFAULT_DOMINANCE),
                  extractor(normalize_images(current)), labels)
        for parts, value in zip(accumulated, values):
            parts.append(value.cpu())
    return [torch.cat(parts).to(device) for parts in accumulated]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='resnet18', choices=['resnet18', 'vgg16'],
                        help='生成对抗样本的模型，默认 resnet18')
    parser.add_argument('--all-runs', action='store_true',
                        help='遍历该模型所有归档的 session2 运行，包括 CW-L2')
    parser.add_argument('--epsilon', default=4, type=int,
                        help='epsN 预算（1/255），默认 4')
    parser.add_argument('--attacks', nargs='*', default=['cw', 'pgd', 'bim', 'apgd'],
                        help='未使用 --all-runs 时评估的攻击，默认全部四种')
    parser.add_argument('--batch-size', type=int, default=12,
                        help='读取图像与分批预测的批量，默认 12')
    parser.add_argument('--shared-roi', action='store_true',
                        help='两条管线先共用同一 128px ROI，再各自做原生预处理')
    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/cr_compcode',
                        help='结果输出目录')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = select_device(args.device)
    model, _ = load_pretrained(args.model, device=device)
    model.eval()
    bank = build_gabor_bank(224, device=device)
    filters = paper_filters(device)
    out = args.output / (f'{args.model}_all' if args.all_runs else f'{args.model}_eps{args.epsilon}')
    if args.shared_roi:
        out = out / 'shared_roi'
    out.mkdir(parents=True, exist_ok=True)
    clean = make_pixel_dataset(2)
    conditions = {'clean': clean}
    attack_root = ROOT / 'outputs/adv'
    if args.all_runs:
        for directory in sorted(attack_root.glob(f'*/{args.model}/*/session2')):
            attack = directory.parents[2].name
            name = f'{attack}_{directory.parent.name}'
            conditions[name] = make_adv_dataset(clean, directory)
    else:
        for attack in args.attacks:
            directory = attack_root / attack / args.model / f'eps{args.epsilon}/session2'
            conditions[attack] = make_adv_dataset(clean, directory)
    rows = []
    details = []
    with EmbeddingExtractor(model) as extractor:
        print('Encoding gallery', flush=True)
        paper, current, emb, labels = extract(
            make_pixel_dataset(1), extractor, bank, filters, args.batch_size)
        paper_match, current_match = Matchers(paper, labels), Matchers(current, labels)
        ids, inverse = labels.unique(return_inverse=True)
        prototypes = emb.new_zeros(len(ids), emb.shape[1])
        prototypes.index_add_(0, inverse, F.normalize(emb, dim=1))
        prototypes = F.normalize(prototypes, dim=1)
        head = final_classifier(model)
        for name, dataset in conditions.items():
            print('Encoding', name, flush=True)
            paper, current, emb, labels = extract(
                dataset, extractor, bank, filters, args.batch_size, args.shared_roi)
            preds = {key: [] for key in (
                'paper_cos', 'paper_crc', 'current_cos', 'current_crc',
                'current_final', 'crc_final', 'cnn_raw')}
            chunks = zip(paper.split(PREDICT_CHUNK), current.split(PREDICT_CHUNK),
                         emb.split(PREDICT_CHUNK))
            for paper_part, current_part, emb_part in chunks:
                paper_cos, paper_crc = paper_match.predict(paper_part)
                current_cos, current_crc = current_match.predict(current_part)
                final = head(correct_features(
                    emb_part, prototypes[torch.searchsorted(ids, current_cos)],
                    alpha=0.75)).argmax(1)
                crc_final = head(correct_features(
                    emb_part, prototypes[torch.searchsorted(ids, current_crc)],
                    alpha=0.75)).argmax(1)
                raw = head(emb_part).argmax(1)
                for dest, value in zip(preds.values(), (
                        paper_cos, paper_crc, current_cos, current_crc,
                        final, crc_final, raw)):
                    dest.append(value.cpu())
            frame = pd.DataFrame({k: torch.cat(v).numpy() for k, v in preds.items()})
            frame.insert(0, 'label', labels.cpu().numpy())
            frame.insert(0, 'sample', [path.stem for path, _ in dataset.samples])
            frame.insert(0, 'condition', name)
            details.append(frame)
            correct = frame[list(preds)].eq(frame.label, axis=0)
            row = {'condition': name, 'n': len(frame),
                   **{method: int(correct[method].sum()) for method in preds},
                   'only_paper': int((correct.paper_crc & ~correct.current_final).sum()),
                   'only_current': int((correct.current_final & ~correct.paper_crc).sum())}
            rows.append(row)
            print(row, flush=True)
            pd.concat(details, ignore_index=True).to_csv(out / 'paired_predictions.csv', index=False)
            pd.DataFrame(rows).to_csv(out / 'correct_counts.csv', index=False)


if __name__ == '__main__':
    main()
