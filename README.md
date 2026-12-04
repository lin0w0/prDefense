# prDefense

研究掌纹识别模型（ResNet-18 / VGG-16）在推理阶段的对抗防御。当前主线方法是
**Gabor 身份锚点 + 深度原型修正**：用对扰动更稳定的多尺度 Gabor 方向特征检索
身份，再用该身份的深度特征原型修正受扰的 CNN 特征方向，最后由原分类头重新预测。
方法细节见 [Gabor 身份锚点 + 深度原型修正](#gabor-身份锚点--深度原型修正当前方法)。

## 项目结构

```text
prDefense/
├── attacks/                     # PGD / BIM / CW / APGD 无目标攻击
├── configs/                     # 模型登记、评估与攻击参数
├── data/                        # 同济掌纹数据加载
├── defense/
│   ├── identity_anchor.py       # 当前方法：注册、检索、原型修正
│   ├── contrastive_purification.py  # 实验分支：Gabor 身份锚点对比净化
│   ├── gabor.py                 # 多尺度多方向 Gabor 滤波器组与方向码
│   ├── guided.py                # Gabor 引导滤波（探索基线）
│   ├── features.py              # 分类层前的嵌入提取
│   ├── lowpass.py               # 频域低通
│   └── spectral.py              # 频谱梯度图（SGM）
├── evaluations/                 # 识别率与汇总指标
├── models/                      # 网络结构与权重加载
├── scripts/
│   ├── evaluate.py              # 模型识别率复现
│   ├── generate_adv.py          # 对抗样本生成
│   ├── evaluate_anchor_correction.py   # 当前方法评估
│   ├── evaluate_contrastive_purification.py  # 对比净化实验评估
│   ├── compare_cr_compcode.py   # 与 CR_CompCode 原方法的配对对照
│   ├── summarize_cr_compcode.py # 对照实验汇总与配对区间
│   ├── plot_anchor_sensitivity.py   # 原型权重灵敏度热图
│   ├── visualize_gabor_process.py   # Gabor 处理过程可视化（干净 vs 对抗）
│   └── explorations/            # 第一阶段探索脚本（历史分析用）
├── tests/                       # 模块自检（unittest）
├── utils/                       # 特征与对抗样本发现工具
├── requirements.txt
└── README.md
```

`scripts/` 只保留日常入口；论文需要的基线（Gabor 引导滤波、低通）和关键分析
（Gabor 稳定性、特征几何、频谱）保留在 `scripts/explorations/`，不参与当前
方法的推理路径。其余历史探索脚本已从主分支移除。

## 已训练模型

两个模型的权重放在 `models/train_weights`，并在 `configs/default.yaml` 中登记：

| 名称 | 网络 | 权重 | 训练记录 |
| --- | --- | --- | --- |
| `resnet18` | ResNet-18 | `models/train_weights/ResNet-18/best_model.pth` | 98.62% |
| `vgg16` | VGG-16 | `models/train_weights/VGG-16/best_model.pth` | 86.03% |

均为同济掌纹 600 类：session1 训练、session2 验证。`models/loader.py` 按权重中的 `config.model` 或参数名重建网络，`models/manager.py` 负责按名称解析路径和选择设备。

## 环境

```powershell
D:/code/envs/prDefense/python.exe -m pip install -r requirements.txt
```

## 评估

数据放在 `data/resources/Tongji/ROI/session{1,2}`，默认评估 session2（与训练时的验证批次一致）：

```powershell
python scripts/evaluate.py                    # 评估两个模型
python scripts/evaluate.py --model resnet18   # 只评估一个
python scripts/evaluate.py --session 1        # 评估训练批次
python scripts/evaluate.py --limit 100        # 只取前 100 张图快速自检
python scripts/evaluate.py --num-workers 4    # 加快图片读取
```

脚本打印单张 Top-1/Top-5 和同一只手掌 10 张图平均概率的融合识别率，并用 pandas 把一行一个模型的结果表写入 `results/evaluate/session<批次>-<时间>.csv`（UTF-8 BOM，Excel 可直接打开）。

## 对抗样本生成

`attacks/` 提供四种无目标攻击（CW 含 L∞ / L2 两个版本），统一在 `[0, 1]` 灰度像素空间工作，模型所需的 ImageNet 归一化由包装层完成：

| 名称 | 范数 | 说明 |
| --- | --- | --- |
| `pgd` | L∞ | 随机起点 + 交叉熵梯度上升，投影回 epsilon 球 |
| `bim` | L∞ | I-FGSM，从原图逐步累加梯度符号 |
| `cw` | L∞ | 默认 CW：在 epsilon 球内最大化 CW 边界损失 |
| `cw-l2` | L2 | 论文原始形式：tanh 空间 + Adam，不使用 epsilon |
| `apgd` | L∞ | Auto-PGD（APGD-CE），自适应步长与最优解跟踪 |

```powershell
python scripts/generate_adv.py --attack cw --model resnet18 --epsilon 4
python scripts/generate_adv.py --attack cw-l2 --model vgg16 --c 1 --steps 50
python scripts/generate_adv.py --attack pgd --model resnet18 --epsilon 4
python scripts/generate_adv.py --attack apgd --model resnet18 --steps 30
```

`--epsilon`、`--alpha` 的单位是 1/255（`--epsilon 4` 即 4/255），不传时读取 `configs/default.yaml` 的 `attacks` 段。结果保存在 `outputs/adv/<攻击>/<模型>/<强度>/session<批次>/`：对抗样本为 PNG（与原图同名），同目录的 `metadata.csv` 记录逐图原标签、干净/对抗预测、是否成功和 L∞ 扰动，`run_info.json` 与 `summary.csv` 记录本次参数和汇总指标。

同一模型、强度和批次需要重复生成时，用 `--output` 指定新的输出根目录。锚点评估用 `--adv-root` 选择对应的输出根目录。

汇总指标有两种口径，不要混用：

- `attack_success_pct`（条件 ASR）：分母是干净预测正确的图片数，分子要求干净预测正确且对抗预测错误；原本模型就分错的图片不计入分子，也不计入分母。
- `all_misclassified_pct`：全样本口径，分母是全部图片，包含原本就分错的图片。`adv_top1_pct` 同样按全部样本统计，因此不能把 `100 - adv_top1_pct` 当作攻击成功率。

已经生成过的结果不需要重新跑攻击：本地保留的 `utils/backfill_metrics.py` 会从
`metadata.csv` 重算并写回每次运行的 `summary.csv` 与 `run_info.json`；加
`--combined` 会再生成 `outputs/adv/all_runs.csv` 横向汇总表，`--dry-run`
只检查不写文件。该脚本是开发期工具，未纳入版本跟踪。

## Gabor 处理过程可视化

`scripts/visualize_gabor_process.py` 取同一编号的干净图与 `outputs/adv` 对抗图，
逐级展示 Gabor 推理路径，并给出 N 对样本的分尺度统计：

```powershell
python scripts/visualize_gabor_process.py                    # 默认 cw / resnet18 / 最大 ε，64 对样本
python scripts/visualize_gabor_process.py --attack pgd --model vgg16 --epsilon 4
python scripts/visualize_gabor_process.py --sample 00003 --num-samples 128
python scripts/visualize_gabor_process.py --attack cw-l2      # 唯一一次非 eps 运行时自动选中
```

输出到 `results/gabor_visualization/<攻击>_<模型>_<强度>_session<批次>/`：

| 文件 | 内容 |
| --- | --- |
| `01_gabor_filterbank.png/pdf` | 逐尺度 × 6 方向的解析响应，每行左侧干净、右侧对抗 |
| `02_gabor_views.png/pdf` | 多尺度方向能量视图及绝对差异，标注响应相关与能量比 |
| `03_orientation_codes.png/pdf` | 竞争方向码与编码变化图，标注一致率和平均角度误差 |
| `04_guided_output.png/pdf` | 单尺度与多尺度 Gabor 引导滤波输出，标注残余扰动 |
| `05_statistics.png/pdf` | N 对样本的分尺度曲线与尺度 × 方向热图 |
| `metrics.csv` / `run_info.json` | 逐图逐尺度指标与运行参数 |

方向码默认使用 `real_min`，逐尺度选择有符号实部响应最小的方向。`max` 和 `min` 分别选择最大和最小幅值。展示用的 Gabor 视图逐图归一化到 `[0, 1]`，相关与能量比
则使用未归一化的解析幅度计算；滤波器组图按每个滤波器自身的 99.5 分位归一化，
色标不能跨滤波器比较。

## Gabor 身份锚点 + 深度原型修正（当前方法）

### 动机

实验发现：对抗扰动足以让 ResNet-18 把掌纹认错，但同一张图的多尺度 Gabor
方向特征仍可能保留足够的身份信息；而深度特征在受扰后方向会偏移，长度本身
不是主要问题。因此用 Gabor 特征找“这张图最像哪个已注册身份”，再用该身份的
干净深度原型把受扰特征的方向拉回去。

![注册、检索身份、选择原型及修正分类的推理流程](docs/figures/anchor_pipeline_ai.png)

图中掌纹为 AI 生成的流程示意素材，示意图对应历史幅值最大配置。

### 与 Zhang 等（2017）CR_CompCode 的配对对照

[作者主页](https://cslinzhang.github.io/ContactlessPalm/)提供 MATLAB 原版，本地入口为
`learn_from/CR_CompCode/main.m`。`scripts/compare_cr_compcode.py` 按原版参数提取
128×128 ROI 的六向实部最小方向码，在中心 126×126 区域统计 9×9 个块的直方图。
每块边长 14 像素；拼接并归一化后得到 486 维描述子。CRC_RLS 正则系数为 1.35，
按身份比较平方重建残差。对照实验交叉使用论文和项目描述子、CRC 和余弦最近邻，
并计算项目当前默认的深度原型修正结果。项目描述子使用当前默认的 `real_min`
实部最小判决（规则选择见[竞争规则选择](#竞争规则选择)）。

```powershell
python scripts/compare_cr_compcode.py
python scripts/compare_cr_compcode.py --shared-roi
```

默认使用 session1 全部 6,000 张图注册，查询 session2 全部 6,000 张图及同编号的
ResNet-18 受扰图（ε=4/255）。下表为默认输入流程的 Rank-1（%）。

| 查询集 | 论文特征 + 余弦 | 论文特征 + CRC（原方法） | 项目特征 + 余弦 | 项目特征 + CRC | 项目最终分类（α=0.75） |
|---|---:|---:|---:|---:|---:|
| 干净 | 98.37 | 98.78 | 99.48 | 99.88 | 99.48 |
| CW | 98.37 | 98.87 | 99.18 | 99.68 | 99.18 |
| PGD | 98.22 | 98.57 | 97.17 | 98.68 | 97.17 |
| BIM | 98.23 | 98.68 | 98.47 | 99.38 | 98.47 |
| APGD | 98.17 | 98.42 | 95.87 | 98.40 | 95.87 |

原始 ROI 是 128×128，已保存的受扰图是 224×224。默认运行按各自方法的输入尺寸处理；
`--shared-roi` 将同一 128×128 输入交给两条管线，项目管线再升采样到 224×224。
输出目录 `results/cr_compcode/resnet18_eps4/` 和其 `shared_roi/` 子目录各保存
逐图预测与正确识别数。上述攻击样本由源 CNN 生成。
统一 ROI 后，项目最终分类在干净、CW、PGD、BIM、APGD 上分别正确识别
5,969、5,955、5,837、5,902、5,769 张。论文方法的逐图预测与默认运行一致。
PGD 和 APGD 上的差距在控制输入分辨率后仍然存在。

#### 完整模型与攻击条件验证

```powershell
foreach ($model in 'resnet18','vgg16') {
    python scripts/compare_cr_compcode.py --model $model --all-runs
    python scripts/compare_cr_compcode.py --model $model --all-runs --shared-roi
}
python scripts/summarize_cr_compcode.py
```

`--all-runs` 枚举该模型所有归档的 session2 样本目录。每个条件的
`current_final` 和 `crc_final` 都实际经过原型修正（α=0.75）和对应 CNN 的分类头。
`cnn_raw` 为相同输入的未修正分类。`results/cr_compcode/full_rank1_pct.csv` 汇总
所有方法的百分比；`full_paired_differences.csv` 给出配对净差（百分点）、仅一方正确
的样本数及按手掌重采样的 95% 区间。两份输入协议分开统计。受扰平均值对各条件等权，
重复出现的同一手掌在每次 bootstrap 中共同抽取。

默认输入下，两个模型的 18 个受扰条件等权平均，论文方法为 **98.74%**，
当前余弦锚点最终分类为 **98.56%**，当前特征 + CRC 锚点最终分类为 **99.43%**。
后者相对当前方法净多识别对 941 个查询条件实例，平均提高 0.87 个百分点
（按手掌配对 bootstrap 的 95% 区间为 0.51 至 1.28）。相对论文方法提高
0.69 个百分点（0.17 至 1.28）。在 APGD ε=4/255 上，论文方法分别多识别对
1 张（ResNet-18）和 19 张（VGG-16）。统一 128×128 ROI 后，三者受扰平均值依次为
98.74%、98.57%、99.46%。这些数值来自已有 CNN 攻击样本上的配对比较。

### 注册阶段

对 session1 的每张干净掌纹同时提取两种表示：

- **Gabor 描述子**：多尺度、多方向竞争方向码（默认 `real_min`，采用经典 CompCode 的实部最小判决，λ=4/6/8/12/16/24、
  6 方向）按 4×4 分块统计方向直方图，拼接后逐图 L2 归一化。逐张保留，用于检索；
- **深度原型**：冻结 CNN 分类层之前的嵌入向量。同一身份的向量先逐图 L2
  归一化，再求均值并重新归一化，得到该身份的单位原型 \(p_c\)。

Gabor 描述子与 CNN 向量不在同一空间，二者通过“注册身份”关联，因此不需要
直接比较两种特征。

### 竞争规则选择

方向码的“竞争”步骤有三种候选实现：早期默认的幅值最大（`max`）、幅值最小
（`min`），以及经典 CompCode 的有符号实部最小（`real_min`）。三者在同一批
session1→session2 配对查询上的全量 Rank-1（%）如下；干净查询与模型无关，
受扰均值为两个模型、9 个攻击条件共 18 个条件的等权平均：

| 规则 | 干净 | 18 个受扰条件均值 | ResNet APGD ε=4 | VGG APGD ε=4 |
| --- | ---: | ---: | ---: | ---: |
| `max` | 99.07 | 96.86 | 91.03 | 91.48 |
| `min` | 97.38 | 95.11 | 89.07 | 90.73 |
| `real_min` | **99.48** | **98.56** | **95.87** | **96.23** |

`real_min` 在全部受扰条件和干净查询上都取得最高 Rank-1。以两两配对口径
看，干净查询上 `real_min` 比 `max` 多识别对 34 张、少 9 张；ResNet-18
CW ε=4 上多 44 张、少 16 张。18 个受扰条件合计，`real_min` 相对 `max`
多 2,145 个正确样本、少 309 个。因此身份锚点默认使用 `real_min`，
`max` / `min` 保留为消融对照：

```powershell
python scripts/explorations/compare_compcode_rules.py --output results/compcode_rule_ablation/all_both
python scripts/explorations/compare_compcode_rules.py --model resnet18 --output results/compcode_rule_ablation/all_resnet18
python scripts/explorations/compare_compcode_rules.py --model vgg16 --output results/compcode_rule_ablation/all_vgg16
python scripts/explorations/compare_compcode_rules.py --attack cw --epsilon 4 --output results/compcode_rule_ablation/cw_both
```

脚本默认对 **resnet18 和 vgg16 两个模型**、每个模型的**全部攻击和全部预算**
（包括 CW-L2）运行；图库和干净查询只编码一次。用 `--model` / `--attack` /
`--epsilon` 收窄条件，三者都接受多个值，例如
`--model resnet18 --attack pgd cw --epsilon 1 4`。`--all-runs` 仍可作为
强制全量的显式写法。每个模型单独写
`summary_<模型>.csv` / `paired_predictions_<模型>.csv`，另有一份合并的
`summary.csv` / `paired_predictions.csv`。不同运行请用 `--output` 分目录保存；
脚本每次会覆盖目标目录里的同名文件。

### 测试与修正

对查询图同时提取 Gabor 描述子和深度特征 \(z\)。Gabor 描述子与注册图做余弦
匹配，取得分最高的身份作为锚点 \(c^\*\)，取该身份的原型 \(p=p_{c^\*}\)。只调整
特征方向、保留原长度：

\[
z_{\mathrm{corr}}
=\|z\|_2\,
\frac{(1-\alpha)\hat z+\alpha p}
     {\|(1-\alpha)\hat z+\alpha p\|_2},
\qquad \hat z=\frac{z}{\|z\|_2}.
\]

修正后的向量送入原分类头重新预测。整个过程不更新 CNN 参数，推理时不需要
攻击类型、扰动预算、真实身份或攻击前的干净图。\(\alpha=0\) 退化为原始特征，
\(\alpha=1\) 只保留原型方向而沿用查询特征的长度。主实验按经验取
\(\alpha=0.75\)，两个模型在所有测试条件下均使用该值。灵敏度分析比较了
\(\alpha\in\{0,0.25,0.5,0.75,1\}\) 时干净样本和各攻击条件下的单张 Top-1。

### 运行

```powershell
python scripts/evaluate_anchor_correction.py
python scripts/evaluate_anchor_correction.py --model resnet18 --attack cw --epsilon 4
python scripts/evaluate_anchor_correction.py --sweep-alphas
python scripts/evaluate_anchor_correction.py --no-attacks --per-image
python scripts/evaluate_anchor_correction.py --limit 600 --balance-classes --gallery-limit 600 --gallery-balance-classes
```

默认用 session1 全部 6000 张注册，评估 session2 的干净样本与 `outputs/adv`
中的全部攻击运行。`--alpha` 可重复指定；`--sweep-alphas` 追加
0 / 0.25 / 0.5 / 0.75 / 1 的扫描。`--gallery-limit` 只用于快速自检，
正式实验不要设置。

### 输出与指标

结果写入 `results/anchor_correction/`：

- `session<批次>_<时间>_results.csv`：一行一个「条件 × alpha × 模型」；
- `_table.csv`：按条件汇总的宽表，含原始、锚点、各 alpha 修正和 oracle 上界；
- `_per_image.csv`：逐图明细（`--per-image`）；
- `_run_info.json`：Gabor、alpha、注册/查询集与方法定义。

主要指标：

| 指标 | 含义 |
| --- | --- |
| `baseline_top1_pct` | 对抗样本不修正时的 Top-1 |
| `anchor_top1_pct` | Gabor 余弦检索找到正确身份的比例 |
| `corrected_top1_pct` | 用检索身份原型修正后的 Top-1 |
| `corrected_given_anchor_top1_pct` | 只在锚点正确的样本上统计的修正 Top-1 |
| `oracle_top1_pct` | 用真实标签原型修正的 Top-1，仅作诊断上界，部署不可用；未注册身份不计入，有效样本数见 `oracle_images` |
| `cosine_before_mean` / `cosine_after_mean` | 修正前后特征与锚点原型的余弦 |
| `feature_norm_mean` | 修正前后保持不变的深度特征 L2 长度 |
| `group_top1_pct` | 同一手掌 10 张图平均概率的融合识别率（样本成组时） |

以下全量结果及灵敏度图来自当前默认 `--gabor-dominance real_min` 实验
（6000 张注册、6000 张查询，\(\alpha=0.75\)，单张 Top-1，%）：

| 条件 | ResNet 原始 | ResNet 锚点 | ResNet 修正 | VGG 原始 | VGG 锚点 | VGG 修正 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 干净 | 98.62 | 99.48 | 99.48 | 86.03 | 99.48 | 99.48 |
| PGD ε=1 | 0.00 | 99.22 | 99.22 | 0.53 | 99.18 | 99.18 |
| PGD ε=4 | 0.00 | 97.17 | 97.17 | 0.20 | 97.07 | 97.07 |
| BIM ε=1 | 0.00 | 99.27 | 99.27 | 0.55 | 99.22 | 99.22 |
| BIM ε=4 | 0.00 | 98.47 | 98.47 | 0.55 | 97.85 | 97.85 |
| CW ε=1 | 16.37 | 99.47 | 99.47 | 6.50 | 99.43 | 99.43 |
| CW ε=4 | 0.47 | 99.18 | 99.18 | 0.38 | 99.23 | 99.23 |
| CW-L2 | 0.02 | 99.35 | 99.35 | 0.00 | 99.30 | 99.30 |
| APGD ε=1 | 0.00 | 99.23 | 99.23 | 0.38 | 99.30 | 99.30 |
| APGD ε=4 | 0.00 | 95.87 | 95.87 | 0.15 | 96.23 | 96.23 |

读取自 `results/anchor_correction/session2_20261204_022435_results.csv`
（本地结果目录不纳入版本跟踪）。历史 `max` 运行保留在
`session2_20261202_234355_results.csv` 作为规则对照。几点解读：

- \(\alpha=0.75\) 时，修正 Top-1 在所有条件上等于 Gabor 锚点 Top-1；
  oracle（真实标签原型）全部为 100%。这说明分类头会把原型方向稳定映射到
  对应身份，较大 \(\alpha\) 下修正实际上是把预测“路由”到检索身份，方法
  上限由 Gabor 检索 Rank-1 决定。锚点正确时，修正 Top-1 为 100%。
- \(\alpha=0.25\) 保留更多原 CNN 证据：ResNet-18 干净 99.70%、CW ε=1
  99.48%、CW ε=4 86.52%；但对 PGD/BIM/APGD 几乎无效。\(\alpha=0.5\)
  时 VGG-16 明显恢复（PGD ε=4 81.42%、APGD ε=4 87.73%），ResNet-18
  仍偏低（8.72%、6.67%）。\(\alpha\) 控制的是“干净/弱攻击准确率”与
  “强攻击鲁棒性”的取舍，不是单调的越大越好。
- 同一手掌 10 张图平均概率的融合识别率在 \(\alpha=0.75\) 下更高：
  ResNet-18 的攻击条件为 98.17–99.83%，VGG-16 为 98.50–99.83%；
  例如 APGD ε=4 为 98.17% / 98.50%。
- 修正后特征与锚点原型的余弦从原始的 0.44–0.90 升到约 0.97–0.99，
  特征 L2 长度保持不变。

### 设计证据链

方法由一组逐步收紧的设计决策组成。一句话论证是：对抗扰动让 CNN 的类别
证据沿特征方向漂移，但大尺度 Gabor 方向码仍保留身份；因此先用 Gabor 检索
确定身份，再把深度特征方向拉回该身份原型，最后由原分类头复判。下表把
“观察到什么 → 因此怎么设计 → 证据在哪”串起来；除特别说明外，数字均为
session1 注册、session2 查询、6000 张图库 / 6000 张查询、单张 Top-1（%）。

| 环节 | 观察 | 设计决策 | 复现入口 | 关键证据 |
| --- | --- | --- | --- | --- |
| 1. 攻击确实破坏 CNN | PGD/BIM/APGD ε=4 下两模型 Top-1 降到 0.00–0.55%，CW ε=4 为 0.47 / 0.38% | 需要推理期防御 | `scripts/evaluate.py`、`scripts/generate_adv.py` | 主表“原始”列 |
| 2. 损伤主要在特征方向 | 干净→APGD ε=4，查询特征与身份原型的余弦从 0.90 / 0.84 降到 0.44 / 0.50；用真实身份原型校正方向、保留受扰查询自身的长度，Top-1 为 100% | 只修正方向，保留查询特征长度 | `scripts/evaluate_anchor_correction.py` | `oracle_top1_pct`、`cosine_before/after_mean` |
| 3. Gabor 方向码保留身份 | 多尺度联合方向码在 APGD ε=4 下仍有 95.88 / 96.30% Rank-1；PGD ε=4 为 97.17 / 97.05%，CW ε=4 为 99.17 / 99.22%；相对干净最多下降 3.6 个百分点 | 用 Gabor 方向码而不是受扰 CNN 特征检索身份 | `scripts/explorations/analyze_gabor_robustness.py` | `results/gabor_robustness/session2_real_min_20261204_004927_identity.csv` |
| 4. 大尺度更稳定 | APGD ε=4 下单尺度 Rank-1：λ=4 为 0.43 / 0.65%，λ=16 为 85.38 / 88.35%，λ=24 为 91.10 / 92.58% | 多尺度、多方向联合描述子 | 同上 | 同上的 `_identity.csv` |
| 5. 判决规则 | 三种规则的全量配对检索：`real_min` 干净 99.48%、18 个受扰条件均值 98.56%；`max` 99.07%、96.86%；`min` 97.38%、95.11% | 默认 `real_min`（经典 CompCode） | `scripts/explorations/compare_compcode_rules.py` | `results/compcode_rule_ablation/` |
| 6. 修正强度可调 | α=0.75 时所有条件 `corrected = anchor`，oracle 100%；α=0.25 保留干净/CW，但 PGD/BIM/APGD 几乎无效 | 主实验取 α=0.75 | `evaluate_anchor_correction.py --sweep-alphas` | `results/anchor_correction/` |
| 7. 方法上限 | 锚点正确的样本修正后 100% 正确；oracle 全部 100% | 上限由 Gabor 检索 Rank-1 决定 | 同上 | `corrected_given_anchor_top1_pct` |
| 8. 跨模型、跨攻击 | 10 个条件 × 2 模型上修正 Top-1 为 95.87–99.48%；同手掌 10 图融合为 98.17–99.83% | 不依赖攻击类型、预算或真实标签 | 同上 | 主表、`group_top1_pct` |
| 9. 相对已有方法 | 18 个受扰条件等权平均：论文 CR_CompCode 98.74%，当前余弦锚点 98.56%，当前特征 + CRC 锚点 99.43% | 当前描述子/锚点不弱于经典方法 | `scripts/compare_cr_compcode.py`、`scripts/summarize_cr_compcode.py` | `results/cr_compcode/` |

复现动机分析（也可用统一入口 `main.py analysis`，默认包含第 3–5 行）：

```powershell
python scripts/explorations/analyze_gabor_robustness.py --dominance max      # 证据链第 3、4 行的历史 max 运行
python scripts/explorations/analyze_gabor_robustness.py --dominance min      # 幅值最小对照
python scripts/explorations/analyze_gabor_robustness.py --dominance real_min # 当前脚本默认，也是当前防御方法使用
python scripts/explorations/compare_compcode_rules.py --output results/compcode_rule_ablation/all_both
```

**证据链的边界**：

- α=0.75 时修正结果与锚点检索完全一致，方法上限就是 Gabor Rank-1；
  APGD ε=4 的 95.87 / 96.23% 是当前最弱条件，剩余约 4 个百分点没有
  被修正环节找回。
- 细尺度最不稳定：APGD ε=4 下 λ=4 的单尺度 Rank-1 仅 0.43 / 0.65%，
  响应能量比约 +6.8 / +7.1 dB，方向角误差约 35°；λ=24 的角误差约 6–7°。
  当前默认仍保留全部六个尺度，这是干净/CW 与强攻击之间的经验折中；
  尺度子集对最终方法的影响尚未纳入主实验。
- 第 3、4 行使用 `real_min` 全量运行
  `results/gabor_robustness/session2_real_min_20261204_004927_*`（6000 查询，
  两个模型，全部攻击）。与历史 `max` 相比，`real_min` 把 APGD ε=4 的
  多尺度检索从 91.00 / 91.43% 提到 95.88 / 96.30%。`max` / `min` 结果
  保留在 `results/gabor_robustness/` 作为消融对照。
- 所有攻击都是针对 CNN 生成的**非自适应**攻击，尚未测试同时破坏
  Gabor 描述子与 CNN 特征的自适应攻击；这是方法声明的适用边界。
- CR_CompCode 对照使用已有 CNN 攻击样本上的配对比较，不代表跨模型
  迁移攻击。

### 原型权重灵敏度

![两个模型在五种原型权重下的单图 Top-1 与单独 Gabor 检索结果](docs/figures/anchor_sensitivity.png)

每格为 6000 张查询图的单张 Top-1（%）。从左到右读取同一模型的各列，可看到
从原 CNN（α=0）到完全采用原型方向（α=1）的变化。粗体 0.75 为经验取值，
每个模型最右侧的 Gabor 列为单独检索的对照。在所测条件下，0.75 列与 Gabor
列的准确率逐行相同。攻击名称后的分数为像素扰动预算，CW-L2 单独列出。

[矢量 PDF](docs/figures/anchor_sensitivity.pdf) · [可编辑 SVG](docs/figures/anchor_sensitivity.svg)

### 复现灵敏度热图

在安装项目依赖的 Python 环境中，从项目根目录运行：

```powershell
python scripts/plot_anchor_sensitivity.py
```

脚本在 `docs/figures/` 下生成 PNG、PDF 和 SVG 格式的灵敏度热图。
默认读取[随图数据](docs/figures/data/anchor_sensitivity.csv)，其中 100 行取自
`session2_20261204_022435_results.csv`（当前默认 `real_min`，两个模型 ×
十个条件 × 五个权重），保留绘图用列及条件标识。
复现热图无需掌纹图像、模型权重或 GPU。重新评估后，可将同格式的双模型参数扫描长表
路径作为第一个参数传入，并用 `--output` 指定输出文件前缀。

### 代码中调用

```python
import torch

from defense.identity_anchor import AnchorCorrectionDefense, build_gabor_bank
from models.manager import load_pretrained
from utils.attack_runs import make_pixel_dataset

model, _ = load_pretrained('resnet18', device='cuda')
bank = build_gabor_bank(224, wavelengths=[4, 6, 8, 12, 16, 24],
                        orientations=6, grid=4, device='cuda')
gallery = make_pixel_dataset(session=1)          # 输出 [0, 1] 像素图
defense = AnchorCorrectionDefense.register(model, gallery, bank, 'cuda')

images = torch.rand(8, 3, 224, 224)              # 取值 [0, 1]
output = defense.analyse(images, alpha=0.75)     # 一次前向，无需重新跑 CNN
prediction = output.corrected_logits.argmax(1)
anchor = output.anchor_labels                     # Gabor 检索到的身份
```

注册数据集必须输出 `[N, 3, H, W]`、取值 `[0, 1]` 的像素图；ImageNet
归一化在 `defense.identity_anchor` 内部完成。模块自检：

```powershell
python -m unittest discover -s tests -v
```

## Gabor 身份锚点对比净化（实验性扩展）

> 本节是当前主方法之外的实验分支，不改变上面的“Gabor 身份锚点 + 深度原型
> 修正”推理路径。主方法仍是论文主线；本节探索“让原模型接收矫正后的图像并
> 自行分类”的路线。

### 动机

主方法在 \(\alpha=0.75\) 时修正 Top-1 与 Gabor 锚点 Top-1 相等，说明高
\(\alpha\) 下它实际上是把预测路由到检索身份。如果目标是“矫正输入，让原模型
恢复正确分类”，需要在输入空间或干净特征流形上做修正，而不是只把特征方向
拉向类原型。

CSR（Contrastive Spectral Rectification）的框架是：正锚点吸引、负锚点排斥、
输入空间 PGD、best-step 跟踪。CSR 用低通图特征作正锚点；掌纹身份信息在
脊线结构里，低通可能破坏身份。这里改用 **Gabor 检索身份的干净图库特征** 作
正锚点。

### 方法

1. **注册**：session1 每张干净图提取 Gabor 描述子、CNN 深度特征和池化 Gabor
   签名，逐图保留。
2. **检索**：查询图 Gabor 描述子余弦检索得到锚点身份 \(c^*\)。
3. **正/负锚点**：
   - 正锚点 \(z^+\)：\(c^*\) 的干净图库中与查询最近的深度特征；可用
     `--positive-k` 取 top-k 加权；
   - 负锚点 \(z^-\)：查询自身的深度特征（detach）。
4. **输入空间对比 PGD**：

   \[
   \mathcal{L}(x)=
   (1-\cos(f(x),z^+))
   -\lambda\big(1-\cos(f(x),z^-)\big)
   +\mu\big(1-\cos(g(x),g^+)\big)
   +\nu\|x-x_{\mathrm{adv}}\|_2^2
   \]

   其中 \(g(x)\) 是池化 Gabor 响应签名，\(g^+\) 是正锚点图的签名。每步投影回
   \([0,1]\) 和 \(x_{\mathrm{adv}}\) 的 \(L_\infty\) 球。
5. **best-step + early-stop**：记录对比分数最高的图；当原模型以足够 margin
   判成 \(c^*\) 时提前停止。
6. **可选检测门控**：`--detect-thresh` 用原图/低通图特征余弦判断是否对抗，
   只净化被判定为对抗的样本。
7. **输出**：把 \(x_{\mathrm{corr}}\) 送回原模型，使用模型自己的分类结果。

### 与相关方法的区别

| 方法 | 正锚点 | 负锚点 | 输出 |
| --- | --- | --- | --- |
| CSR | 低通图特征 | 对抗特征 | 净化图给 CLIP |
| 旧的测试时对比矫正 | Gabor 引导滤波图特征 | 对抗特征 | 更新输入 |
| 主方法 | 类原型 | 无 | 修正特征给分类头 |
| GIACP | 锚点身份最近的干净图库特征 | 对抗特征 | 净化图给原模型 |

### 运行

```powershell
# 600 类平衡子集快速验证
python scripts/evaluate_contrastive_purification.py `
  --model resnet18 --limit 600 --balance-classes `
  --gallery-limit 600 --gallery-balance-classes `
  --attack cw --epsilon 4 --steps 3 --batch-size 16 --filter-chunk 8

# 全量：两个模型、全部攻击/预算，图库缓存避免重复注册
python scripts/evaluate_contrastive_purification.py `
  --device cuda --steps 5 --batch-size 16 --gallery-batch-size 16 `
  --filter-chunk 8 --gallery-cache results/contrastive_purification/gallery `
  --output results/contrastive_purification/full --per-image
```

VGG-16 全量若在 16/8 下 OOM，可单独用 `--model vgg16 --filter-chunk 4` 补跑；
`filter-chunk` 只改变 Gabor 滤波器的分块方式，不改变数学结果。

主要参数：

| 参数 | 默认 | 说明 |
| --- | ---: | --- |
| `--steps` | 5 | 输入空间 PGD 步数 |
| `--purify-eps` | 4 | 净化预算，单位 1/255 |
| `--step-size` | 1 | 符号梯度步长，单位 1/255 |
| `--lambda-neg` | 0.5 | 负锚点排斥权重 |
| `--mu-gabor` | 0.1 | Gabor 一致性权重；0 关闭 |
| `--nu-prox` | 0 | 输入邻近 L2 正则 |
| `--cls-weight` | 0 | 锚点分类交叉熵权重 |
| `--margin-tau` | 1.0 | early-stop 的 logit margin |
| `--positive-k` | 1 | 正锚点取最近 k 张干净图 |
| `--detect-thresh` | 无 | 低通一致性检测阈值；缺省净化全部样本 |

### 输出与指标

结果写入 `results/contrastive_purification/`：

- `session<批次>_<时间>_results.csv`：一行一个「模型 × 条件」；
- `_table.csv`：按条件汇总的宽表；
- `_per_image.csv`：逐图明细（`--per-image`）；
- `_run_info.json`：Gabor、净化参数与方法定义。

除 Top-1 外，CSV 还包含：

| 指标 | 含义 |
| --- | --- |
| `purified_given_anchor_top1_pct` | 锚点正确时的净化 Top-1 |
| `cos_before/after_pos_mean` | 净化前后与正锚点的余弦 |
| `cos_after_neg_mean` | 净化后与负锚点的余弦（应下降） |
| `cos_before/after_clean_mean` | 与**真实干净特征**的余弦，仅评测诊断 |
| `gabor_before/after_mean` | 与正锚点 Gabor 签名的余弦 |
| `steps_mean` / `active_pct` | 平均最佳步数 / 实际净化比例 |

`cos_after_clean_mean` 用来区分“真正复原”和“路由”：如果它上升，说明矫正
后的特征更接近真实干净特征，而不只是靠近锚点原型。

### 全量结果

ResNet-18 全量（6000 注册 / 6000 查询，`batch 16`、`filter-chunk 8`、`steps 5`、
不做检测门控）：

| 条件 | baseline | Gabor 锚点 | 净化后 | 锚点正确时净化 | 10 图融合 | cos(z, 干净) 前→后 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 干净 | 98.62 | 99.48 | 99.27 | 99.77 | 99.83 | 1.00 → 0.99 |
| PGD ε=1 | 0.00 | 99.22 | 53.35 | 53.77 | 65.50 | 0.68 → 0.90 |
| PGD ε=4 | 0.00 | 97.17 | 71.57 | 73.65 | 91.50 | 0.55 → 0.81 |
| BIM ε=1 | 0.00 | 99.27 | 48.27 | 48.62 | 57.83 | 0.71 → 0.90 |
| BIM ε=4 | 0.00 | 98.47 | 56.48 | 57.36 | 72.33 | 0.60 → 0.82 |
| CW ε=1 | 16.40 | 99.47 | 50.30 | 50.57 | 68.17 | 0.95 → 0.92 |
| CW ε=4 | 0.47 | 99.18 | 98.53 | 99.34 | 99.83 | 0.81 → 0.89 |
| CW-L2 | 0.02 | 99.35 | 90.40 | 90.99 | 96.83 | 0.83 → 0.90 |
| APGD ε=1 | 0.00 | 99.23 | 41.65 | 41.97 | 51.00 | 0.63 → 0.88 |
| APGD ε=4 | 0.00 | 95.87 | 78.08 | 81.45 | 91.17 | 0.49 → 0.80 |

这组全量结果比 600 类平衡子集（CW ε=4 净化 97.50%）低得多，说明小规模子集
过于乐观。当前配置下，除 CW ε=4 和 CW-L2 外，净化 Top-1 明显低于 Gabor 锚点；
`cos(z, 干净)` 普遍上升，但还不足以让原模型稳定回到正确类别。主要可能原因：

- best-step 分数只包含对比相似度，没有分类 margin；可以调大 `--cls-weight`；
- 正锚点取单张最近的干净图库特征，弱攻击时可能把特征拉向另一个同身份样本，
  可尝试 `--positive-k 2/3` 或多步/更大净化预算；
- 当前只跑了 5 步、ε_purify=4/255，强攻击下可能不足以回到干净流形。

VGG-16 全量正在用 `filter-chunk 4` 补跑（16/8 在 VGG clean 上 CUDA OOM，
filter-chunk 不改变数学结果，只降低峰值显存），结果待补。

### 边界

- 方法上限仍受锚点检索限制；锚点错误时可能朝错误身份净化。建议下一步用
  `anchor_score` 做拒识。
- 所有实验仍是**非自适应**攻击；尚未测试同时攻击 CNN 与对比净化目标的
  自适应攻击。
- 输入空间矫正可能产生不自然纹理；正式实验应补 SSIM/LPIPS 和可视化检查。
- 默认 `--batch-size 16 --filter-chunk 8`。新方法要对输入反传到 Gabor 滤波组，
  `batch 32` 在大图上会出现 `ptxas` 内存错误或段错误；16 更稳定。
  VGG-16 全量在 16/8 下仍可能 OOM，此时只把 `--filter-chunk` 降到 4；
  它只改变分块方式，不改变数学结果。全量先跑 `--gallery-cache`，避免重复注册。
- 该方法是独立实验分支，不替代上面的主方法。

## 探索性实验与历史分析

> 以下各节保留论文需要的基线与关键分析：低通嵌入相似度、深度特征几何、
> Gabor 方向稳定性、Gabor 引导滤波、Gabor 特征距离和频谱梯度。对应脚本在
> `scripts/explorations/`。其余方向性探索已从主分支移除；位平面噪声、测试时
> 对比式矫正、特征一致性检测的脚本未包含在当前分支（`backup-before-reset`
> 分支仍可查），这里只保留当时的实验记录。

## 低通嵌入相似度

分析原图与高斯低通滤波图像的嵌入余弦相似度随衰减带宽半径 `r` 的变化。默认每个模型
单独一张图，图中包含干净样本和 `outputs/adv` 里每种攻击的全部预算（PGD/BIM/APGD 的
ε=1、ε=4，CW 的当前运行）；同一种攻击共用颜色和标记，预算用线型区分（ε 越大越接近实线），
横轴半径由大到小：

```powershell
python scripts/explorations/analyze_lpf_similarity.py                  # 两个模型，session2 全部 6000 张
python scripts/explorations/analyze_lpf_similarity.py --limit 1500 --balance-classes  # 抽样并覆盖全部 600 类
python scripts/explorations/analyze_lpf_similarity.py --epsilon 4      # 只保留 ε=4 预算
python scripts/explorations/analyze_lpf_similarity.py --attack pgd --attack cw
python scripts/explorations/analyze_lpf_similarity.py --no-attacks     # 只看干净样本
```

低通滤波在 `[0, 1]` 像素空间进行，滤波后再做 ImageNet 归一化；嵌入取分类层之前的表示
（ResNet-18 为 512 维，VGG-16 为 4096 维）。结果写入
`results/lpf_similarity/session<批次>_<滤波器>_<时间>_<模型>.png/.pdf` 和同名的汇总 CSV
（含每个条件、每个半径的均值、标准差、5%/50%/95% 分位）。图中只给干净样本画 ±1 标准差
阴影，避免多条曲线的阴影互相遮挡；`--no-save` 只打印表格。

## 深度特征几何分析

分析干净掌纹、PGD/BIM/CW/APGD 对抗样本与普通随机噪声样本（默认 L∞ 球内均匀噪声）的深度特征：
用 session1（训练批次）的同身份样本建立每个身份的“真实身份中心”和局部 PCA 子空间，
再统计 session2 各条件的类内距离、类间距离、到真实身份中心的距离、到最近错误身份
中心的距离，以及到本身份局部子空间的重构残差；同时用 PCA、t-SNE 可视化：

```powershell
python scripts/explorations/analyze_feature_geometry.py                 # 两个模型，session2 全部 6000 张
python scripts/explorations/analyze_feature_geometry.py --limit 1200 --balance-classes
python scripts/explorations/analyze_feature_geometry.py --model resnet18 --epsilon 4
python scripts/explorations/analyze_feature_geometry.py --attack pgd --attack cw --noise-level 1 4
python scripts/explorations/analyze_feature_geometry.py --noise-mode gaussian --noise-level 1
python scripts/explorations/analyze_feature_geometry.py --subspace-variance 0.99 --per-sample
python scripts/explorations/analyze_feature_geometry.py --no-save       # 只打印表格
```

对抗样本读取 `outputs/adv/<攻击>/<模型>/<预算>/session<批次>/`，随机噪声在读取时在线
生成并量化到 8 位。默认 `--noise-mode uniform`：每个像素在 `[-ε, ε]` 内均匀采样，
`--noise-level`（单位 1/255，默认 4）就是 L∞ 预算，因此与 PGD/BIM/APGD 的逐像素
最大扰动一致，是公平的普通噪声对照。也可以设 `--noise-mode gaussian`，此时
`--noise-level` 是标准差 σ；注意同样 4/255 下高斯噪声的 L2 范数约 6.1，而
PGD ε=4/255 约 4.1、BIM 约 2.5、CW 约 1.5，高斯噪声在 L2 上是更强的扰动，
会显著拉低识别率，跨条件比较时需要留意。
距离同时输出余弦距离和欧氏距离；类内距离是同一条件下每个身份内部两两距离的均值再对
身份等权平均，类间距离是该条件下身份中心之间的平均距离。“真实身份中心”只用 session1
训练样本计算，因此干净样本也会有非零距离，常用于对比对抗/噪声特征偏离了多少。
局部 PCA 子空间的维数由 `--subspace-variance`（默认 0.95）控制，最多到同身份训练
样本数减一；重构残差同时给出原始欧氏残差和 `残差/到中心距离` 的比值，后者约等于
偏离方向落在子空间外的比例。需要注意，每个身份只有 10 张训练图、子空间最多 9 维，
所以干净样本的比值本身也会偏高（实测约 0.88）；这个指标应与干净样本或其他条件
横向比较，而不是看绝对值。

每个模型输出两张图：PCA 与 t-SNE 全局分布图（颜色区分样本类型，空心表示较弱预算或
噪声强度），以及若干身份的局部 PCA 放大图（白色星号为该身份的训练中心）。可视化默认
抽取 60 个身份、每个条件每类最多 4 张，可用 `--viz-classes`、`--viz-per-class`、
`--zoom-classes` 调整。结果写入 `results/feature_geometry/`：

- `distances_session<批次>_<时间>.csv`：一行一个「模型 × 条件」的距离指标；
- `residuals_session<批次>_<时间>.csv`：局部子空间重构残差与到中心距离；
- `--per-sample` 另存逐图距离与残差明细；
- `session<批次>_<时间>_<模型>_pca_tsne.png/.pdf` 和 `_class_zoom.png/.pdf`；
- `features/<时间>_session<批次>_<模型>/`：保存的深度特征，见下。

每个模型的特征目录包含逐条件的 `clean.npz`、`pgd-eps1.npz`、`cw-c1_kappa0.npz`、
`noise-uniform-4.npz` 等，每个 npz 有 `features [N, D]`、`labels [N]`、
`filenames [N]`；另有 `train_session1.npz`（训练参考特征）、`reference.npz`
（身份中心 `centers [600, D]`、局部 PCA 基及其 `basis_offsets`）和
`manifest.json`（模型、预处理、条件与文件对应关系、运行参数）。保存的是分类层输入
的原始嵌入，未做 L2 归一化，与脚本内算距离/PCA 用的数值完全一致。默认 float32，
VGG-16 每个条件约 100 MB；可用 `--feature-dtype float16` 减半，或
`--no-save-features` 关闭。直接复用示例：

```python
import json
from pathlib import Path

from utils.features import load_embeddings, load_identity_reference

run = Path('results/feature_geometry/features/20261125_193000_session2_resnet18')
manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))

clean = load_embeddings(run / 'clean.npz')
features, labels, filenames = clean['features'], clean['labels'], clean['filenames']

reference = load_identity_reference(run / 'reference.npz')
centers = reference['centers']          # [600, D]
basis = reference['bases'][c]           # 身份 c 的局部 PCA 基 [r, D]
```

提取与保存也封装在 [utils/features.py](utils/features.py)，可直接在其它分析里复用：

```python
from utils.features import extract_embeddings, save_embeddings

features, labels = extract_embeddings(model, dataset, 'cuda', batch_size=64)
save_embeddings('results/features/clean.npz', features, labels,
                [path.name for path, _ in dataset.samples])
```

## 位平面噪声分析（LOTA）

> 当前分支未保留 `defense/bitplane.py` 与 `scripts/analyze_bitplane_noise.py`；
> 以下为当时的实现与结果记录，代码可在 `backup-before-reset` 分支查看。

借鉴 `learn_from/LOTA` 的位平面分解：取每张图最低 k 位并拉伸成噪声图，再按 LOTA
的局部差分能量（水平、垂直、两条对角线相邻像素绝对差之和）切块打分。
`defense/bitplane.py` 把原实现改写为 `[N, C, H, W]`、取值 `[0, 1]` 的批量张量接口；
`scripts/analyze_bitplane_noise.py` 用它对比干净样本与 `outputs/adv` 里的对抗样本。
只做图像统计、不做模型前向，因此不需要 GPU：

```powershell
python scripts/analyze_bitplane_noise.py                    # 两个模型，session2 全部数据
python scripts/analyze_bitplane_noise.py --limit 1200 --balance-classes
python scripts/analyze_bitplane_noise.py --bits 1 --patch-size 16
python scripts/analyze_bitplane_noise.py --epsilon 4 --attack pgd
python scripts/analyze_bitplane_noise.py --patch-mode random --num-patches 49
python scripts/analyze_bitplane_noise.py --export-dir outputs/bitplane --export-limit 16
```

`--bits` 默认 3、`--patch-mode max` 与 LOTA 一致；加 `--num-patches` 会像 LOTA 那样
随机裁块（`--patch-mode random` 即 LOTA 训练时的设置），默认是非重叠切块，结果可复现。
每个模型生成一张图：左图是逐图最强噪声块能量的箱线图，右图是各位平面置 1 比例
相对干净样本的变化，可以看出对抗扰动落在哪一位（例如 `ε=1/255` 的 PGD 主要改变 LSB）。
汇总 CSV 写入 `results/bitplane_noise/session<批次>_bits<k>_<时间>.csv`，一行一个
「条件 × 指标」；`--per-image` 另存逐图明细，`--export-dir` 把选中的噪声块放大后
存成 PNG，便于直接查看或作为后续分类器的输入。

在代码中也可直接调用：

```python
from defense.bitplane import bit_plane_energy, bitplane_noise, low_bit_plane

noise = low_bit_plane(images, bits=3, mode='scaling')    # 低位平面噪声图
patch = bitplane_noise(images, bits=3, patch_size=32, patch_mode='max')
energy = bit_plane_energy(images, bits=8)                # [N, 8]，第 0 列是 LSB
```

## 多尺度多方向 Gabor 方向响应分析

`defense/gabor.py` 用一组不同波长 λ、不同载波方向的解析 Gabor 滤波器提取掌纹
局部方向响应，`scripts/explorations/analyze_gabor_robustness.py` 对比干净样本与 `outputs/adv`
中的对抗样本。只做图像统计、不做模型前向，因此不需要加载模型权重；有 GPU 时
FFT 会快很多。动机来自掌纹识别中的 CompCode：方向码本身具有身份判别力，因此
可以问“哪些尺度和方向的方向码在对抗扰动下仍然稳定”，把稳定的方向码当作身份锚点。

实现要点：

- 方向：θ 指 Gabor 载波方向（周期 180°）；纹线方向 = θ + 90°。本探索脚本的 `max` 和 `min` 比较幅值，`real_min` 比较有符号实部，与身份锚点入口一致。
- 尺度：默认 λ=4/6/8/12/16/24，σ=0.56λ，约一个倍频程带宽；表格中的
  `structure` 按 λ<8 细粒度纹理、8≤λ<16 褶皱、λ≥16 掌纹主线粗略分组。
- 频域实现：Gabor 核的频域响应是中心在 `(cosθ/λ, sinθ/λ)` 的高斯，直接在 FFT 域
  乘掩膜再逆变换；图像先反射填充（默认 3 倍最大包络标准差）以减少循环边界，
  并去掉直流分量。滤波器组一次构造、按批复用。

```powershell
python scripts/explorations/analyze_gabor_robustness.py --dominance max                        # 两个模型，全部 6000 张（历史 max 运行）
python scripts/explorations/analyze_gabor_robustness.py --limit 1200 --balance-classes --dominance max
python scripts/explorations/analyze_gabor_robustness.py --dominance min                        # 幅值最小（当前脚本裸跑默认）
python scripts/explorations/analyze_gabor_robustness.py --dominance real_min                   # 当前防御方法使用
python scripts/explorations/analyze_gabor_robustness.py --wavelengths 4 8 16 24 --orientations 8
python scripts/explorations/analyze_gabor_robustness.py --model resnet18 --epsilon 4
python scripts/explorations/analyze_gabor_robustness.py --no-identity --no-save
```

`--angles` 可以直接给出方向列表（覆盖 `--orientations`）。`--epsilon` 只保留某个
L∞ 预算；CW 目录下同时存在 eps1、eps4 和 c1_kappa0（实际是 CW-L2），脚本会把
三个条件都纳入，CW-L2 在表格中单独标注。

在本项目的 session1→session2 检索中，`max` 的联合和单尺度 Rank-1 都高于
`min`；`min` 的同图锚点余弦略高，但单尺度身份区分度明显更低。该探索实验比较的是两种幅值规则。

最终方法默认的 `real_min` 全量运行（`session2_real_min_20261204_004927_*`）
进一步提高了检索：干净 Rank-1 99.48%，APGD ε=4 为 95.88 / 96.30%，
PGD ε=4 为 97.17 / 97.05%，CW ε=4 为 99.17 / 99.22%；APGD ε=4 下单尺度
λ=4 为 0.43 / 0.65%，λ=24 为 91.10 / 92.58%。

指标口径：

- `magnitude_corr`：同一图、同一滤波器下干净/对抗响应图的逐像素 Pearson 相关。
- `energy_ratio_db`：对抗/干净响应能量的 dB 比；高频对抗扰动通常让细尺度能量升高。
- `code_agreement`：同一图、同一尺度下方向码相同的像素比例。
- `code_retention`：P(对抗码 = k | 干净码 = k)，按方向统计；`mean/std` 为逐图等权，
  `pooled` 为按像素数加权。`transitions.csv` 给出完整的 from→to 条件概率，可看
  方向码是局部翻转还是近似随机跳变。
- `identity`：把方向码按 G×G 分块统计直方图作为身份描述子，查询为当前条件、
  图库为另一 session 的干净图，报告 Rank-1/Rank-5；`anchor_cosine` 是同一图
  干净/对抗描述子的余弦。特征集合包括全部尺度×方向、单尺度、单方向、单尺度单方向。

结果写入 `results/gabor_robustness/`：

- `session2_<规则>_<时间>_robustness.csv`：一行一个「条件 × 尺度 × 方向」；
- `session2_<规则>_<时间>_scale.csv`：一行一个「条件 × 尺度」（码一致率、角误差等）；
- `session2_<规则>_<时间>_identity.csv`：一行一个「条件 × 特征集合」；
- `session2_<规则>_<时间>_transitions.csv`：方向码转移概率；
- `session2_<规则>_<时间>_images.csv`：逐图指标（仅 `--per-image`）；
- `session2_<规则>_<时间>_run_info.json`：本次参数与滤波器组配置；
- `<模型>_retention.png` / `_corr.png`：尺度×方向的码保留率、响应相关性热图；
- `<模型>_curves.png`：码一致率/码保留率/响应相关性随尺度、方向的变化；
- `<模型>_identity.png`：Rank-1、锚点余弦随尺度变化，以及干净/最差条件的
  单尺度单方向 Rank-1 和下降热图；
- `<模型>_transition.png`：各条件的方向码转移矩阵。

在代码中可直接调用：

```python
from defense.gabor import (make_gabor_bank, gabor_magnitude,
                           dominant_orientation, orientation_histogram)

bank = make_gabor_bank(224, 224, wavelengths=[4, 8, 16, 24], orientations=6)
magnitude = gabor_magnitude(images, bank)                  # [N, K, H, W]
codes = dominant_orientation(magnitude, bank, rule='max')  # [N, S, H, W]
hist = orientation_histogram(codes, bank, grid=4)          # [N, S, G, G, O]
```

`gabor_magnitude` 只返回幅度；需要相位时用 `gabor_response` 取复响应（实部/虚部
对应偶/奇对称滤波器）。`make_gabor_bank` 默认把掩膜放在 CPU，传入
`device='cuda'` 可整组放到 GPU。

## Gabor 引导结构保持变换的识别率验证

`defense/guided.py` 把 Gabor 视图与 He 等人的引导滤波组合起来：以对抗图像在
尺度 λ 的 Gabor 视图 `I` 作引导图，对它做一次边缘保持的局部线性平滑
`q = a·I + b`。输出 `q` 在局部窗口内跟随稳定尺度（λ≥16）的 Gabor 结构，
同时用窗口内均值代替逐像素值，从而平均掉细粒度对抗扰动。多尺度版把每个 λ
分别滤波后取平均。整个过程是确定性的，不做任何迭代优化或对抗训练。

`scripts/explorations/evaluate_gabor_defense.py` 用 ResNet-18 / VGG-16 直接对变换后的对抗
样本分类，输出方法 × 模型的 Top-1 表：

| 方法 | 说明 |
| --- | --- |
| 无防御 | 对抗样本原样送入 |
| 高斯滤波 | 频域高斯低通，默认半径按方窗空间标准差匹配 |
| 普通低通滤波 | 默认同窗口方窗均值；`--ordinary-mode ideal/butterworth` 可切换频域低通 |
| λ=16 / λ=24 引导滤波 | 单尺度 Gabor 视图作引导 |
| λ={16,24} / λ={12,16,24} 引导滤波 | 各尺度分别滤波后取平均 |

```powershell
python scripts/explorations/evaluate_gabor_defense.py --attack cw --epsilon 4
python scripts/explorations/evaluate_gabor_defense.py --attack cw --epsilon 4 --include-clean
python scripts/explorations/evaluate_gabor_defense.py --guide-radius 3 --attack cw --epsilon 4 --include-clean
python scripts/explorations/evaluate_gabor_defense.py --limit 600 --balance-classes --no-save
python scripts/explorations/evaluate_gabor_defense.py --attack pgd --epsilon 4 --model resnet18
```

参数选择要点：

- 引导滤波默认 `r=1`（3×3）、`eps=1e-5`。这是“结构保持”的最小窗口：
  600 张平衡子集上 ResNet-18 干净 Top-1 仍有约 97.5%、VGG-16 约 80%。
  VGG-16 对平滑极敏感（r=2 干净约 47%，r=3 约 16%），如果默认窗口更大，
  表格里的低识别率会主要反映干净身份被破坏，而不是防御效果。
- 普通低通默认用**同半径的方窗均值**。引导滤波在斜率为 0 时正是均值滤波，
  因此这一行是“去掉 Gabor 引导、只保留局部平均”的严格对照：如果引导滤波
  与它持平，就说明 Gabor 视图本身没有带来额外收益。
- 高斯低通半径默认按方窗空间标准差匹配：`r_freq = 224/(2π·sqrt(r(r+1)/3))`，
  `r=1` 时约 44 频点；也可用 `--lpf-radius` 或 `--lpf-wavelength` 指定。
- 所有 λ 共用同一窗口半径，改变 λ 只改变引导图尺度，不改变平滑强度。
- `--include-clean` 会把同样的变换作用在干净样本上，报告变换的干净识别率
  上限。对抗识别率应当与这个上限对照解读。

在当前数据上的观察（session2 全量 6000 张，CW ε=4/255）：

- `r=1`：ResNet-18 的普通低通 / λ=16 引导 Top-1 为 96.40% / 96.03%，
  VGG-16 为 67.68% / 67.60%；同窗口引导与方窗均值几乎持平，说明窗口很小
  时 Gabor 引导本身没有额外收益。干净 Top-1 保持 97.82% / 97.93%
  （ResNet-18）和 81.00% / 80.60%（VGG-16）。
- `r=3`：λ=16 引导升到 79.45%（ResNet-18）/ 22.30%（VGG-16），同窗口
  方窗均值为 75.67% / 16.38%，Gabor 引导确实带来约 4–6 个百分点；但
  干净 Top-1 同时降到 81.70% / 24.00%，VGG-16 已基本不可用。这部分收益
  是在低得多的干净上限内取得的，也说明“Gabor Rank-1 高”不能直接换算成
  原模型 Top-1 高。

结果写入 `results/gabor_defense/`：

- `session<批次>_<时间>_results.csv`：一行一个「攻击运行 × 模型 × 方法」，
  含 Top-1/Top-5、同手掌 10 图融合识别率和方法参数；
- `session<批次>_<时间>_table.csv`：按攻击运行汇总的宽表，每个模型一列
  Top-1 ACC，和终端打印的表格一致；
- `session<批次>_<时间>_run_info.json`：Gabor、引导滤波、低通参数与运行信息。

Top-1 的分母是全部对抗样本（与 `outputs/adv` 的 `adv_top1_pct` 口径一致）。
每个模型使用 `outputs/adv/<攻击>/<模型>/` 下由该模型自身生成的对抗样本，
表格不是跨模型迁移攻击的结果。脚本默认评估 `--attack` 指定的全部预算；
CW 目录下的 `c1_kappa0`（CW-L2）会作为单独一次运行纳入。

在代码中也可以直接调用：

```python
import torch

from defense.gabor import make_gabor_bank
from defense.guided import gabor_views, guided_filter

bank = make_gabor_bank(224, 224, wavelengths=[12, 16, 24], orientations=6)
views = gabor_views(images, bank, pool='energy')   # [N, S, H, W]，逐图归一化
q = guided_filter(views[:, 1:2], images, radius=1, eps=1e-5)

# 多尺度：各尺度滤波后取平均
q = torch.stack([guided_filter(views[:, i:i+1], images, 1, 1e-5)
                 for i in (0, 1, 2)]).mean(0)
```

## Gabor 处理前后的深度特征与距离

`scripts/explorations/analyze_gabor_feature_distances.py` 在分类层之前提取四个分支的嵌入，
并逐图配对计算距离。Gabor 处理复用上一节的引导滤波变换：默认 λ=16 的
Gabor 视图作引导图，窗口 r=1、eps=1e-5；对干净样本和对抗样本分别处理，
不做迭代优化。可用 `--gabor-method` 切换 λ=24 / {16,24} / {12,16,24}，
`--guide-radius` 调节平滑强度。

| 分支 | 输入 | 深度特征 | Top-1 ACC |
| --- | --- | --- | --- |
| A | 干净样本 | `z_c` | `ACC_c` |
| B | 对抗样本 | `z_a` | `ACC_a` |
| C | Gabor 处理后的干净样本 | `z_gc` | `ACC_gc` |
| D | Gabor 处理后的对抗样本 | `z_ga` | `ACC_ga` |

五组逐图配对的余弦距离（同时输出欧氏距离）：

| 指标 | 距离 | 验证目的 |
| --- | --- | --- |
| D1 | `d(z_c, z_a)` | 对抗攻击造成的深度特征偏移 |
| D2 | `d(z_c, z_gc)` | Gabor 对干净身份特征的影响 |
| D3 | `d(z_a, z_ga)` | Gabor 对对抗特征的影响 |
| D4 | `d(z_c, z_ga)` | 稳定深度锚点与真实干净特征的距离 |
| D5 | `d(z_gc, z_ga)` | Gabor 深度锚点的对抗稳定性 |

```powershell
python scripts/explorations/analyze_gabor_feature_distances.py --limit 600 --balance-classes
python scripts/explorations/analyze_gabor_feature_distances.py --attack cw --epsilon 4
python scripts/explorations/analyze_gabor_feature_distances.py --gabor-method guided-12-16-24 --guide-radius 3
python scripts/explorations/analyze_gabor_feature_distances.py --save-features
```

`--limit 600 --balance-classes` 每类取 1 张、覆盖全部 600 类，是跑全部攻击
时的默认抽样方式；`--save-features` 额外保存四个分支的 `.npz` 嵌入。

结果写入 `results/gabor_features/`：

- `session<批次>_<时间>_branches.csv`：一行一个「攻击运行 × 模型 × 分支」；
- `session<批次>_<时间>_distances.csv`：一行一个「攻击运行 × 模型 × 距离」，
  含余弦/欧氏距离的均值、标准差、中位数与 5%/95% 分位；
- `_branch_table.csv` / `_distance_table.csv`：按攻击运行汇总的宽表；
- `_run_info.json`：Gabor、引导滤波、分支和距离定义；
- `features/...`：仅在 `--save-features` 时写出。

600 类平衡子集（每类 1 张）上的观察：

- CW ε=1/4：Gabor 锚点稳定（D5≈0.008/0.023（ResNet-18）、0.007/0.025
  （VGG-16）），处理后对抗特征回到干净特征附近（D4≈0.028/0.029、0.052/0.068），
  分支 D Top-1 为 95.50/94.17（ResNet-18）、73.00/66.67（VGG-16）。
- PGD/BIM/APGD：D4、D5 约 0.1–0.4，分支 D Top-1 接近 0，Gabor 处理不能
  恢复这些攻击的深度特征。
- D2 只取决于模型和 Gabor 处理，与攻击无关，ResNet-18 约 0.021、
  VGG-16 约 0.046。

## 测试时对比式矫正

> 当前分支未保留 `scripts/run_contrastive_correction.py`；以下为当时的
> 方法定义与结果记录，代码可在 `backup-before-reset` 分支查看。该方法是
> 当前身份锚点修正之前的迭代版本。

`scripts/run_contrastive_correction.py` 固定模型与两个锚点，只更新输入图像：

```text
z_t = φ(x_t),  φ(x) = F_θ(x) / ||F_θ(x)||₂
z⁺  = φ(T_G(x₀))          Gabor 引导滤波后的正锚点
z⁻  = φ(x₀)               原始对抗样本的负锚点
L   = (1 - cos(z_t, z⁺)) - λ (1 - cos(z_t, z⁻))
x_{t+1} = Π_{B∞(x₀, ε_rec) ∩ [0,1]} (x_t - η · sign(∇_{x_t} L))
```

模型参数冻结，正负锚点在迭代前算好并固定；损失不使用真实标签或干净样本，
只在 `[0,1]` 像素空间更新，ImageNet 归一化在模型前向内部完成。表格中的
`cos(z_c, z_t)` 只用干净特征做诊断，不参与损失或梯度。

```powershell
python scripts/run_contrastive_correction.py
python scripts/run_contrastive_correction.py --attack pgd --epsilon 4
python scripts/run_contrastive_correction.py --classes 20 --steps 5 --no-save
python scripts/run_contrastive_correction.py --per-image
```

第一版默认参数：ResNet-18、session2 前 100 类（每类 10 张，共 1000 张）、
Gabor λ=16 / 6 方向 / 引导滤波 r=1 / eps=1e-5、λ=0.5、η=1/255、
ε_rec=4/255、迭代 10 次，记录节点 0/1/3/5/10。默认对 `outputs/adv` 中
全部攻击与预算各跑一次，可用 `--attack`、`--epsilon` 限定。

结果写入 `results/contrastive_correction/`：

- `session<批次>_<时间>_iterations.csv`：一行一个「攻击运行 × 模型 × 记录节点」，
  含 Top-1/Top-5/10 图融合识别率、与正/负/干净特征的余弦、L∞/L2 与损失；
- `_iteration_table.csv`：按攻击运行汇总的 Top-1 宽表；
- `_per_image.csv`：逐图明细（`--per-image`）；
- `_run_info.json`：Gabor、损失与优化参数。

100 类 × 全部攻击（ResNet-18）的观察：

- ε=1/255 的 PGD/BIM/APGD：Top-1 在节点 3 达到 62.7% / 55.2% / 61.4%，
  与干净特征的余弦从 0.69 / 0.72 / 0.64 升到约 0.89；
- CW ε=1/4：从 16.1% / 0.4% 恢复到约 91% / 90%，节点 1 就已基本恢复；
- ε=4/255 的 PGD/BIM/APGD 恢复有限（约 0–1.8%），CW-L2 在节点 1 到
  44.4% 后回落；
- Gabor 正锚点自身的 Top-1 在 PGD/BIM/APGD 下只有 0–3.0%，远低于干净
  97.2%，说明正锚点并不总在正确身份区域；但负锚点排斥仍能在 ε=1 的
  攻击上带来大幅恢复。

## 特征一致性检测（Gabor 同空间锚点）

> 当前分支未保留 `scripts/evaluate_consistency_detection.py`；以下为当时的
> 检测器定义与结果记录，代码可在 `backup-before-reset` 分支查看。

`scripts/evaluate_consistency_detection.py` 把“原始输入特征”和“Gabor 引导
分支的稳定身份锚点”之间的余弦距离当作检测分数：

```text
z_o(x) = f(x)                 原始输入的深度特征
z_g(x) = f(T_G(x))            Gabor 引导滤波后的同空间锚点
S_det(x) = 1 - cos(z_o(x), z_g(x))
```

这里 `f` 是冻结模型分类层之前的嵌入，`T_G` 是 `defense.guided` 的 Gabor
引导结构保持变换。`z_g` 不是传统 Gabor 纹理描述符：传统方向码与 CNN
embedding 不在同一空间，直接算余弦没有意义；脚本把 Gabor 处理后的图像
再次送入同一个模型，得到与 `z_o` 同维、同语义的嵌入。检测器对每个输入
独立计算分数，不需要标签、干净参考库或攻击信息，只需额外一次前向和一次
Gabor 变换。

为了区分“Gabor 引导本身”和“任何平滑都会让特征偏移”，脚本同时评估三种
锚点（`--anchor` 可重复选择，默认全部）：

| 锚点 | 变换 | 作用 |
| --- | --- | --- |
| `guided` | Gabor 引导滤波（默认 λ=16，r=1，eps=1e-5） | 待检验的 Gabor 同空间锚点 |
| `box` | 同窗口方窗均值滤波 | 去掉 Gabor 引导的严格对照 |
| `gaussian` | 等效带宽的频域高斯低通 | 另一种普通低通对照 |

```powershell
python scripts/evaluate_consistency_detection.py
python scripts/evaluate_consistency_detection.py --limit 600 --balance-classes
python scripts/evaluate_consistency_detection.py --attack cw --epsilon 4
python scripts/evaluate_consistency_detection.py --anchor guided --no-save
python scripts/evaluate_consistency_detection.py --per-image
```

评估把干净样本作为负类、对抗样本作为正类。阈值只由干净样本分数的分位数
校准，不使用对抗样本调参：

```text
threshold_α = quantile(S_clean, 1 - α),  α = 1%, 5%, 10%
TPR_α = P(S_adv > threshold_α),  FPR_α = P(S_clean > threshold_α)
```

`AUC` 以全部干净样本为负类、攻击成功样本为正类；`auc_all` 的正类包含
全部对抗样本（含失败攻击）。`TPR@5` 默认只统计攻击成功样本，CSV 中的
`tpr_all_5` 给出包含失败攻击的口径。
`--limit 600 --balance-classes` 每类取 1 张、覆盖全部 600 类，适合快速
横向比较；默认使用 session2 全部 6000 张，1% FPR 的分位数更稳定。

结果写入 `results/consistency_detection/`：

- `session<批次>_<时间>_detection.csv`：一行一个「模型 × 锚点 × 攻击运行」，
  含干净/对抗分数统计、AUC、TPR/FPR、阈值和 Cohen's d；
- `_calibration.csv`：干净样本上的分数基线与锚点 Top-1；
- `_detection_table.csv`：按攻击运行汇总的宽表；
- `_per_image.csv`：逐图分数、原始/锚点预测与攻击成功标记（`--per-image`）；
- `_run_info.json`：检测器定义、Gabor/引导滤波参数和阈值口径；
- `_summary.png/.pdf`：AUC 与 TPR@5% 随攻击运行变化的汇总图；
- `_scores.png/.pdf`：guided 锚点下干净与各攻击运行的 P5–P95 分数区间。

session2 全量 6000 张（600 类）上的观察：

- ResNet-18 的分数分离明显：干净 `S_det` 均值 0.0207（P95 0.0352），
  PGD/BIM/APGD ε=4 的 AUC 为 0.988–1.000、TPR@5 为 0.948–0.999，
  CW ε=4 的 AUC≈1.000、TPR@5=1.000；最难的是 CW ε=1
  （AUC 0.943、TPR@5 0.70）和 CW-L2（AUC 0.982、TPR@5 0.90）。
  CW ε=1 的扰动只有 1/255，且 Gabor 分支仍能保持身份（锚点 Top-1 96.1%），
  原始特征本身偏移不大。
- VGG-16 在 CW ε=4（AUC 0.932）、ε=1 各攻击和 CW-L2（AUC 0.70–0.97）
  上可用；但 PGD/BIM/APGD ε=4 的 AUC 为 0.57/0.32/0.39，其中 BIM、APGD
  明显低于 0.5，即攻击后 `z_o` 与 `z_g` 的余弦距离比干净样本还小。
  对应的锚点 Top-1 仅 0.15–0.20%，说明 Gabor 分支没有把强攻击特征
  拉回身份区域，两个嵌入都落在退化的特征方向附近，单侧一致性分数
  失去判别力。
- 对照锚点：同窗口方窗均值（`box`）在几乎所有攻击运行上不差于甚至略高于
  Gabor 引导（例如 ResNet-18 CW ε=1 的 AUC 0.956 vs 0.943，
  VGG-16 APGD ε=4 的 0.432 vs 0.393），高斯低通明显更差（VGG-16
  强攻击 AUC 最低 0.167）。因此在 r=1 的结构保持设置下，检测信号
  主要来自“局部平滑后特征是否移动”，Gabor 视图本身没有带来额外收益。
- 跨全部运行的均值：ResNet-18 的 AUC 为 0.990（guided）/0.994（box）/
  0.932（gaussian），VGG-16 为 0.695/0.716/0.580；最差运行的 AUC
  分别为 0.943/0.956/0.800 和 0.322/0.356/0.167。
- 600 类子集的逐图分析显示，同一攻击内成功样本的分数通常高于失败样本
  （ResNet-18 的 AUC(success vs fail) 约 0.56–0.95），说明分数跟随
  “攻击是否改变身份特征”，而不是单纯跟随扰动幅度。
- VGG-16 的 r=3 敏感性检查（600 类子集，`results/consistency_detection_sensitivity/`）：
  干净分数均值升到 0.278（P95 0.450），锚点干净 Top-1 降到 22.5%；
  PGD/BIM/APGD ε=4 的 AUC 回到 0.62–0.72，但 CW ε=4 降到 0.34，
  且 5% FPR 下 TPR 只有 0.12–0.20。加大平滑窗口不是稳定的修复方案。

在代码中可直接复用同空间锚点：

```python
import torch.nn.functional as F

from defense.gabor import make_gabor_bank
from defense.guided import gabor_guided_transform
from defense.features import EmbeddingExtractor
from utils.features import normalize_images

bank = make_gabor_bank(224, 224, wavelengths=[12, 16, 24], orientations=6)
with EmbeddingExtractor(model) as extractor:
    z_o = extractor(normalize_images(images))                # [N, D]
    anchor = gabor_guided_transform(images, bank, (16,), radius=1, eps=1e-5)
    z_g = extractor(normalize_images(anchor))                # [N, D]
score = 1 - (F.normalize(z_o, dim=1) * F.normalize(z_g, dim=1)).sum(1)
```

## 频谱梯度图（SGM）

`defense/spectral.py` 与 `scripts/explorations/analyze_spectral_gradient.py` 借鉴 CSR 的
SGM，统计分类损失对傅里叶幅度谱的敏感度：

```text
S(u, v) = E_{(x, y)} |∂L(f(x), y) / ∂|F(x)_{u,v}||
```

其中 f 为 ResNet-18 / VGG-16，y 为掌纹身份标签，L 为交叉熵，F 为二维
傅里叶变换。实现不直接对 `|F(x)|` 建图反传，而是用链式法则从输入梯度
`g = ∂L/∂x` 得到

```text
∂L/∂|F_k| = Re(conj(DFT(g)_k) · e^{i∠DFT(x)_k})
```

即固定相位、只改变该频点幅度的偏导；DFT 使用 `norm='ortho'`。这与把幅度
当作独立变量、经 IDFT 重建后 autograd 的结果完全一致（float64 合成数据
有限差分误差约 1e-9）。图像取 `[0, 1]` 灰度像素空间（单通道），模型内部的
三通道复制和 ImageNet 归一化由 `NormalizedModel` 完成；干净与对抗样本都
使用真实身份标签。

```powershell
python scripts/explorations/analyze_spectral_gradient.py                    # 两个模型，全部攻击与预算
python scripts/explorations/analyze_spectral_gradient.py --limit 1200 --balance-classes
python scripts/explorations/analyze_spectral_gradient.py --model resnet18 --epsilon 4
python scripts/explorations/analyze_spectral_gradient.py --attack pgd --attack cw
python scripts/explorations/analyze_spectral_gradient.py --correct-only
python scripts/explorations/analyze_spectral_gradient.py --include-dc --band-edges 0.25 0.5
python scripts/explorations/analyze_spectral_gradient.py --no-attacks --no-save
```

频带口径：

- 半径 r 是 fftshift 后到直流分量的距离，按 `min(H, W) / 2` 归一化；
  224×224 图像的角点约 1.414。默认低频 `r < 1/3`、中频 `1/3 ≤ r < 2/3`、
  高频 `r ≥ 2/3`，可用 `--band-edges` 修改。
- 三个频带的频点数并不相等：默认划分下低频约 8.7%、中频约 26.2%、
  高频约 65.1%。因此除了占比，CSV 还给出
  `energy_enrichment = energy_share / area_fraction`（质量口径
  `mass_enrichment` 同理），用于判断单位频点的敏感度，避免把“高频带
  频点多”误读成“高频更敏感”。
- 默认排除直流频点，避免单个频点主导频带统计；热图和径向曲线仍显示。
- `energy_share = ΣS²(频带) / ΣS²(全部)`，
  `mass_share = ΣS(频带) / ΣS(全部)`；都先逐图计算占比再对样本平均，
  标准差是逐图离散度。能量在 float64 下平方和累加，避免 S 很小（约 1e-23）
  时 float32 的 S² 下溢。
- 极度自信的样本可能在 float32 前向中 softmax 饱和、输入梯度精确为 0，
  此时占比无定义；这类样本不计入频带占比，CSV 的 `energy_samples` /
  `mass_samples` 记录有效样本数。VGG-16 干净样本中有少量这种情况。
- 默认对全部样本求期望；`--correct-only` 只保留干净预测正确的样本，
  避免低识别率模型把“原本就分错的困难样本”混入干净分布。对抗样本读取
  `outputs/adv/<攻击>/<模型>/<预算>/session<批次>/`；CW 目录里的
  `c1_kappa0`（CW-L2）会作为单独条件纳入。

结果写入 `results/spectral_gradient/`：

- `session<批次>_<时间>_bands.csv`：一行一个「模型 × 条件 × 频带」，
  含两种占比、富集度和有效样本数；
- `_runs.csv`：一行一个「模型 × 条件」的样本数、损失、Top-1、平均 |S|；
- `_radial.csv`：一行一个「模型 × 条件 × 半径分箱」；
- `_run_info.json`：参数、频带分界和条件清单；
- `<模型>_sgm_heatmaps.png/.pdf`：平均 SGM 热图（共享对数色标，
  面板内标注平均 |S|）；
- `<模型>_sgm_heatmaps_normalized.png/.pdf`：逐条件归一化（每图均值=1），
  用于比较频率分布形状；
- `<模型>_radial_profiles.png/.pdf`：绝对径向曲线与逐图归一化形状；
- `<模型>_band_shares.png/.pdf`：低/中/高频能量与质量占比；
- `maps/<时间>_session<批次>_<模型>/<条件>.npz`：每条件的平均 SGM、
  平均能量谱和半径网格，可用 `--no-maps` 关闭。

在代码中可直接调用：

```python
from attacks.base import NormalizedModel
from defense.spectral import (band_energy_stats, frequency_radius,
                              radial_profile, sgm_from_model)

wrapped = NormalizedModel(model).to('cuda')      # 输入 [N,1,H,W]，取值 [0,1]
sgm, logits, loss = sgm_from_model(wrapped, images, labels)   # [N,1,H,W]
stats = band_energy_stats(sgm)                   # 逐图低/中/高频占比
radius = frequency_radius(224, 224, device=sgm.device)
profile, centres = radial_profile(sgm, radius, bins=64)
```

在 session2 全量 6000 张上的观察（`results/spectral_gradient/`）：

- 频带面积占比：低频 8.71%、中频 26.17%、高频 65.11%。因此下表的
  “能量占比”要结合富集度看；单位频点敏感度低/中频更高。
- ResNet-18（干净 Top-1 98.62%）：干净样本低/中/高能量占比为
  25.30% / 51.96% / 22.74%，富集度 2.90 / 1.99 / 0.35。中频总能量
  最高（富集度 1.99），单位频点仍是低频最敏感（2.90）。PGD/BIM/APGD/CW 各预算
  把高频道占比抬到 25.2–28.2%、低频道降到 20.6–24.4%，中频道基本
  不变（49.4–52.4%）。CW ε=1 的谱形最接近干净样本（高频道 25.24%），
  PGD/APGD ε=4 偏得最多（28.06% / 28.20%）。
- VGG-16（干净 Top-1 86.03%）：干净样本为 39.90% / 38.23% / 21.86%，
  低频集中度明显高于 ResNet-18（富集度 4.58 / 1.46 / 0.34）。攻击后的
  谱移也大得多：PGD ε=4 和 APGD ε=4 的低/中/高变为
  18.93/34.90/46.17 和 18.13/35.36/46.52；CW ε=1 最温和
  （33.84/36.25/29.91），CW-L2 居中（30.94/38.20/30.86）。
  即使攻击后 VGG-16 的高频富集度最高也只有 0.71（<1），说明高频总能量
  上升主要因为它包含 65% 的频点，而不是单位频点比低/中频更敏感。
- 攻击之间的相似性：逐图归一化径向曲线两两 Pearson 相关，ResNet-18 为
  0.975–0.999（中位数 0.996），VGG-16 为 0.910–0.998（中位数 0.985）。
  四类攻击后的损失敏感区域高度相似，差异主要是“向高频移动多少”，
  而不是各自占据不同的频带；VGG-16 的差异比 ResNet-18 大。按高频道
  占比，PGD/APGD ε=4 移动最多；按径向曲线相关，CW ε=4 与 PGD/APGD ε=4
  都明显偏离干净，CW ε=1 最近。
- 能量占比按有效能量样本统计；VGG-16 每个条件有 0–24 张因 softmax
  饱和、输入梯度精确为 0 而未计入（见 `energy_samples` 列）。
- 稳健性检查：1200 张按类平衡、只保留干净预测正确的样本（实际
  ResNet-18 1181 张、VGG-16 1015 张），干净能量占比为
  25.29/51.98/22.73 和 39.81/38.33/21.86，与全量结果几乎一致；
  因此 VGG-16 的干净低频偏置不是错分样本造成的。结果在
  `results/spectral_gradient_correct/`。
- 注意：这些是 SGM，即损失对幅度谱的敏感度，不能直接说明扰动能量
  集中在哪些频率；要回答攻击“利用”哪些频率，还需要对 Δx 做 FFT 单独分析。

口径提醒：

- SGM 是损失对频率幅度的一阶敏感度，不是扰动本身的能量谱，也不是
  “原图与低通图的嵌入相似度”；它不能单独证明某种检测方法的有效性。
  要回答“攻击注入了哪些频率”，还需要单独对扰动做 FFT。
- 干净样本的交叉熵接近 0，绝对 SGM 通常比对抗样本小两个数量级；跨条件
  应看归一化形状、频带占比和富集度，跨模型也不宜直接比较绝对幅度。
- 对实数图像，幅度谱在共轭频点上相同，逐频点偏导各占一半；除直流/
  Nyquist 等自共轭频点外，这不影响频带占比。
- 固定相位的幅度偏导会保留图像内容的各向异性（例如掌纹主线/褶皱的方向），
  热图中的十字/条纹结构同时反映数据频谱和模型敏感度，不能全部归因于攻击。

## 在代码中加载

```python
from data.dataset import make_session_dataset
from evaluations.metrics import evaluate, collect_logits
from models.manager import load_pretrained

model, info = load_pretrained('resnet18')          # 也可以传权重路径
dataset = make_session_dataset(2)                  # 标签为 (编号-1)//10
result = evaluate(model, dataset, 'cuda', images_per_id=10)

logits, labels = collect_logits(model, dataset, 'cuda')  # 对抗评估可直接复用
```

对抗攻击与防御代码建议只依赖 `load_pretrained`、`make_session_dataset` 和 `collect_logits`/`summarize`，保持与训练时相同的 224×224、ImageNet 归一化和标签顺序。

## 掌纹图像与逐层特征配对实验

> 该实验及其配套的 `analyze_paired.py`、`models/stage_adapter.py`、
> `evaluations/paired_*`、`utils/paired_*` 已从主分支移除，仅保留在
> `backup-before-reset` 分支和本地 `results/paired_analysis/` 记录中。
