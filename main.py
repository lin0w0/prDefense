"""prDefense 防御流程复现入口。

三条路线：

    A. quick     使用 outputs/adv 中已有的对抗样本，直接复现主实验表（最快）
    B. full      从干净模型评估开始，重新生成对抗样本，再跑主实验（从零复现）
    C. analysis  Gabor 动机分析、论文图表、过程可视化与 CR_CompCode 配对对照

在项目根目录运行（会自动使用当前 Python 解释器，推荐项目环境）：

    D:/code/envs/prDefense/python.exe main.py quick
    D:/code/envs/prDefense/python.exe main.py full
    D:/code/envs/prDefense/python.exe main.py full --adv-root outputs/adv_repro
    D:/code/envs/prDefense/python.exe main.py analysis

常用辅助参数：

    --dry-run                只打印将执行的命令，不真正运行
    --device cuda / cpu     透传给各评估脚本（默认 auto）
    --model resnet18        只跑指定模型，可重复

注意：

* ``full`` 默认把新样本写到 ``outputs/adv_repro``，避免覆盖/冲突已有的
  ``outputs/adv``；``generate_adv.py`` 发现运行目录已存在会直接报错。
* ``analysis`` 中的 CR_CompCode 对照脚本把攻击目录硬编码为 ``outputs/adv``，
  若使用其它 ``--adv-root``，它仍会读取 ``outputs/adv``，运行时会给出提示。
* ``analysis`` 默认跑完整的 Gabor 稳定性分析与判决规则对照，耗时较长；
  快速自检可加 ``--motivation-limit 600 --balance-classes``，或直接
  ``--skip-motivation``。
* 8 GB 显存下 Gabor 分析默认 batch=2；仍 OOM 时可降到
  ``--motivation-batch-size 1 --motivation-filter-chunk 1``。
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / 'results' / 'anchor_correction'

# Windows 控制台默认可能使用 GBK；统一成 UTF-8，避免 Git Bash / VSCode 终端乱码。
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, 'reconfigure', None)
    _encoding = getattr(_stream, 'encoding', '') or ''
    if _reconfigure is not None and _encoding.lower().replace('-', '') != 'utf8':
        try:
            _reconfigure(encoding='utf-8')
        except OSError:
            pass

CHILD_ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}


def run(step, args, dry_run=False):
    """执行一条子命令（参数列表），失败时终止整个流程。"""
    command = [sys.executable, *map(str, args)]
    print(f'\n==> {step}')
    print('    ' + shlex.join(command))
    if dry_run:
        return
    try:
        subprocess.run(command, cwd=PROJECT, check=True, env=CHILD_ENV)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f'步骤失败（退出码 {error.returncode}）：{step}') from error


def passthrough(args):
    """把 --device / --model 等通用参数转成脚本参数。"""
    extra = []
    if args.device:
        extra += ['--device', args.device]
    for model in args.model or []:
        extra += ['--model', model]
    return extra


def output_root(args, default):
    """--adv-root 的缺省值；相对路径按项目根目录解析。"""
    value = Path(args.adv_root) if args.adv_root else default
    if value is None:
        return None
    return value if value.is_absolute() else PROJECT / value


def existing_runs(adv_root):
    """列出 adv_root 下已存在的 runs（<攻击>/<模型>/<强度>/sessionN）。"""
    root = Path(adv_root)
    if not root.is_dir():
        return []
    return sorted(path for path in root.glob('*/*/*/session*') if path.is_dir())


def display_path(path):
    """尽量显示项目内相对路径，项目外则显示绝对路径。"""
    try:
        return str(Path(path).relative_to(PROJECT))
    except ValueError:
        return str(path)


def latest_results():
    """最新的主实验 *_results.csv（按修改时间）。"""
    files = sorted(RESULTS.glob('session*_results.csv'),
                   key=lambda path: path.stat().st_mtime)
    return files[-1] if files else None


def route_quick(args):
    """路线 A：复用已有对抗样本，直接复现主实验表。"""
    print('路线 A（quick）：使用已有对抗样本复现主实验')
    extra = passthrough(args)
    adv_root = output_root(args, None)
    if adv_root is not None and not args.dry_run and not adv_root.is_dir():
        raise SystemExit(f'对抗样本目录不存在：{adv_root}')

    run('模块自检', ['-m', 'unittest', 'discover', '-s', 'tests', '-v'], args.dry_run)
    run('干净识别率基线', ['scripts/evaluate.py', *extra], args.dry_run)

    command = ['scripts/evaluate_anchor_correction.py', '--sweep-alphas', *extra]
    if args.per_image:
        command.append('--per-image')
    if adv_root is not None:
        command += ['--adv-root', adv_root]
    run('Gabor 锚点 + 原型修正主实验', command, args.dry_run)

    print('\n结果目录：results/anchor_correction/')


def route_full(args):
    """路线 B：从干净基线开始，重新生成对抗样本，再跑主实验。"""
    print('路线 B（full）：从零复现（评估 → 生成攻击 → 主实验）')
    adv_root = output_root(args, Path('outputs/adv_repro'))
    if adv_root is None:  # 默认值不为空，仅为类型检查
        raise SystemExit('无法确定对抗样本输出目录')
    extra = passthrough(args)

    if args.install:
        run('安装依赖', ['-m', 'pip', 'install', '-r', 'requirements.txt'], args.dry_run)

    run('干净识别率基线', ['scripts/evaluate.py', *extra], args.dry_run)

    if args.skip_generation:
        if not args.dry_run and not adv_root.is_dir():
            raise SystemExit(f'--skip-generation 指定的目录不存在：{adv_root}')
        print(f'\n跳过攻击生成，复用：{adv_root}')
    else:
        runs = existing_runs(adv_root)
        if runs:
            preview = '\n    '.join(display_path(path) for path in runs[:5])
            more = '' if len(runs) <= 5 else f'\n    ...（共 {len(runs)} 个）'
            message = (
                f'目标目录已有攻击运行，generate_adv.py 会拒绝覆盖：\n    {preview}{more}\n'
                f'请改用新的 --adv-root（例如 outputs/adv_repro2），或加 --skip-generation 复用。')
            if args.dry_run:
                print(f'\n警告：{message}')
            else:
                raise SystemExit(message)

        for epsilon in args.epsilons:
            for attack in args.attacks:
                run(f'生成 {attack.upper()} ε={epsilon:g}/255',
                    ['scripts/generate_adv.py', '--attack', attack,
                     '--epsilon', str(epsilon), '--output', adv_root, *extra],
                    args.dry_run)
        run('生成 CW-L2',
            ['scripts/generate_adv.py', '--attack', 'cw-l2',
             '--c', '1', '--steps', '50', '--output', adv_root, *extra],
            args.dry_run)

    smoke = ['scripts/evaluate_anchor_correction.py',
             '--adv-root', adv_root,
             '--limit', str(args.smoke_limit), '--balance-classes',
             '--gallery-limit', str(args.smoke_limit), '--gallery-balance-classes',
             '--no-save', *extra]
    if not args.skip_smoke:
        run('小规模流程自检', smoke, args.dry_run)

    full = ['scripts/evaluate_anchor_correction.py', '--adv-root', adv_root,
            '--sweep-alphas', '--per-image', *extra]
    run('全量主实验', full, args.dry_run)

    print('\n结果目录：results/anchor_correction/')


def route_analysis(args):
    """路线 C：动机分析、论文图表、过程可视化与 CR_CompCode 对照。"""
    print('路线 C（analysis）：动机分析与图表')
    extra = passthrough(args)
    adv_root = output_root(args, None)

    if not args.skip_motivation:
        motivation = ['--batch-size', str(args.motivation_batch_size),
                      '--filter-chunk', str(args.motivation_filter_chunk)]
        if adv_root is not None:
            motivation += ['--adv-root', adv_root]
        if args.device:
            motivation += ['--device', args.device]
        if args.motivation_limit:
            motivation += ['--limit', str(args.motivation_limit)]
        if args.motivation_balance_classes:
            motivation.append('--balance-classes')

        for dominance in args.motivation_dominance:
            command = ['scripts/explorations/analyze_gabor_robustness.py',
                       '--dominance', dominance, *motivation]
            for attack in args.motivation_attacks:
                command += ['--attack', attack]
            run(f'Gabor 方向码稳定性（{dominance}）', command, args.dry_run)

    if not args.skip_rule_ablation:
        if args.rule_attacks:
            cases = [(model, attack) for model in args.rule_models
                     for attack in args.rule_attacks]
        else:
            cases = [(model, None) for model in args.rule_models]
        eps_tag = ('eps' + '-'.join(f'{value:g}' for value in args.rule_epsilons)
                   if args.rule_epsilons else '')
        for model, attack in cases:
            if attack is None:
                label = f'{model}，全部攻击'
                output = PROJECT / 'results' / 'compcode_rule_ablation' / (
                    f'all_{eps_tag + "_" if eps_tag else ""}{model}')
                selector = []
            else:
                label = f'{model}，{attack.upper()}'
                output = PROJECT / 'results' / 'compcode_rule_ablation' / (
                    f'{attack}_{eps_tag + "_" if eps_tag else ""}{model}')
                selector = ['--attack', attack]
            if args.rule_epsilons:
                label += '，ε=' + '/'.join(f'{value:g}' for value in args.rule_epsilons)
                selector += ['--epsilon', *[f'{value:g}' for value in args.rule_epsilons]]
            command = ['scripts/explorations/compare_compcode_rules.py',
                       '--model', model, *selector, '--output', output,
                       '--batch-size', str(args.rule_batch_size),
                       '--filter-chunk', str(args.rule_filter_chunk)]
            if adv_root is not None:
                command += ['--adv-root', adv_root]
            if args.device:
                command += ['--device', args.device]
            run(f'判决规则对照（{label}）', command, args.dry_run)

    if not args.skip_figures:
        if args.sensitivity_results:
            results = Path(args.sensitivity_results)
            if not results.is_absolute():
                results = PROJECT / results
        else:
            results = latest_results()
        if results and results.is_file():
            run('灵敏度热图', ['scripts/plot_anchor_sensitivity.py', results], args.dry_run)
        else:
            print('\n未找到 results/anchor_correction/session*_results.csv，'
                  '跳过灵敏度热图；可先运行 quick，或用 --sensitivity-results 指定。')

    if not args.skip_visualization:
        command = ['scripts/visualize_gabor_process.py']
        if adv_root is not None:
            command += ['--adv-root', adv_root]
        command += extra
        run('Gabor 处理过程可视化', command, args.dry_run)

    if args.skip_cr:
        print('\n跳过 CR_CompCode 对照（--skip-cr）。')
        return

    if adv_root is not None and adv_root.resolve() != (PROJECT / 'outputs/adv').resolve():
        print('\n提示：compare_cr_compcode.py 固定读取 outputs/adv，'
              f'不会使用 --adv-root={adv_root}。')

    for model in args.cr_models:
        common = ['--model', model, '--all-runs']
        if args.device:
            common += ['--device', args.device]
        run(f'CR_CompCode 对照（{model}，默认 ROI）',
            ['scripts/compare_cr_compcode.py', *common], args.dry_run)
        run(f'CR_CompCode 对照（{model}，统一 128×128 ROI）',
            ['scripts/compare_cr_compcode.py', *common, '--shared-roi'], args.dry_run)

    run('汇总配对差异', ['scripts/summarize_cr_compcode.py'], args.dry_run)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='route', metavar='{quick,full,analysis}')

    def add_common(sub):
        sub.add_argument('--adv-root', type=Path,
                         help='对抗样本根目录；quick/analysis 缺省沿用 outputs/adv')
        sub.add_argument('--device', help='auto、cpu 或 cuda[:编号]')
        sub.add_argument('--model', action='append',
                         help='只处理指定模型，可重复（quick/full）')
        sub.add_argument('--dry-run', action='store_true', help='只打印命令，不执行')

    quick = subparsers.add_parser('quick', help='路线 A：复用已有样本，快速复现主实验')
    add_common(quick)
    quick.add_argument('--no-per-image', dest='per_image', action='store_false',
                       help='不保存逐图明细')
    quick.set_defaults(func=route_quick, per_image=True)

    full = subparsers.add_parser('full', help='路线 B：从零生成攻击并复现主实验')
    add_common(full)
    full.add_argument('--epsilons', type=float, nargs='+', default=[1, 4],
                      help='L∞ 预算列表，单位 1/255，默认 1 4')
    full.add_argument('--attacks', nargs='+', default=['pgd', 'bim', 'cw', 'apgd'],
                      help='L∞ 攻击列表，默认 pgd bim cw apgd')
    full.add_argument('--smoke-limit', type=int, default=600,
                      help='自检查询/注册图数，默认 600')
    full.add_argument('--skip-generation', action='store_true',
                      help='复用 --adv-root 中已有的攻击样本')
    full.add_argument('--skip-smoke', action='store_true', help='跳过小规模自检')
    full.add_argument('--install', action='store_true', help='先安装 requirements.txt')
    full.set_defaults(func=route_full)

    analysis = subparsers.add_parser('analysis', help='路线 C：动机分析、图表、可视化与 CR 对照')
    add_common(analysis)
    analysis.add_argument('--sensitivity-results', type=Path,
                          help='指定 *_results.csv；缺省取 results/anchor_correction 中最新的一个')
    analysis.add_argument('--skip-motivation', action='store_true',
                          help='跳过 Gabor 稳定性与判决规则的动机分析')
    analysis.add_argument('--motivation-dominance', nargs='+',
                          default=['real_min'], choices=('max', 'min', 'real_min'),
                          help='Gabor 方向码判决规则，默认 real_min；可传多个')
    analysis.add_argument('--motivation-limit', type=int,
                          help='动机分析只取 N 张图（至少覆盖 600 类）')
    analysis.add_argument('--motivation-balance-classes', action='store_true',
                          help='--motivation-limit 时按类别均衡抽样')
    analysis.add_argument('--motivation-attacks', nargs='+',
                          default=['pgd', 'bim', 'cw', 'apgd'],
                          help='动机分析纳入的攻击，默认全部 L∞ 攻击')
    analysis.add_argument('--motivation-batch-size', type=int, default=2,
                          help='Gabor 稳定性分析的批量，默认 2（8 GB 显存下较稳）')
    analysis.add_argument('--motivation-filter-chunk', type=int, default=2,
                          help='Gabor 稳定性分析一次逆变换的滤波器数，默认 2')
    analysis.add_argument('--skip-rule-ablation', action='store_true',
                          help='跳过 max / min / real_min 判决规则对照')
    analysis.add_argument('--rule-models', nargs='+', default=['resnet18', 'vgg16'],
                          help='判决规则对照的源 CNN，默认两个都跑')
    analysis.add_argument('--rule-attacks', nargs='+',
                          help='判决规则对照使用的攻击；缺省为全部攻击')
    analysis.add_argument('--rule-epsilons', nargs='+', type=float,
                          help='判决规则对照使用的 epsN 预算；缺省为全部预算')
    analysis.add_argument('--rule-batch-size', type=int, default=2,
                          help='判决规则对照的编码批量，默认 2')
    analysis.add_argument('--rule-filter-chunk', type=int, default=2,
                          help='判决规则对照一次逆变换的滤波器数，默认 2')
    analysis.add_argument('--cr-models', nargs='+', default=['resnet18', 'vgg16'],
                          help='CR_CompCode 对照使用的模型，默认两个都跑')
    analysis.add_argument('--skip-figures', action='store_true', help='跳过灵敏度热图')
    analysis.add_argument('--skip-visualization', action='store_true', help='跳过 Gabor 可视化')
    analysis.add_argument('--skip-cr', action='store_true', help='跳过 CR_CompCode 对照')
    analysis.set_defaults(func=route_analysis)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, 'route', None):
        parser.print_help()
        return
    args.func(args)


if __name__ == '__main__':
    main()
