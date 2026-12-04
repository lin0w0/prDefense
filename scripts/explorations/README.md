# 基线与关键分析脚本

这里保留论文需要的对比方法和动机分析，不属于最终“Gabor 身份锚点 + 深度
原型修正”的推理路径；日常入口在 `scripts/` 根目录。

所有脚本都从项目根目录运行，例如：

```powershell
python scripts/explorations/analyze_gabor_robustness.py --help
```

## 脚本索引

| 主题 | 脚本 | 作用 |
| --- | --- | --- |
| CompCode 判决规则对照 | `compare_compcode_rules.py` | 幅值最大/最小 vs 实部最小的身份检索 Rank-1 |
| Gabor 方向码稳定性与身份检索 | `analyze_gabor_robustness.py` | 多尺度方向码在攻击下的保留率、Rank-1；支持 `max` / `min` / `real_min` |
| Gabor 引导滤波基线 | `evaluate_gabor_defense.py` | 与低通/高斯滤波对比识别率 |
| Gabor 处理前后的深度特征距离 | `analyze_gabor_feature_distances.py` | D1–D5 配对距离 |
| 深度特征几何 | `analyze_feature_geometry.py` | 类内/类间距离、局部 PCA 残差、PCA/t-SNE |
| 低通嵌入相似度 | `analyze_lpf_similarity.py` | 嵌入余弦随低通半径变化 |
| 频谱梯度图 | `analyze_spectral_gradient.py` | SGM 的低/中/高频带分布 |

其余第一阶段探索脚本（线结构、残差关联、配对分析、指标筛选等）已从主分支
移除，可在 `backup-before-reset` 分支查看。
