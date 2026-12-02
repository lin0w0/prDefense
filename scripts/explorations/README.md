# 探索性实验脚本

这里保留第一阶段的假设检验与方向性分析，用于复现实验记录和查阅实现细节。
这些脚本不属于最终“Gabor 身份锚点 + 深度原型修正”的推理路径；日常入口在
`scripts/` 根目录。

所有脚本都从项目根目录运行，例如：

```powershell
python scripts/explorations/analyze_gabor_robustness.py --help
```

## 主题索引

| 主题 | 脚本 |
| --- | --- |
| Gabor 方向码稳定性与身份检索 | `analyze_gabor_robustness.py` |
| Gabor 引导滤波的识别率 | `evaluate_gabor_defense.py` |
| Gabor 处理前后的深度特征距离 | `analyze_gabor_feature_distances.py` |
| 低通滤波与嵌入相似度 | `analyze_lpf_similarity.py` |
| 频谱梯度图（SGM） | `analyze_spectral_gradient.py` |
| 深度特征几何、读出与分解 | `analyze_feature_geometry.py`、`analyze_embedding_readout.py`、`analyze_depth_noise.py`、`decompose_embedding_shift.py`、`analyze_stage4_transition.py`、`verify_full_readout.py` |
| 掌纹线结构、方向与残差关联 | `analyze_line_structure.py`、`compare_line_thresholds.py`、`relate_lines_to_embedding.py`、`check_paired_orientation.py`、`check_neighbor_orientation.py`、`replicate_neighbor_association.py` |
| 空间响应与残差符号/置换检验 | `analyze_residual_associations.py`、`analyze_residual_sign_scales.py`、`analyze_shuffled_residuals.py`、`decompose_spatial_response.py`、`test_residual_alignment.py` |
| 候选指标与模型响应筛选 | `compare_response_factors.py`、`compare_alignment_frames.py`、`screen_model_responses.py`、`screen_joint_responses.py`、`screen_texture_candidates.py`、`evaluate_coherence_specificity.py` |
| 掌纹图像与逐层特征配对实验 | `analyze_paired.py` |

脚本之间有少量复用（例如 `compare_response_factors.py` 的 `read_json`），
统一通过 `scripts.explorations.<模块>` 导入。移动脚本时请同步修改
`PROJECT = Path(__file__).resolve().parents[2]` 和这些导入路径。
