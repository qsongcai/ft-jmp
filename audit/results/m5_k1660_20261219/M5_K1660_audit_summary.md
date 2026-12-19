# M5 K=1660 完整审计结果摘要

- 运行时间：2026-12-19 18:08:48 至 20:23:31（服务器本地时间）
- 远程 JSON：`/mnt/sdd1/datasets_qsong/m5_results/k1660/m5_k1660_eps1.0_seed1001_20261219_180848.json`
- 远程状态文件：`/mnt/sdd1/datasets_qsong/m5_results/k1660/m5_k1660_eps1.0_seed1001_20261219_180848_state.pkl`（409,666,465 bytes）
- 本地公开 JSON：`audit/results/m5_k1660_20261219/m5_k1660_eps1.0_seed1001_20261219_180848.json`
- 原始传输 JSON SHA256：`4ed1992124ff01f6968b1fd3fbc2cbd972261ae7cb1e399b0f1a8b1162191376`
- 公开清理版 JSON SHA256：`add632d5309d5718c5fbd92d18a6b54e2db9b07b135737a883ae4c0485ec95cd`
- State pickle SHA256：`4873be9f6fee983af24111901ebd3626fbb9ff33a1b82633072c0775da8baaed`

公开清理版仅替换被远程 shell 登录横幅污染的 `git_diff_sha256` 字段并加入溯源说明，科学计算字段未改动。含原始污染字段的 JSON 仅保留在本地 `*.raw-local.json`，不提交公开仓库。

## 1. 规模与求解

| 项目 | 数值 |
|---|---:|
| 记录数 n | 42,535 |
| 固定总量 T | 42,143.65782805277 |
| 边际表数 K | 1,660 |
| 单元格总数 | 10,229,870 |
| 迭代数 | 3,700 |
| transcript 时间 | 37.330 s |
| 模型构建时间 | 1.187 s |
| 求解时间 | 7,997.966 s |
| 仿射重建时间 | 2.876 s |
| KKT 与 overlap 时间 | 1.353 s |
| segment 证书时间 | 0.163 s |
| release 检查时间 | 40.352 s |
| utility 时间 | 0.108 s |
| 总墙钟 | 8,082.140 s |
| 采样峰值 RSS | 971.027 MiB |

## 2. 独立 KKT 与一致性

KKT 阈值为 `1e-7`，报告的最大归一化残差为 `1.8243208089e-09`，字段 `passed=1`。

| 归一化残差 | 数值 |
|---|---:|
| total equality | 1.0358547900e-15 |
| overlap equality | 1.2507000397e-14 |
| nonnegativity | 1.8243208089e-09 |
| dual feasibility | 0 |
| complementarity | 1.1972271537e-09 |
| stationarity | 1.6936563037e-15 |

原始尺度字段：

- 最大总量误差：`4.3655745685e-11`
- 最大 overlap 误差：`5.2386894822e-10`
- 最大非负违规绝对值：`7.6413607826e-05`
- 最大对偶违规：`0`
- complementarity 原始残差：`1.2902754335`
- stationarity 原始残差：`7.0940586738e-11`

`complementarity` 的原始值较大是计数尺度和乘子尺度共同导致的，归一化后为 `1.197e-09`。

## 3. Segment 证书

| 量 | 数值 |
|---|---:|
| `rho_segment` | 2.6530300580e-05 |
| `h_uniform_distance` | 393,557.7462143314 |
| `a_repair` | 10.4409283016 |
| `C_current` | 1,703.0981233513 |
| `C_seg` | 924.9910282115 |
| `G_seg` | 1,311.2138860145 |
| `C_best_diagnostic` | 924.9910282115 |

本地复算结果：

- `a = rho/(1+rho)h` 与 JSON 完全一致。
- `C_seg` 二次方程正根与 JSON 完全一致。
- `G_seg = a + sqrt(a^2+2b)` 与 JSON 完全一致。
- 观测顺序为 `C_current >= G_seg >= C_seg`。
- 恒等式 `C^2-C_seg^2 = rho/(2+rho)(C_seg-h)^2` 的数值差约为 `2.33e-10`。

相对尺度：

- `C_current/T = 0.0404117300`
- `C_current/||z|| = 0.0042781000`

## 4. Release-ready 非负输出

| 项目 | 数值 |
|---|---:|
| release displacement L2 | 10.4409283016 |
| displacement/T | 2.4774613405e-04 |
| displacement/||z|| | 2.6227103440e-05 |
| release 最小单元格 | 0 |
| release 负单元格数 | 0 |
| release 最大总量误差 | 4.3655745685e-11 |
| release overlap L1/n | 1.1942126297e-14 |
| release 目标值 | 20,043,601,131.9864 |
| affine 目标值 | 20,042,754,805.2693 |
| 目标值增量 | 846,326.7171 |

仿射重建输出仍有 3,483,999 个严格小于零的单元格，占 10,229,870 个单元格的约 34.06%，但最大负单元格绝对值仅为 `7.641e-05`。该计数包含浮点零附近的轻微负值，不能直接解释为 34% 的实质性计数违规。release 路径将负单元格数降为 0，并保持总量和 overlap 误差在 `1e-10` 量级。

## 5. 归档与溯源注意事项

原始 JSON 中 `git_head` 为 `b3dad339f16f0587e746a462fe215370565df5d0`，但 `git_dirty=1`。`git_diff_sha256` 字段被远程 shell 登录输出污染，公开版已移除该不可靠字段。

本次 M5 使用的 `m5_full_audit_loans.py`、KKT 跨表聚合修复和 M6 驱动随当前审计代码一起提交。论文回填时应使用提交后的干净 commit hash 更新 Data availability 和代码索引。
