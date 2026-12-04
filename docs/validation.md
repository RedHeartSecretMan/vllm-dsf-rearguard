# 验证结果

本文汇总功能、协议、多模态、精度、资源边界、持续负载和构建校验的结果。性能数据和测试方法见[性能与调优](performance.md)。

## 功能与协议

| 测试项 | 覆盖范围 | 结果 |
|---|---|---|
| 编码器一致性 | 官方 5 组输入文件、40 种思考模式与 `reasoning_effort` 组合 | 编码输出与官方编码器逐字一致 |
| 消息与工具续轮 | `reasoning_content`、反序工具结果、图片顺序、跨角色消息边界、同步与异步渲染 | 通过 |
| 核心 GPU 接口 | 思考开关、工具调用、反序工具结果和图像顺序 | 8 项通过 |
| 视觉 GPU 接口 | 单图、多图、64 图顺序、长短视频、双视频、图文混排、视频历史引用、视频分块对照 | 10 项通过 |
| Responses GPU 接口 | 基础请求、custom-tool 历史与流式事件、custom/function 工具三轮续接、multipart/refusal 历史、图像与视频混排 | 7 项通过 |
| 附加接口检查 | 视频时间定位、65 图与 3 视频超限拒绝、4 种视觉请求并发、流式 logprobs 与存储结果一致性 | 8 项通过 |
| 媒体与调度结构 | 实际采样、预处理、逐帧时间映射、视觉 span、缓存与分块边界 | 107 项通过 |
| 分布式与投机解码 | `TP8 / EP8`、`TP4 / DP2 / EP8`、DSpark k5、CUDA Graph、FP8 DS MLA KV cache、EPLB 与 EP8 通信 | 启动及文本、工具、图文检查通过 |

视觉检查还覆盖缓存图片、重复图片和 1,024 token 视觉预算用例。协议回归在固定镜像中加载实际 tokenizer，171 项全部通过。GPU 接口、媒体结构和协议回归的逐项结果见 [gpu-acceptance.json](evidence/gpu-acceptance.json)。

### 视频与分块

测试配置允许每请求 64 张图片和 2 个视频，每个视频最多采样 32 帧。96 秒、10 FPS 的合成视频实际采样 32 帧，覆盖 0.0–95.9 秒；每帧视觉 span 为 184 token，合计 5,888 token。

分块验证把调度预算设为 1,024 token，并发送实际输入为 6,329 token、缓存 token 为 0 的视频请求，确保请求必须跨多个调度窗口处理。它与关闭分块的 32K 配置使用相同请求，并返回相同的数字与颜色序列。结构检查确认单张图片的 span 保持完整，视频只在完整帧之间分块。

时间定位用例正确返回最接近 70 秒的采样帧（序号 24，从 0 开始）：71.1 秒、数字 3、蓝色背景。视频续轮保留原媒体输入，并通过稳定的 `video_id` 继续引用。高分辨率视频用例的输入为 28,340 token，其中视觉 token 为 27,904；请求为冷 KV，输出与期望一致。

## 长输入与资源边界

| 测试项 | 条件 | 结果 |
|---|---|---|
| 配置矩阵 | 262K / 524K / 1M 上下文 × `0.90 / 0.925 / 0.95` 水位，16K chunk | 9 组配置的 723 个适用测试项全部通过 |
| 16K / 32K chunk 对照 | 1M 上下文、`0.90` 水位，42 个对应负载 | 32K 完成 40 项正式测量；random、nature 的 1,047,000 token 输入未完成预热 |
| 32K 长输入 | 1M 上下文、`0.95` 水位、32K chunk | 5 项测试、8 个请求全部通过，每个实际输入均为 1,047,000 token |
| 高水位功能与精度 | 1M 上下文、`0.96` 水位、16K chunk | 核心接口 13 项、视觉接口 9 项、Responses 接口 7 项和 134 个 PPL 窗口全部通过 |
| 长请求容量 | 1M 上下文、三档水位，ISL 1,047,000 / OSL 1,000，C4 与 C16 | 请求全部完成，超出即时容量的请求排队等待，未产生请求错误 |

完整资源预算下，1M / 32K 的 `0.90` 和 `0.925` 水位不能满足长输入容量要求，启动检查会拒绝该配置；32K 长输入验证因此使用 `0.95` 水位。该验证记录 8 行可恢复 allocator 告警，无致命错误；1M / 16K / `0.96` 的功能与精度验证未出现 allocator 告警或致命错误。两项验证的抢占和请求错误计数增量均为零。

32K 长输入和高水位功能验证用于确认资源边界，性能比较以[性能与调优](performance.md)中的配置矩阵为准。高水位功能验证中的最长大海捞针目标为 1,047,000 token，消息编码后的实际输入为 959,780 token；1,047,000 token 实际输入由 32K 长输入验证覆盖。

## 精度

### 全模型 PPL

wikitext-2 test 每组使用相同的 134 个窗口和 272,802 个计分 token，按 2,048 token 非重叠窗口、`echo`、`top_k=1`、`seed=1017` 打分，每窗首 token 不计分。配置矩阵的 token PPL 为 **2.770433–2.774319**；1M / 16K / `0.96` 高水位验证为 **2.774212**。

单独的全模型质量基线使用同一数据集和窗口，token PPL 为 2.772，落在配置矩阵的范围内；word PPL 为 3.168，byte PPL 为 1.2405。

### GPQA Diamond

完整 198 题完成 4 轮独立评测，条件为 `eval_batch_size=32`、`temperature=0`、`top_p=0.95`、`max_tokens=65536`、`reasoning_effort=max`。每轮 198 题均完成评分，请求失败率均为 0。

| 轮次 | 准确率 |
|---|---:|
| 1 | 92.42% |
| 2 | 90.40% |
| 3 | 92.93% |
| 4 | 90.40% |
| 平均 | **91.54%** |

### DeepSWE v1.1

在 `8×A100-SXM4-80GB` 部署服务上完成 113 个任务的 8 轮独立评测，共 904 个 trial。通过 658 个 trial，出现 8 个错误；raw intention-to-treat Pass@1 为 **72.79%**（`658 / 904`），complete-case Pass@1 为 **73.44%**（`658 / 896`）。按任务聚类的 bootstrap 95% 置信区间为 **67.04%–78.32%**。

| 口径 | Pass@1 | 说明 |
|---|---:|---|
| Raw intention-to-treat | **72.79%** | 8 个错误 trial 计为失败 |
| Complete-case | **73.44%** | 排除 8 个错误 trial |

| 轮次 | 通过 | 错误 | Raw Pass@1 |
|---|---:|---:|---:|
| 1 | 83 | 2 | 73.45% |
| 2 | 80 | 1 | 70.80% |
| 3 | 79 | 0 | 69.91% |
| 4 | 76 | 0 | 67.26% |
| 5 | 84 | 1 | 74.34% |
| 6 | 85 | 1 | 75.22% |
| 7 | 86 | 3 | 76.11% |
| 8 | 85 | 0 | 75.22% |

8 个错误由 3 个 verifier timeout、4 个 agent timeout 和 1 个 Docker Compose runtime error 组成。评测使用 DeepSWE `0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea`、Pier `0c802fc067a425345b24d1c69411aa98acf61a1d`、mini-swe-agent `2.4.6` 和 mcp `2.3.0`；采样参数为 `temperature=1.0`、`top_p=0.95`、`reasoning_effort=max`，上下文上限 1,048,576 token，agent step limit 为 500。任务并发 32，verifier timeout 使用任务原始的 1,800 秒。

| 来源 | 分数 | 口径 |
|---|---:|---|
| DeepSeek 官方公布 | 77.0 | 厂商报告，mini-swe-v2 |
| 腾讯 HY4 页面自测 | 73.8 | mini-swe-agent，任务沙箱 8 核 / 16 GB |
| 本部署 raw intention-to-treat | **72.79** | mini-swe-agent 2.4.6，错误计为失败 |
| 本部署 complete-case | **73.44** | 排除错误 trial，不作官方分数 |

[DeepSeek 发布说明](https://api-docs.deepseek.com/news/news261017/)明确其 DeepSWE v1.1 结果使用 mini-swe-v2；[腾讯 HY4 评测页](https://hy.tencent.ai/research/hy4)将模型仓库公开的 mini-swe-agent 路径用于自测，并把该模型列为 73.8。两者的 harness、任务沙箱资源和错误处理并不完全相同，因此这些数字不构成严格同口径排名。本地 raw 点估计接近腾讯自测值，95% 置信区间同时覆盖 77.0。

机器可读汇总和逐任务聚合结果见 [deepswe-v1.1.json](evidence/deepswe-v1.1.json) 与 [deepswe-v1.1-tasks.tsv](evidence/deepswe-v1.1-tasks.tsv)。

## 持续负载

30 分钟闭环测试采用 1M 上下文、`TP4 / DP2 / EP8`、DSpark k5、16K chunk 和 `0.90` 显存水位；请求为 ISL 1,024 / OSL 1,000，并发 64。每完成一个请求就补发一个，保持 64 个请求在途，最终 **7,940/7,940** 个请求成功完成。吞吐与延迟见[性能与调优](performance.md#长输入与混合负载)。

## 自动化测试

CPU 单测覆盖配置与清单契约、启动计划、编码与解析、回放与报告工具，不依赖 GPU，但需要常用的数值与张量依赖（CI 会安装 `numpy` / `torch` 的 CPU 版本）。当前共 **417 项，9 项按环境跳过**，分布在 44 个模块：

```bash
python -m unittest discover -s tests
```

本轮新增或改写的套件：

| 套件 | 项数 | 覆盖内容 |
|---|---:|---|
| `test_control_tokens` | 2 | 消息文本中的控制 token 拼写保持普通文本，渲染器控制 token 仍按 added token 编码 |
| `test_encoding` | 24 | 官方编码器逐字一致性与编码契约；本轮仅更新 `deepseek_v41.py` 的钉住哈希 |
| `test_operations` | 22 | 启动计划、实验开关、清单 stage 计数与适配层并发选项 |
| `test_responses_custom_tools` | 19 | custom tool 历史、三段续接与 DSML 解析；缺少固定 vLLM 运行时时整类跳过 |
| `test_responses_compaction` | 1 | 不透明 `compaction` 输入项的错误标记 |
| `test_lmcache_mp` | 4 | sidecar 计划、端口与 L1 容量校验、失败回滚 |
| `test_lmcache_mp_probe` | 5 | 跨 DP 命中探针，含 object group 全量写入门禁 |
| `test_lmcache_replay` | 8 | 固定到达与闭环回放的请求生成、截止与排空口径 |
| `test_lmcache_replay_report` | 9 | 启动身份比对与对照报告校验 |
| `test_maintenance_window` | 4 | 维护窗生命周期与 control 缓存身份 |
| `test_sm80_adaptive_experiment` | 9 | 自适应校验的资格门禁与 query-boundary 回归 |
| `test_dspark_context_kv` | 4 | KV-only 插入路径的运行时门禁与回退 |
| `test_dspark_replay_report` | 6 | DSpark 对照报告的严格校验 |
| `test_engram_sharing` | 4 | 同机 DP 共享表的校验与回退 |
| `test_dspark_mtp_buffer` | 3 | 跳过 MTP 残差缓冲区后的模型接口 |

表里的项数是套件名义项数；`test_responses_custom_tools` 的 19 项在缺少固定 vLLM 运行时时由 `setUpClass` 整类跳过，命令行汇总只计 1 条 skip，因此「417 项」与各套件名义项数之和不相等。

上表之外的 GPU 接口、视觉、协议与精度数字（723 个配置矩阵测试项等）来自 v0.1.0 的固定镜像验收，未包含本轮新增的解析与缓存套件；这些套件目前只有 CPU 契约和本地 A/B，尚未纳入正式 GPU 矩阵。

## 构建与来源校验

| 检查项 | 结果 |
|---|---|
| 模型来源 | 固定 ModelScope revision；83 个模型文件（含 48 个权重分片）的大小与 SHA256 校验通过 |
| 适配层安装 | 57 个适配文件与清单哈希一致，原子安装及容器内源码复核通过 |
| 本地代码回归 | Python 3.10 运行 349 项，8 项跳过 |
| 构建环境代码回归 | 运行 366 项，5 项跳过 |
| CPU 热路径 | 34 个用例通过，覆盖 decode 元数据、ragged 复用、空 ragged pack 和 context 投影；结果见 [hotpaths-cpu.json](evidence/hotpaths-cpu.json) |
| 镜像构建 | 固定 digest 构建、运行时校验和原生 MXFP8 loader 检查通过 |

实现说明见[架构说明](architecture.md)。
