# 更新日志

## 未发布

面向 `8×A100-SXM4-80GB / NVSwitch` 的性能优化、可选能力与协议修复。

### 新增

- 新增 V2 Model Runner 适配层与 DSpark MTP 残差缓冲跳过，两者随镜像生效，无需额外启动参数。
- 新增 `--sm80-adaptive {control,candidate}`：SM80 上 DSpark 自适应校验的隔离实验入口，带权重、拓扑、KV dtype 与实验开关的强制门禁，默认关闭。
- 新增 `--lmcache-mp` 可选宿主内 LMCache MP sidecar，配套跨 DP 命中探针、固定到达与闭环回放、以及严格对照报告；另附 [LMCache MP 说明](docs/lmcache-mp.md)。
- 新增 `--engram-dp-shared`：同机 TP4/DP2 共享 Engram 主机表，可省去约 188.83 GiB 重复占用。
- 新增 `--mm-encoder-tp-mode {weights,data}`：多图与视频负载可把视觉编码分散到各 TP rank。
- 新增 native KV-only 插入候选（`ENABLE_KV_ONLY_NATIVE=1` 构建），默认镜像继续走安全回退路径。
- 新增维护窗与 control 身份缓存工具，以及当前实现与官方 vLLM 的对齐测量工具。
- 新增 0.925 条件的基础矩阵执行脚本 `scripts/benchmarks/run_regular_cases.py`。
- 新增仓库自身的 `.agents` 发现层：`worktrees/` 放并行检出，`skills/` 放指向 `skills/<name>/` 的相对软链。

### 优化

- DSpark 不再为 MTP 预留折叠前残差缓冲区，16K 调度预算下每卡释放约 640 MiB，GPU KV 容量提升 6.5%–6.9%。
- 新增 `--dspark-draft-sample-method probabilistic`：温度大于 0 的高并发负载下，接受 token/次起草由约 0.40 提升到约 0.74。
- 基准工具强制冷 KV：正式请求使用独立 `cache_salt` 并校验 `cached_tokens=0`，前缀缓存命中会使该单元失败。
- `official-a100-offloading.sh` 对齐官方镜像的实际约束：per-DP 序列数 128、prefill/decode 分开的 cudagraph 尺寸表、Python 前端。

### 修复

- 修复消息文本中的控制 token 拼写被当作渲染器控制符：编码前先标记来自消息的控制 token，再用无 added-token 表的 tokenizer 编码这些区间。
- 输出解析改为按 token id 对齐：新增 `token_id_scanner`、`incremental_lexer` 与 composite token 表，词法单元记录真实 `token_id_spans`；非 JSON 参数模式下的工具参数分片以 `_TokenOriginEvent` 暴露该区间，其余事件仍然只提供文本与 token 计数。
- 修复 Responses 收到不透明 `compaction` 输入项时的错误信息，改为带 `unsupported_input_item` 标记，便于网关以纯文本历史重试。
- 修复 hybrid KV 分组恢复：按各组自身 block size 计算无效位置，跳过 SWA 的空 block id，异步加载失败且需淘汰时回到全新本地前缀查找。
- 修复只有 token id、没有可见文本时的完成时间统计。
- 补齐启动回执证据：记录模型 revision 与 manifest 哈希，LMCache sidecar 使用不可变镜像 ID，control 缓存身份纳入 workload、seed、并发与缓存策略。

## 0.1.0

首个公开版本，面向 DeepSeek-V4.1-Flash-1017 和 `8×A100-SXM4-80GB / NVSwitch`，提供可复现的 vLLM 适配层、部署工具和测试工具。

### 新增

- 支持 `TP4 / DP2 / EP8` 和 `TP8 / EP8`，集成 DSpark k5、CUDA Graph、FP8 DS MLA KV cache、稀疏 MLA、EPLB 和 EP8 通信。
- 对齐 1017 消息编码、工具续轮和 `reasoning_content` 处理，支持思考模式、反序工具结果和多图顺序。
- 支持 Responses 的基础请求、custom / function 工具、多轮历史、流式事件、logprobs 和结果存储。
- 支持原生图片输入，并通过服务端帧采样支持视频输入；每个视频默认最多采样 32 帧。
- 提供权重校验、基于固定 digest 的镜像构建、启动计划、功能验收、精度评测和性能测试工具。

### 优化

- 使用统一适配文件清单和原子安装流程，启动前核对镜像源码与模型权重。
- 新增 `stacked-kv` 和 `bounded-prefill`：前者合并 DSpark context 投影，后者降低长上下文 indexer 工作区预留，提高 1M 配置的高并发吞吐。
- 自动显存预算计入模型前向、初始化和完整图捕获的占用，并单独核算 KV cache；容量不足以容纳最大上下文时启动检查会明确拒绝。
- 大块 prefill 延后分配 Attention 输出，并在布局兼容时复用已有输出缓冲，降低长输入的显存峰值。
- 长工具历史的 Python 编码路径减少重复扫描和深拷贝。

### 修复

- 修复视频换序、部分缓存命中和图文视频混排请求中的目标绑定问题。
- 修复 Responses 工具解析、事件标识和存储一致性问题。
- 修复显存预算漏计完整图捕获、初始化状态和 Attention 工作区峰值的问题；该问题会导致高水位服务在启动预热时、或 32K chunk 处理长输入时发生 OOM。

### 测试

- 完成 262K、524K、1M 上下文与 0.90、0.925、0.95 显存水位的 9 组配置测试，覆盖性能、功能、协议和全模型 PPL，723 个适用测试项全部通过；token PPL 为 2.770433–2.774319。
- GPQA Diamond 198 题 4 轮平均准确率为 91.54%；1M 配置 30 分钟持续负载中，7,940/7,940 个请求成功。
- DeepSWE v1.1 完成 113 个任务 × 8 轮评测，raw intention-to-treat Pass@1 为 72.79%，complete-case Pass@1 为 73.44%。
- 完成 16K / 32K chunk 对照和长输入资源边界验证。

### 使用限制

- 仅支持上述 A100 平台和固定模型权重。
- 输入与输出总长度同时受上下文上限和实际 KV 容量约束。
- 视频按图片帧序列处理，每个视频最多采样 32 帧；多轮引用视频时，需要保留原始媒体或可用缓存。
- Responses 历史保存在单个 API 进程中，服务重启后会清空。
- 1M 上下文使用 32K chunk 时需要 `0.95` 水位；`0.90` 和 `0.925` 会被启动检查拒绝。

部署方式见 [README](README.zh-CN.md#快速开始)，实现说明见[架构说明](docs/architecture.md)，测试结果见[性能与调优](docs/performance.md)和[验证结果](docs/validation.md)。
