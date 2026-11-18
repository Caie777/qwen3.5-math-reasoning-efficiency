# Qwen3.5-9B：DISABLED 占位

**这条路线是关闭的。本目录不含实验、不含结果、也不含可运行的配置。**

本机从未下载、加载或运行任何 9B 模型，也没有任何 9B 的准确率、延迟或内存数字。

---

## 关闭状态由两层保证

### 1. 配置层（[configs/models.json](../../configs/models.json)）

```json
"qwen35-9b": { "backend": "llama_cpp", "enabled": false, ... }
```

`enabled` 缺失时默认 `true`，所以这个 `false` 是**显式**写出、并被配置加载器类型校验（必须是布尔）的。

### 2. 代码层（三重守卫，且都在任何 I/O 之前）

| 守卫 | 位置 | 行为 |
|---|---|---|
| 本地资产检查 | `efficient_llm/config.py::require_local_assets` | `ValueError: qwen35-9b is reserved/disabled; no experiment is allowed` |
| 后端构造 | `efficient_llm/backends.py::create_backend` | `ValueError: Cannot create a disabled backend configuration` |
| 量化注册表 | `efficient_llm/quantization/registry.py::resolve` | `UnsupportedModelError: model route 'qwen35-9b' is disabled ... No file or network access was attempted.` |

`registry.resolve` 最先检查 `DISABLED_MODEL_IDS`（`frozenset({"qwen35-9b"})`），之后才查方法表，所以它不会读配置、不加载 GGUF、不开 socket。这个 frozenset 是不可变数据，运行时无法被 `add()` 绕过。

### 3. 证明它的测试

[tests/quantization/test_route_9b_disabled.py](../../tests/quantization/test_route_9b_disabled.py) 在 setUp 里把 `socket.socket`、`socket.create_connection`、`socket.getaddrinfo`、`urllib.request.urlopen`、`subprocess.Popen`、`subprocess.run`、`builtins.open` **全部替换成会抛 AssertionError 的炸弹**，然后断言：

- 注册表对**每一个**已注册方法都抛出 disabled 错误；
- `resolve` 抛错时文案明确说"No file or network access was attempted"；
- GGUF 解析器被替换成 tripwire 后，9B 依然在到达解析器**之前**被拒；
- CLI 的 `preflight` / `server-command` / `generate` / `evaluate` / `benchmark` 五个子命令逐个以退出码 2 拒绝，且 `--output` 指定的文件从未被创建；
- `describe("qwen35-9b")` 返回 `enabled: false` 且方法表为空，而不是静默返回可用的方法列表。

任何一处漏掉 I/O，那些炸弹就会让测试失败。该文件 17 项测试全部通过。

```bash
python3 -m unittest tests.quantization.test_route_9b_disabled -v
```

---

## DONE（真实存在）

| 内容 | 位置 |
|---|---|
| 禁用配置项 | [configs/models.json](../../configs/models.json) |
| 代码守卫 + 不可变 `DISABLED_MODEL_IDS` | [efficient_llm/quantization/registry.py](../../efficient_llm/quantization/registry.py) |
| 无 I/O 证明（炸弹式测试） | [tests/quantization/test_route_9b_disabled.py](../../tests/quantization/test_route_9b_disabled.py) |
| 本占位配置（`status: blocked`） | [configs/9b-placeholder-disabled-001.json](configs/9b-placeholder-disabled-001.json) |

## NOT RUN（未来若要启用，必须先满足的东西）

- 9B 的 GGUF 或权重：**不存在**。
- 任何 9B 服务：**未启动**。
- 9B 的准确率 / 延迟 / 内存：**无任何数字**（配置文件里的 `expected_bytes_approx` 故意为 `null`，因为对一个不存在的方案做字节预测只是投机）。
- 在 7.62 GiB 上限下 9B 究竟能否驻留：**未验证**，且仅从规模看非常可疑。

## FUTURE（前置条件，按顺序）

1. 先在 4B 上跑通完整 V1 协议与量化对比（[4B 路线](../qwen35_4b/README.md)），得到真实的量化-质量曲线。
2. 在 4B 上完成校准式 PTQ / 混合精度研究（当前**未实现**）。
3. 只有当 4B 结果支持"极低比特仍可保精度"时，才评估 9B 是否值得尝试。
4. 届时必须在**隔离的分支/提交**中单独审阅 `enabled: false` → `true` 的改动，并同时删除本目录的 `blocked` 占位；**不得**把启用 9B 作为其它任务的副作用。

> 把 9B 作为"未来的极端量化部署"写进研究路线是可以的；把它描述为"可用"则不行。本目录存在的意义就是把这条界线固定下来。
