# AnimaXPU

[English](README.md) | 简体中文

面向 **Intel XPU（Arc / oneAPI）** 优化的 **Anima系模型** 文生图本地推理 CLI。

## 使用方法

### 1. 安装依赖

需要 **Python >= 3.12** 与 `uv`（[pyproject.toml](pyproject.toml) 已配置 PyTorch XPU 官方源）：

```powershell
uv sync
```

### 2. 配置便携式编译环境（Windows `torch.compile` 必需，无需全局安装 VS）

1. **MSVC 与 Windows SDK**（下载至 `msvc/`，约 481 MB）：

   ```powershell
   uv run portable-msvc.py --accept-license --target=x64
   ```

   *（下载完成后根目录的临时缓存 `downloads/` 可按需删除。）*

2. **Level Zero Windows SDK**：
   - 从 [oneapi-src/level-zero Releases](https://github.com/oneapi-src/level-zero/releases) 下载 `level-zero-win-sdk-*.zip`。
   - 解压到 `level_zero/`，确保包含 `level_zero/include/level_zero/ze_api.h` 与 `level_zero/lib/ze_loader.lib`。
   - 运行时需系统具备 `ze_loader.dll`（通常已随 Intel 显卡驱动安装于 `C:\Windows\System32`）。

### 3. 准备模型

将以下 `.safetensors` 文件放入 `models/` 目录（Anima 微调底模通常仅包含 DiT 与 `llm_adapter`，共用通用 VAE 与 Text Encoder）：

- **DiT + LLM Adapter**：如 `MiaoMiao_Anima_LH3D2.9B_1.0.safetensors`
- **VAE**：`qwen_image_vae.safetensors`
- **Text Encoder**：`anima_baseV10_txt.safetensors`

首次运行会自动拉取分词器（`circlestone-labs/Anima-Base-v1.0-Diffusers`）并将模型转换缓存至 `models/.cache/`。

### 4. 运行

```powershell
uv run main.py
```

**命令行参数：**

- `--help`：快速显示帮助并退出（在加载重依赖前解析）。
- `-h {on,off}` / `--history {on,off}`：是否按日期将输入历史持久化到 `tags/.history/`（默认：`on`）；传入 `off` 时使用 `InMemoryHistory`。

**交互输入语法：**

- **Tag 补全与热词**：逗号分隔输入 Danbooru/e621 Tag（由 [TagCompleter.py](tags/TagCompleter.py) 通过 DuckDB 加载）或 `HOTWORDS` 键名。
- **权重语法**：支持 `(tag)`（×1.1）、`[tag]`（÷1.1）、`(tag:1.2)` 及转义 `\(`, `\)`, `\[`, `\]`（实现于 [tokenlizer.py](tokenlizer.py)）。
- **指定种子**：输入中包含 `seed:<整数>`（例如 `seed:123456, 1girl, white hair`），未指定则随机生成 `int32` 种子。
- **取消 / 退出**：`Ctrl+C` 取消当前输入或生图；输入 `q`、`Q` 或 `exit` 退出。

---

## 配置说明

在 [main.py](main.py) 顶部修改配置常量：

| 常量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `DIT_NAME` / `VAE_NAME` / `TXT_NAME` | `MiaoMiao_Anima_LH3D2.9B_1.0.safetensors` / `qwen_image_vae.safetensors` / `anima_baseV10_txt.safetensors` | `models/` 下的模型文件名 |
| `OUTPUT_PATH` | `C:\Users\Tony\Downloads\` | 输出目录（保存为 `<seed>.png`） |
| `HEIGHT` / `WIDTH` | `1216` / `832` | 生成分辨率 |
| `CFG_SCALE` / `CFG_BATCH_SIZE` | `4` / `2` | CFG 系数；`CFG_BATCH_SIZE >= 2` 并行计算正负分支（显存紧张可设为 `1`） |
| `STEPS` | `30` | 去噪步数（`FlowMatchEulerDiscreteScheduler(shift=3)`） |
| `ENABLE_COMPILE` / `COMPILE_MODE` | `True` / `"max-autotune-no-cudagraphs"` | 对 `dit`（`dynamic=True`）与 `vae.decoder` 启用 `torch.compile` |
| `NEGATIVE_PROMPT` | 内置带权重负面词 | 全局负面提示词 |
| `HOTWORDS` | `{"airki": "..."}` | 热词缩写映射表 |

---

## 目录结构与实现说明

```text
AnimaXPU/
├── main.py              # 主入口：环境初始化、模型缓存、torch.compile、去噪推理与 CLI 循环
├── tokenlizer.py        # SD 权重解析、双流编码器（Qwen3 + AnimaTextConditioner）、热词与分词器
├── msvc_env.py          # 自动注入本地 msvc/ 与 level_zero/ 至 PATH/INCLUDE/LIB/LEVEL_ZERO_V1_SDK_PATH
├── portable-msvc.py     # 便携式 MSVC & Windows SDK 下载脚本
├── pyproject.toml       # Python >= 3.12 与 PyTorch XPU 源配置
└── tags/
    ├── TagCompleter.py  # 基于 DuckDB CSV 的 prompt_toolkit Tag 补全器
    └── History.py       # DailyFileHistory（持久化于 tags/.history/YYYY-MM-DD.txt）
```

- **编译缓存（`models/.compiled/`）**：统一保存 `inductor/`、`triton/` 及 `compile_cache_*.bin`（开启 `caching_precompile = True` 并配合 `save_cache_artifacts()` / `load_cache_artifacts()`），减少跨进程重启的冷编译耗时；清空该目录后下次启动会自动重建。
- **Windows GBK 编码兼容**：[main.py](main.py) 设置 `PYTHONUTF8=1` 并对 `triton.backends.intel` 注入 UTF-8 读取补丁，避免在中文 Windows 下读取内置 C 源码（如 `driver.c`）时触发 `UnicodeDecodeError`。
