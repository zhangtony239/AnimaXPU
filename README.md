# AnimaXPU

English | [简体中文](README_zh.md)

Local text-to-image inference CLI for **Anima-family models**, optimized for **Intel XPU (Arc / oneAPI)**.

## How to Use

### 1. Environment Setup

Requires **Python >= 3.12** and `uv` (PyTorch XPU index is configured in [pyproject.toml](pyproject.toml)):

```powershell
uv sync
```

### 2. Portable Toolchain (Windows `torch.compile`, No Global VS Required)

1. **MSVC & Windows SDK** (downloaded to `msvc/`, ~481 MB):

   ```powershell
   uv run portable-msvc.py --accept-license --target=x64
   ```

   *(The temporary `downloads/` cache can be deleted afterwards.)*

2. **Level Zero Windows SDK**:
   - Download `level-zero-win-sdk-*.zip` from [oneapi-src/level-zero Releases](https://github.com/oneapi-src/level-zero/releases).
   - Extract to `level_zero/` so `level_zero/include/level_zero/ze_api.h` and `level_zero/lib/ze_loader.lib` exist.
   - Ensure `ze_loader.dll` is available on the system (normally installed by Intel GPU drivers under `C:\Windows\System32`).

### 3. Models

Place the `.safetensors` files under `models/` (Anima fine-tunes ship DiT + `llm_adapter` only and share the base VAE / Text Encoder):

- **DiT + LLM Adapter**: e.g. `MiaoMiao_Anima_LH3D2.9B_1.0.safetensors`
- **VAE**: `qwen_image_vae.safetensors`
- **Text Encoder**: `anima_baseV10_txt.safetensors`

On first run, tokenizers (`circlestone-labs/Anima-Base-v1.0-Diffusers`) and converted Diffusers/Transformers weights are cached under `models/.cache/`.

### 4. Run

```powershell
uv run main.py
```

**CLI options:**

- `--help`: Show help and exit immediately (parsed before heavy imports).
- `-h {on,off}`, `--history {on,off}`: Persist prompt history by date under `tags/.history/` (default: `on`); pass `off` to use `InMemoryHistory`.

**Interactive prompt syntax:**

- **Tag completion & hotwords**: Comma-separated Danbooru/e621 tags (DuckDB-backed via [TagCompleter.py](tags/TagCompleter.py)) and `HOTWORDS` keys.
- **Weights**: `(tag)` (×1.1), `[tag]` (÷1.1), `(tag:1.2)`, and escaped `\(`, `\)`, `\[`, `\]` (handled in [tokenlizer.py](tokenlizer.py)).
- **Seed**: Include `seed:<int>` (e.g. `seed:123456, 1girl, white hair`); random `int32` otherwise.
- **Cancel / Exit**: `Ctrl+C` cancels current input or generation; `q` / `Q` / `exit` quits.

---

## Configuration

Edit the top constants in [main.py](main.py):

| Constant | Default | Description |
| :--- | :--- | :--- |
| `DIT_NAME` / `VAE_NAME` / `TXT_NAME` | `MiaoMiao_Anima_LH3D2.9B_1.0.safetensors` / `qwen_image_vae.safetensors` / `anima_baseV10_txt.safetensors` | Model filenames in `models/` |
| `OUTPUT_PATH` | `C:\Users\Tony\Downloads\` | Output directory (`<seed>.png`) |
| `HEIGHT` / `WIDTH` | `1216` / `832` | Target resolution |
| `CFG_SCALE` / `CFG_BATCH_SIZE` | `4` / `2` | CFG scale; `CFG_BATCH_SIZE >= 2` batches cond/uncond (set `1` to reduce VRAM) |
| `STEPS` | `30` | Inference steps (`FlowMatchEulerDiscreteScheduler(shift=3)`) |
| `ENABLE_COMPILE` / `COMPILE_MODE` | `True` / `"max-autotune-no-cudagraphs"` | `torch.compile` for `dit` (`dynamic=True`) and `vae.decoder` |
| `NEGATIVE_PROMPT` | Built-in weighted negative prompt | Global negative prompt |
| `HOTWORDS` | `{"airki": "..."}` | Tag alias expansion map |

---

## Project Structure & Notes

```text
AnimaXPU/
├── main.py              # Entrypoint: env setup, model caching, torch.compile, denoising loop, CLI
├── tokenlizer.py        # SD-style weight parser, dual-stream prompt encoder, hotwords, tokenizers
├── msvc_env.py          # Injects local msvc/ and level_zero/ into PATH/INCLUDE/LIB/LEVEL_ZERO_V1_SDK_PATH
├── portable-msvc.py     # Downloads standalone MSVC & Windows SDK
├── pyproject.toml       # Python >= 3.12, PyTorch XPU wheel index
└── tags/
    ├── TagCompleter.py  # DuckDB CSV tag loader + prompt_toolkit completer
    └── History.py       # DailyFileHistory (persisted under tags/.history/YYYY-MM-DD.txt)
```

- **Compile Cache (`models/.compiled/`)**: Stores `inductor/`, `triton/`, and serialized `compile_cache_*.bin` artifacts (`caching_precompile = True`, `save_cache_artifacts()` / `load_cache_artifacts()`) to minimize cold-start recompilation across runs. Deleting `models/.compiled/` triggers a clean rebuild on next launch.
- **Windows GBK Compatibility**: [main.py](main.py) sets `PYTHONUTF8=1` and patches `triton.backends.intel` file reads to UTF-8 so embedded C sources (e.g. `driver.c`) do not fail under Chinese Windows locales.
