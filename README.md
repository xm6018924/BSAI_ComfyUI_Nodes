# BSAI_ComfyUI_Nodes ｜ BSAI_ComfyUI_Nodes

**BSAI 自定义 ComfyUI 节点合集 / BSAI Custom Nodes Collection for ComfyUI**

> 整合视频处理、图像处理、音频处理、LLM 推理、AI 生成等多种功能节点，共 **28 个节点**。
> A collection of 28 ComfyUI nodes covering video processing, image processing, audio processing, LLM inference and AI generation.

> 中英双语文档 / Bilingual documentation.

---

## 安装 / Installation

### 方法一：ComfyUI Manager / Method 1: ComfyUI Manager
1. 打开 ComfyUI Manager → 2. "Custom Nodes Manager" → 3. 搜索 `BSAI_ComfyUI_Nodes` → 4. 安装并重启 / Install & restart

### 方法二：手动安装 / Method 2: Manual
```bash
git clone https://github.com/xm6018924/BSAI_ComfyUI_Nodes.git
pip install -r requirements.txt   # 可选依赖按需安装
```
重启 ComfyUI / Restart ComfyUI.

---

## 节点列表 / Node List

### LLM 推理 / LLM Inference

#### BSAI Qwen Nodes（基于 llama-cpp-python 本地推理 / local inference）

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI Qwen Model Loader** | 加载 Qwen3-VL / Qwen3.5-VL / Qwen3.6-VL / Qwen3.8-VL / Qwen4-VL / Gemma4（GGUF），支持多模态视觉投影 / Load GGUF LLM with vision projection（Qwen4-VL = qwen4exp，需 llama.cpp b12977+ / llama-cpp-python 0.3.38+） |
| **BSAI Qwen Prompt Inference** | 纯文本提示词推理，支持温度、top_p、top_k / Text prompt inference |
| **BSAI Qwen Multimodal Inference** | 多模态推理：5 图 + 3 视频 + 3 音频输入；视频自动采样帧；音频默认本地 Whisper-large-v3 转写字幕（兼容所有模型），可切原生 input_audio（Omni 模型）/ Multimodal inference: 5 images + 3 videos + 3 audio inputs |
| **BSAI Qwen Unload Model** | 卸载模型释放显存（默认推理后自动卸载）/ Unload model to free VRAM |
| **BSAI Multiple Paths Input Plus** | 多路径合并为批量输入，图片/视频自动识别 / Merge multiple paths into a batch |
| **BSAI Video Loader Plus** | 视频加载器：帧率、起止帧、缩放等 / Video loader with fps/range/scale |

> 旧版节点 `MultiplePathsInputPlus` / `VideoLoaderPlus` 保留兼容（同功能）/ Legacy aliases kept for compatibility.

**`output_style` 输出风格（2026-12-05 新增，两个 Qwen 推理节点）**

长脚本（如 14 段分镜）在 `max_tokens=4096` 下只出 1–3 段，是因为模型把预算花在复述剧情和写解释上。
现在两个推理节点末尾多一个 `output_style`（追加在参数表最后，老工作流的参数位置不受影响）：

| 取值 | 行为 | 实测（8,882 字脚本 / 14 段 / max_tokens 4096） |
|---|---|---|
| 精简完整（推荐，默认） | 先完整保留 `[角色档案]/[道具档案]/[场景档案]` 三块（标题原样、逐条不删），再逐段输出；每个资产名**每次**出现都带 `（@图N）`；每条 ≤3 行 ≤120 字；全中文；禁表格 | 1,623 token，23 s，**C01–C14 + 10 项资产档案全到** |
| 极简要点 | 同套硬约束，每条 ≤2 行 ≤80 字 | 625 token，31 s，**C01–C14 全到** |
| 不加约束（原样） | 只用你自己的 system_prompt | 飘成英文长段落，12,288 token 仍未写完 |

风格约束同时钉在 system 末尾、user **开头**（`_bsai_style_prefix`，声明"优先于下文任何相反要求"）与
user 末尾三处——因为工作流自己的 `system_prompt`/`text` 里一句"每段 200 字以上"就足以把风格压回去，
实测那样会写出 22,057 字符仍被截断。另外 Qwen4 后端在 `finish_reason=length` 时会自动续写最多 2 次再报截断告警，
输出前还有 `_bsai_enforce_asset_index()` 兜底补漏写的 `（@图N）`（只在精简/极简两档生效）。

对抗实测（故意让 system 要求"每段不少于 300 字、越详细越好"）：**1,361 token / 1,657 字符 / 51 s /
C01–C14 全到 / 三块档案 8 项全带 @图N / 柳香如 36 处 36 处带索引 / finish=stop**。

> 改了节点 Python 代码后需重启 ComfyUI 才生效。

**`BSAI Strata Qwen4 HTTP (...@127.0.0.1:8086)`：.strata 档位后端（2026-12-07 新增）**

Qwen4-35B-A3B 的 `.strata` 三档（Compact / Balanced / Ultra）跑的不是 llama.cpp，而是独立引擎
`strata-q4-lite.exe`（Strata 0.2.26 的 q4_lite 组件，0.1.74）；HTTP 由 Strata Control 0.1.75.2 的
`serve/server.py --config <run_config.json>` 提供，OpenAI 兼容口在 8086。Loader 里选到第 8 个后端后，
多出 4 个控件（追加在参数表末尾，老工作流 widgets 不错位）：

| 控件 | 取值 | 说明 |
|---|---|---|
| `strata_q4_model` | Auto / 目录名 | `models/LLM` 下带 `Qwen4-35B-A3B-{Tier}.strata` 的目录（自动匹配 `-abliterated` 变体） |
| `strata_q4_tier` | Auto (按显存) / Compact / Balanced / Ultra | Auto：≥40 GB→Ultra，≥32 GB→Balanced，其余→Compact（25.6 GB 的 5090 Laptop = Compact） |
| `strata_q4_ple` | Auto (Q8_0 优先) / PLE-Q4 / PLE-Q8_0 | PLE 表走内存；Q8_0 更准但占 21.8 GB RAM |
| `strata_q4_mtp` | 开（推荐）/ 关 | 传 `qwen4_mtp` sidecar，由 Control 决定引擎是否真吃 `--mtp` |

引擎与 Control 放插件目录：`engines\strata-q4-lite-0.1.74\`（含 cublas 13 / sm_120 支持）与
`Strata-0.1.75\`（自带 python）。首次启用时 `StrataQ4Manager` 生成 `strata-q4-run-8086.json`
并拉起 Control；端口上已有别人拉起的服务就只借用、绝不杀（`_adopted` 语义）。
0.1.74 引擎还不读图：节点端遇到 `image_url` 会自动剥图降级为纯文本并打一行日志。

**`BSAI Glimmer HTTP (...@127.0.0.1:8089)`：Meta Muse-Glimmer 1.5 30B 后端（2026-12-24 新增）**

Meta Muse-Glimmer 1.5 30B（dense 多模态，Apache-2.0）跑在独立引擎 `strata-glimmer.exe` 上，HTTP 由
Strata Control 的 `serve/server.py --config <run_config.json>` 提供，OpenAI 兼容口在 8089。权重放
`models/LLM/glimmer/`：主模型 GGUF + `mmproj-*` 视觉侧车 + `dflash-*` 投机解码草稿侧车。首次启用时
`GlimmerManager` 经 control bundle 的 `setup.py` 生成 `strata-glimmer-gsq-rco-iq3_s.json` 并拉起引擎；
端口上已有别人拉起的服务就只借用、绝不杀。该后端无额外模型控件（自动探测目录里的主模型），支持读图（mmproj 视觉）。

**`BSAI Basalt HTTP (...@127.0.0.1:8087)`：Blackwell 专属引擎（2026-12-07 新增）**

Basalt 0.7.1 是 Strata 的 fork，只吃**自有 `.basalt` 打包**（不是 `.gguf`，也不是 `.strata`），
只在 Blackwell（sm_120）上跑；本机 5090 Laptop 正好是 sm_120。引擎 + 自带 venv 已装在
`engines\basalt-0.7.1\`（`bin\basalt.exe` + `serve\server.py` + `python\`），由
`basalt.exe serve --config <json> --python <venv>` 拉起，OpenAI 兼容口在 8087。

| 控件 | 取值 | 说明 |
|---|---|---|
| `basalt_pack` | Auto / 相对路径 | `models/LLM` 下递归找到的所有 `*.basalt`（含子目录，显示为 `目录/文件.basalt`）；换包自动重启 8087 |
| `basalt_kv` | Auto / int8 / fp16 / fp8 | Auto 按家族给默认：Qwen4、Qwen3.6、Qwen3.8-Flash-Next、Qwen3.8-27B = int8；Gemma4 / Hy4 = 16bit；DeepSeek / ERNIE = fp8 |
| `basalt_ctx` | Auto (16384) / 8K…131072 | 写进 `engine.max-context`，上限 262144 |

本地已有、且有官方 `.basalt` 包的家族（HF `jesdga/*-Basalt`）：

| 本地模型 | 对应 basalt 包 | 体积 |
|---|---|---|
| Qwen4-35B-A3B | `Qwen4-35B-A3B-Basalt` | 32 GB（NVFP4，单包） |
| Qwen3.8-Flash-Next | `Qwen3.8-Flash-Next-Basalt` | 70 GB（IQ1_S）～ 192 GB（Q8） |
| Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B-Basalt` | 22.6 GB（NVFP4） |
| Qwen3.8-27B | `Qwen3.8-27B-Basalt` | 19.7 GB（QUASAR-NVFP4） |
| Gemma 4 | `Gemma-4-Basalt` | 12B 13.4 GB / 26B-A4B 17.2 GB / 31B 24.3 GB |
| DeepSeek-V4.1-Flash | `DeepSeek-V4.1-Flash-1017-Basalt` | 242–399 GB（24 GB 卡不现实） |

`.basalt` 直接从 HF 下到 `ComfyUI/models/LLM/<任意子目录>/` 即可，节点下拉会自动出现。
模型没下之前，后端能选但启动会明确报错（提示去哪下、下什么）。
自检方式：`$env:BSAI_BASALT_MOCK=1` 会走 `--mock-engine`，无模型也能验证 8087 起停与 /v1 通路。

#### OLLAMA 推理 / OLLAMA Inference

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI 多图像视频反推** | 10 张图片 + 5 个视频输入，用 OLLAMA（Qwen3 / Qwen3.5 / Qwen3.6 / Qwen3.8 / Gemma4）生成描述，返回响应文本、思考过程与提示词列表 / Multi-image-video captioning via OLLAMA |

---

### AI 图像/视频生成 / AI Generation

#### Krea 2 生成 / Krea 2

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI Krea 2 Style Reference** | 参考图编码为风格条件（CONDITIONING），轻微/平衡/强烈三级强度 / Encode style reference |
| **BSAI Krea 2 Image** | 一体化生图：模型加载 + 提示词编码 + 2 个风格参考 + 采样 + VAE 解码 / All-in-one image generation |

#### LingBot-Video 生成 / LingBot-Video

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI LingBot-Video Loader (Dense 1.3B)** | 加载 LingBot-Video Dense 1.3B，支持自动从 HuggingFace 下载 / Load model (auto-download) |
| **BSAI LingBot-Video Text-to-Video** | 文生视频 T2V：自定义分辨率、帧数、采样步数 / Text-to-video |
| **BSAI LingBot-Video Text-to-Image** | 文生图 T2I / Text-to-image |
| **BSAI LingBot-Video Image-to-Video** | 图文生视频 TI2V：基于参考图生成视频 / Image-to-video |
| **BSAI LingBot-Video Unload** | 卸载模型释放显存 / Unload model |

---

### 视频处理 / Video Processing

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI PIP MultiLayer (WithAudio)** | 多视频画中画合成：4 层叠加，每层自定义 X/Y/Width/Height，4 路音频选择输出 / Multi-layer PIP compositing |
| **BSAI Video To Images** | 视频转图像序列 / Video → image sequence |
| **BSAI Image Sequence To Video** | 图像序列合成视频：CPU/GPU 编码、多格式输出、音频合并 / Image sequence → video |
| **BSAI Merge Video+Audio to Images** | 合并视频和音频后按自定义帧率拆解为图像序列 / Merge A/V then split to frames |
| **BSAI MultiImageVideoReverse** | 图像/视频批次反转（逆序）/ Reverse image/video batch order |

---

### 图像处理 / Image Processing

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI Draw Text Overlay** | 图像绘制文字：Windows 系统字体、CJK、描边、对齐 / Draw text overlay |
| **BSAI Merge Images** | 多图合并网格图（2x2/3x3/自定义），循环累积模式 / Merge images into grid |
| **BSAI Nine-Grid Mosaic**（同时注册别名 `NineGridMosaicNode`） | 9 个独立图像端口拼九宫格：接缝颜色/宽度、背景色、随机排序；别名接管社区同名节点，旧工作流免改线直接加载，默认按接线张数自动排布（9 张→3×3）/ Nine-grid mosaic with 9 separate image inputs; also registers the `NineGridMosaicNode` alias so old workflows load as-is, auto layout by wired image count |
| **Compress Images** | 压缩图像为 JPEG/PNG/WEBP，可调质量与压缩级别 / Compress images |

---

### 音频处理 / Audio Processing

| 节点 / Node | 功能 / Function |
|---|---|
| **AudioCropProcessUTK** | 裁剪音频：MM:SS 格式或秒数指定起止 / Crop audio by time |
| **BSAI Audio Duration To Frames** | 音频时长转帧数 / Audio duration → frames |
| **BSAI Audio Frames To Duration** | 帧数转音频时长 / Frames → audio duration |

---

### 工具节点 / Utility

| 节点 / Node | 功能 / Function |
|---|---|
| **BSAI Any To List** | 任意输入转列表，支持重复次数 / Convert any input to list |
| **BSAI LongTextToList** | 按分隔符分割长文本为列表，返回列表与总段数 / Split long text into list |

---

## 依赖说明 / Dependencies

- **核心 / Core**：torch, numpy, Pillow, opencv-python
- **LLM**：ollama（OLLAMA 节点）, llama-cpp-python（Qwen 节点）
- **音频 / Audio**：scipy, soundfile
- **LingBot-Video**：transformers>=5.0.0, diffusers>=0.37.0, peft, decord, json_repair, huggingface_hub, imageio
- **其他 / Others**：pydantic, packaging
- `folder_paths` / `comfy` 由 ComfyUI 提供，无需安装 / Provided by ComfyUI.

## 模型文件存放路径 / Model Paths

| 模型类型 / Model | 路径 / Path |
|---|---|
| Qwen/Gemma GGUF | `ComfyUI/models/LLM/` |
| LingBot-Video | `ComfyUI/models/lingbot-vision/dense-1.3b/` |

---

## License / 许可证

本插件代码 Apache-2.0。/ This plugin is Apache-2.0 licensed.
