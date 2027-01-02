# ComfyUI-P1-Ref2VAssets（V1.0.1）— AI 短剧/漫剧全套资产生成工作流与自研节点包

> 作者：**P1_时光**
> GitHub：https://github.com/P1-ShiGuang ｜ B站：https://space.bilibili.com/390105580 ｜ 配套视频：https://www.bilibili.com/video/BV1G62yz2EaK/ ｜ YouTube：https://www.youtube.com/watch?v=oUXQWQmSSdg

![角色设定卡：写实女孩双大脸电影卡](assets/01_character_card.jpg)
*01 角色设定卡（版式4：正脸+90°侧脸+三视图全身，双大脸电影卡）*

![双图换装：黑色蝴蝶结短裙](assets/02_outfit_swap.jpg)
*02 双图换装（锁脸换装：写实女孩 × 黑色蝴蝶结短裙）*

![5 情绪表情设定卡](assets/03_expressions.jpg)
*03 表情设定卡（5 情绪特写横版拼图）*

![多风格资产 2×2：2D 卡通 / Q 版 / 重装机甲 / 雏菊花篮](assets/04_multistyle_grid.jpg)
*04 多风格通吃（2D 卡通灰猫 / Q版红衣少女 / 重装科幻机甲 / 雏菊花篮四视图）*

![室内场景：女主奶油风卧室 4 机位场景卡](assets/05_scene_bedroom.jpg)
*05 室内 360° 场景（女主奶油风阳光卧室，4 机位场景卡）*

![室外场景：夏日海滨小路 4 机位场景卡](assets/06_scene_seaside.jpg)
*06 室外 360° 场景（夏日海滨阳光小路，4 机位场景卡）*

## 核心亮点

- **7 个自研节点，零第三方插件依赖**：只用 ComfyUI 内置环境 + 本节点包，不装额外自定义节点包也能跑通。
- **360° 接缝处理内置纯 PyTorch**：每步水平 roll、循环 padding VAE 解码、H3 双旋转融合全部内置在 `equirect_builtin.py`，不需要安装 `ComfyUI-Seamless-Equirectangular` 等任何第三方 360 插件。
- **全品类通吃**：写实 / 2D 漫剧 / Q 版 / 生物怪兽机甲 / 道具 / 室内外 360° 场景。
- **7 版式资产卡**：5 种商业角色版式 + 表情设定卡 + 道具四视图；支持双图换装、文字换装、参考图锁人锁衣。
- **跟随参考图画风（锁原图风格）**：新增画风预设，2D 保持 2D、3D 保持 3D，不再用摄影棚词污染原图画风。
- **Flex 弹性列宽 + 可选高精度轮廓**：宽袖汉服、礼服、披风不缩水、不裁切；白衣/浅色/阴影场景可选 **BiRefNet-Lite-512** 纯 CPU 高精度抠图（按需下载，不占显存）。
- **360° 工作流一站式**：文字或参考图生成 360° 全景母版 → 4 机位切片 → 2×2 场景卡；全景接缝处理为插件内置纯 PyTorch 实现，零外部 360 插件；内置 **360° 交互式取景器**（WebGL）方便取景与检查。
- **工程化细节**：磁盘缓存（换版式/重排卡不重复生图）、软清显存、1K / 2K / 4K 统一输出、文本/网格/水印清理、白底融合防染坏。
- **多模型兼容**：默认 Qwen-Image 2.1 Turbo；同时兼容原版 Qwen-Image 与 H3-Image（在节点模型下拉切换）。

## 7 个自研节点一览

| 节点 ID | 显示名 | 作用 |
|---|---|---|
| `P1_ProjectConfig` | P1_剧组总控 (项目名 & 全局画风) | 设置项目名与全局画风，向资产/场景总控传递统一风格配置 |
| `P1_AssetPromptHub` | P1_资产总控 & 提示词中枢 | 选择资产模式（角色/表情/道具/生物怪兽机甲）、参考意图、画风与输出档位，输出规范资产 Spec 与负面词 |
| `P1_AssetGenerator` | P1_核心资产生成引擎 (Multi-Model) | 多槽位资产生成；支持 Qwen2.1 Turbo / 原版 Qwen / H3-Image；磁盘缓存、独立种子、自动保存与显存清理 |
| `P1_CharacterCardComposer` | P1_角色/表情/道具卡 7版式排版器 | 7 种版式拼卡；支持双图/文字换装、参考图画风锁定、Flex 列宽、原生 RGBA、高精度轮廓与白底合成 |
| `P1_360ScenePromptHub` | P1_360°场景总控 & 提示词中枢 | 生成 360° 全景 Spec；支持外部参考 1–4 张或文字→自参考；输出种子/全景提示词与项目配置 |
| `P1_360SceneGenerator` | P1_360°全景空镜生成器 (Qwen2.1/Turbo · H3-Image · 无LoRA) | 生成 equirect 360° 全景母版；支持种子+全景两阶段、参考图、分块 VAE 解码与软清显存 |
| `P1_ScenePanoramaSlicer` | P1_360°全景多机位空镜切片器 | 把全景投影为 4 个机位（预设/自定义 yaw-pitch-FOV）、可选低降噪精修、输出 4 张视图 + 2×2 场景卡与提示词 |

## 3 步快速安装

### 1. 安装节点包

在 ComfyUI 的 `custom_nodes` 目录执行：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/P1-ShiGuang/ComfyUI-P1-Ref2VAssets.git
```

安装路径为 `ComfyUI/custom_nodes/ComfyUI-P1-Ref2VAssets`（仓库根目录即插件目录，没有多余外层目录）。默认**零额外依赖**，直接使用 ComfyUI 内置环境即可。

### 2. 放置默认模型

默认工作流使用 **Qwen-Image 2.1 Turbo 三件套（合计约 17.3GB）**：

| 文件 | 放置目录 |
|---|---|
| `qwen-image/qwen_image_2.1_turbo_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/qwen-image/` |
| `qwen-image/qwen3vl_8b_int8_convrot.safetensors` | `ComfyUI/models/text_encoders/qwen-image/` |
| `qwen-image/qwen_image_2.1_vae_bf16.safetensors` | `ComfyUI/models/vae/qwen-image/` |

> 国内网盘下载见 B站视频简介 / 置顶评论。也可在节点里切换兼容原版 Qwen-Image 与 H3-Image 模型。
>
> 可选：使用「高精度轮廓 (BiRefNet-Lite)」选项时，需要 `onnxruntime`（见 `requirements.txt` 注释行）；模型约 94MB，首次使用会按需下载到 `ComfyUI/models/p1_ref2v/birefnet_lite.onnx`，断网会自动回退纯白快速模式。

### 3. 重启并载入工作流

重启 ComfyUI 后，把 `workflows/P1_全套资产生成工作流_V1.0.json` 拖入画布即可。建议先保持默认参数跑通一张角色卡，再按项目需要切换画风、版式与 1K/2K/4K 档位。

## 工作流与目录说明

- `P1_全套资产生成工作流_V1.0.json`：资产（角色/表情/道具/生物怪兽机甲）+ 360° 场景完整串联；包含项目总控、提示词总控、资产生成引擎、排版器、360° 场景总控、全景生成器和切片器。
- `web/p1_360_viewer.js`：360° 交互式取景器前端脚本（随节点包自动加载）。
- 输出位置：`ComfyUI/output/P1_Assets/<项目名>/...`（按资产模式 / 场景包归档，含资产卡、360° 全景母版、4 机位单图与 2×2 场景卡）。

## 许可

MIT License，详见 [LICENSE](LICENSE)。

---

## English Overview

**ComfyUI-P1-Ref2VAssets (V1.0.1)** is an all-in-one asset generation workflow and custom-node pack for AI short dramas / comic dramas. It ships **7 self-contained custom nodes** with zero third-party node dependencies and covers realistic / 2D anime / chibi / creature-mecha / prop / indoor and outdoor 360° scenes.

Highlights: 7 commercial card layouts (5 character layouts + expression sheet + prop four-view), outfit swap with two reference images or text, reference style lock, flexible equal-height column packing for wide costumes, optional CPU-only BiRefNet-Lite-512 matting, equirectangular 360° panorama generation and 4-camera slicing with an interactive WebGL viewer, disk cache, automatic VRAM cache cleanup, and unified 1K / 2K / 4K output. Equirectangular 360° seam handling (per-step horizontal roll, circular-W VAE decoding and H3 dual-rotation blending) is implemented in pure PyTorch inside `equirect_builtin.py`; no third-party equirectangular plugin is required.

### Quick Start

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/P1-ShiGuang/ComfyUI-P1-Ref2VAssets.git
```

Place the three default Qwen-Image 2.1 Turbo files under `ComfyUI/models/diffusion_models/qwen-image/`, `ComfyUI/models/text_encoders/qwen-image/` and `ComfyUI/models/vae/qwen-image/` (about 17.3GB total; mirror download links are in the Bilibili video description / pinned comment). Restart ComfyUI, then drag `workflows/P1_全套资产生成工作流_V1.0.json` into the canvas. Original Qwen-Image and H3-Image models are also supported via the model dropdowns.

Optional: install `onnxruntime` (see the commented line in `requirements.txt`) only if you enable the high-precision BiRefNet-Lite-512 subject detection option; the ~94MB ONNX model is downloaded on demand and the node falls back to the fast white-background mode if unavailable.
