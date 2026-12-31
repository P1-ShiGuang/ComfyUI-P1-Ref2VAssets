from .prompt_hub import P1_AssetPromptHub
from .project_config import P1_ProjectConfig
from .core_engine import P1_AssetGenerator
from .card_composer import P1_CharacterCardComposer
from .scene_common import (  # noqa: F401
    DEFAULT_SCENE_PROMPT, PANO_MODEL_QWEN, PANO_MODEL_QWEN_TURBO, PANO_MODEL_H3,
    REF_MODE_OPTIONS, REF_MODE_EXTERNAL, REF_MODE_SELF,
)
from .scene_hub import P1_360ScenePromptHub
from .scene_slicer import P1_ScenePanoramaSlicer
from .scene_generator import P1_360SceneGenerator

__version__ = "1.0.1"

NODE_CLASS_MAPPINGS = {
    "P1_ProjectConfig": P1_ProjectConfig,
    "P1_AssetPromptHub": P1_AssetPromptHub,
    "P1_AssetGenerator": P1_AssetGenerator,
    "P1_CharacterCardComposer": P1_CharacterCardComposer,
    "P1_ScenePanoramaSlicer": P1_ScenePanoramaSlicer,
    "P1_360ScenePromptHub": P1_360ScenePromptHub,
    "P1_360SceneGenerator": P1_360SceneGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P1_ProjectConfig": "P1_剧组总控 (项目名 & 全局画风)",
    "P1_AssetPromptHub": "P1_资产总控 & 提示词中枢",
    "P1_AssetGenerator": "P1_核心资产生成引擎 (Multi-Model)",
    "P1_CharacterCardComposer": "P1_角色/表情/道具卡 7版式排版器",
    "P1_ScenePanoramaSlicer": "P1_360°全景多机位空镜切片器",
    "P1_360ScenePromptHub": "P1_360°场景总控 & 提示词中枢",
    "P1_360SceneGenerator": "P1_360°全景空镜生成器 (Qwen2.1/Turbo · H3-Image · 无LoRA)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
