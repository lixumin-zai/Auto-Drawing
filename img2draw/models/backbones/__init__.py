"""Pluggable VLM backbone adapters for Img2Draw."""
from .base import BackboneForwardOutput, BaseVLMBackbone
from .registry import BACKBONE_REGISTRY, build_backbone, list_backbones, register_backbone

# Auto-register built-in backbones on import
from . import qwen35 as _qwen35  # noqa: F401
from . import qwen_vl_generic as _qwen_vl_generic  # noqa: F401

__all__ = [
    "BackboneForwardOutput",
    "BaseVLMBackbone",
    "BACKBONE_REGISTRY",
    "build_backbone",
    "list_backbones",
    "register_backbone",
]
