"""Backbone registry for hot-swapping VLM skeletons by config name."""
from __future__ import annotations

from typing import Callable, Type

from ...config import BackboneConfig
from .base import BaseVLMBackbone

BACKBONE_REGISTRY: dict[str, Type[BaseVLMBackbone]] = {}


def register_backbone(name: str) -> Callable[[Type[BaseVLMBackbone]], Type[BaseVLMBackbone]]:
    key = name.strip().lower()

    def _decorator(cls: Type[BaseVLMBackbone]) -> Type[BaseVLMBackbone]:
        BACKBONE_REGISTRY[key] = cls
        return cls

    return _decorator


def list_backbones() -> list[str]:
    return sorted(BACKBONE_REGISTRY.keys())


def build_backbone(cfg: BackboneConfig) -> BaseVLMBackbone:
    key = cfg.backbone_type.strip().lower()
    if key not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown VLM backbone {cfg.backbone_type!r}. Registered backbones: {list_backbones()}"
        )
    return BACKBONE_REGISTRY[key](cfg)
