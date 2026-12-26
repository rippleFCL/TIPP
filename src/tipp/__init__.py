"""tipp: Terrible Image Processing Pipeline."""

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, PortRef, PortRefs, PortSpec, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PatchbayError, PipelinePatchbay
from tipp.pipeline import Engine, Pipeline, PipelineError
from tipp.plugin import ConfigError, Plugin
from tipp.system import SystemPlugin
from tipp.web import WebPlugin

__all__ = [
    "Block",
    "BaseConfig",
    "BlockConfig",
    "ConfigError",
    "Engine",
    "Frame",
    "PatchbayError",
    "Pipeline",
    "PipelineError",
    "PipelinePatchbay",
    "Plugin",
    "PortRef",
    "PortRefs",
    "PortSpec",
    "RuntimeConfig",
    "SystemPlugin",
    "WebPlugin",
]


def main() -> None:
    from tipp.cli import main as cli_main

    cli_main()
