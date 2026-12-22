"""FastEq-XL for frozen Prophet models with dynamic edge weights."""

from .adapter import DynamicConv, install

__all__ = ["DynamicConv", "install"]
