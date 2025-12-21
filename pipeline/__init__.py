# pipeline/__init__.py

from .trainval import train
from .torchvideofolder import VideoFolderCustom

__all__ = ["train", "VideoFolderCustom"]