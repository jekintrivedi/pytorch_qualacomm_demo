"""
Neural network models optimized for automotive applications.
"""

from .cnn_model import EfficientCNN
from .object_detection import YOLODetector
from .semantic_segmentation import SegmentationModel

__all__ = ['EfficientCNN', 'YOLODetector', 'SegmentationModel']
