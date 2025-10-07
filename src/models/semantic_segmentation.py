
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

class SegmentationModel(nn.Module):
    """
    Semantic segmentation model for automotive scene understanding.
    Based on U-Net architecture optimized for embedded deployment.
    """

    def __init__(self, num_classes: int = 19, input_channels: int = 3):
        super(SegmentationModel, self).__init__()

        self.num_classes = num_classes

        # Encoder (downsampling path)
        self.encoder = self._build_encoder(input_channels)

        # Decoder (upsampling path)
        self.decoder = self._build_decoder()

        # Final classification layer
        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)

    def _build_encoder(self, input_channels: int) -> nn.ModuleDict:
        """Build encoder with skip connections."""
        encoder = nn.ModuleDict({
            'conv1': self._double_conv(input_channels, 64),
            'conv2': self._double_conv(64, 128),
            'conv3': self._double_conv(128, 256),
            'conv4': self._double_conv(256, 512),
            'conv5': self._double_conv(512, 1024),
        })
        return encoder

    def _build_decoder(self) -> nn.ModuleDict:
        """Build decoder with skip connections."""
        decoder = nn.ModuleDict({
            'upconv4': nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2),
            'conv4': self._double_conv(1024, 512),
            'upconv3': nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            'conv3': self._double_conv(512, 256),
            'upconv2': nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            'conv2': self._double_conv(256, 128),
            'upconv1': nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            'conv1': self._double_conv(128, 64),
        })
        return decoder

    def _double_conv(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Double convolution block with batch normalization."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for semantic segmentation.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Segmentation logits of shape (B, num_classes, H, W)
        """
        # Encoder path with skip connections
        skip_connections = {}

        # Level 1
        x1 = self.encoder['conv1'](x)
        skip_connections['conv1'] = x1
        x = F.max_pool2d(x1, 2)

        # Level 2
        x2 = self.encoder['conv2'](x)
        skip_connections['conv2'] = x2
        x = F.max_pool2d(x2, 2)

        # Level 3
        x3 = self.encoder['conv3'](x)
        skip_connections['conv3'] = x3
        x = F.max_pool2d(x3, 2)

        # Level 4
        x4 = self.encoder['conv4'](x)
        skip_connections['conv4'] = x4
        x = F.max_pool2d(x4, 2)

        # Bottom level
        x = self.encoder['conv5'](x)

        # Decoder path with skip connections
        # Level 4
        x = self.decoder['upconv4'](x)
        x = torch.cat([x, skip_connections['conv4']], dim=1)
        x = self.decoder['conv4'](x)

        # Level 3
        x = self.decoder['upconv3'](x)
        x = torch.cat([x, skip_connections['conv3']], dim=1)
        x = self.decoder['conv3'](x)

        # Level 2
        x = self.decoder['upconv2'](x)
        x = torch.cat([x, skip_connections['conv2']], dim=1)
        x = self.decoder['conv2'](x)

        # Level 1
        x = self.decoder['upconv1'](x)
        x = torch.cat([x, skip_connections['conv1']], dim=1)
        x = self.decoder['conv1'](x)

        # Final classification
        x = self.classifier(x)

        return x

    def predict(self, x: torch.Tensor, apply_softmax: bool = True) -> torch.Tensor:
        """
        Generate segmentation predictions.

        Args:
            x: Input tensor
            apply_softmax: Whether to apply softmax to logits

        Returns:
            Segmentation predictions
        """
        logits = self.forward(x)

        if apply_softmax:
            return F.softmax(logits, dim=1)
        else:
            return logits

    def get_class_predictions(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions (argmax of logits)."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

class CityScapesSegmentation(SegmentationModel):
    """
    Segmentation model specifically configured for Cityscapes dataset.
    Commonly used for automotive scene understanding.
    """

    CITYSCAPES_CLASSES = [
        'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
        'traffic_light', 'traffic_sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck', 'bus',
        'train', 'motorcycle', 'bicycle'
    ]

    def __init__(self):
        super().__init__(num_classes=len(self.CITYSCAPES_CLASSES))
        self.class_names = self.CITYSCAPES_CLASSES

    def get_class_colors(self):
        """Get color map for visualization."""
        colors = [
            (128, 64, 128),   # road
            (244, 35, 232),   # sidewalk
            (70, 70, 70),     # building
            (102, 102, 156),  # wall
            (190, 153, 153),  # fence
            (153, 153, 153),  # pole
            (250, 170, 30),   # traffic light
            (220, 220, 0),    # traffic sign
            (107, 142, 35),   # vegetation
            (152, 251, 152),  # terrain
            (70, 130, 180),   # sky
            (220, 20, 60),    # person
            (255, 0, 0),      # rider
            (0, 0, 142),      # car
            (0, 0, 70),       # truck
            (0, 60, 100),     # bus
            (0, 80, 100),     # train
            (0, 0, 230),      # motorcycle
            (119, 11, 32),    # bicycle
        ]
        return colors

def create_automotive_segmentation_model():
    """Create segmentation model for automotive applications."""
    model = CityScapesSegmentation()

    print(f"Created segmentation model with {len(model.CITYSCAPES_CLASSES)} classes:")
    for i, class_name in enumerate(model.CITYSCAPES_CLASSES):
        print(f"  {i}: {class_name}")

    return model

if __name__ == "__main__":
    model = create_automotive_segmentation_model()

    # Test forward pass
    x = torch.randn(1, 3, 512, 1024)  # Typical automotive camera resolution
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Test class predictions
    predictions = model.get_class_predictions(x)
    print(f"Class predictions shape: {predictions.shape}")
