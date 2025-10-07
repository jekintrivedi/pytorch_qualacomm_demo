
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

class EfficientCNN(nn.Module):
    """
    Efficient CNN model for automotive computer vision tasks.
    Optimized for deployment on Qualcomm hardware.
    """

    def __init__(self, num_classes: int = 10, input_channels: int = 3):
        super(EfficientCNN, self).__init__()

        # Convolutional layers with batch normalization
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Adaptive pooling for variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        # Global pooling and classification
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

    def get_model_size(self) -> int:
        """Calculate model size in parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_flops_estimate(self, input_size: Tuple[int, int, int, int]) -> int:
        """Estimate FLOPs for given input size."""
        batch_size, channels, height, width = input_size

        # Simplified FLOP estimation
        flops = 32 * 3 * 3 * channels * height * width
        flops += 64 * 32 * 3 * 3 * (height // 2) * (width // 2)
        flops += 128 * 64 * 3 * 3 * (height // 4) * (width // 4)
        flops += 128 * 4 * 4 * 256 + 256 * num_classes

        return flops * batch_size

# Example usage and training loop
def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EfficientCNN(num_classes=10).to(device)

    print(f"Model parameters: {model.get_model_size():,}")
    print(f"Estimated FLOPs: {model.get_flops_estimate((1, 3, 224, 224)):,}")

    return model

if __name__ == "__main__":
    model = train_model()
