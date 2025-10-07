
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict

class YOLODetector(nn.Module):
    """
    YOLO-style object detection model for automotive applications.
    Optimized for real-time inference on embedded systems.
    """

    def __init__(self, num_classes: int = 20, anchors: List[Tuple[int, int]] = None):
        super(YOLODetector, self).__init__()

        self.num_classes = num_classes
        self.num_anchors = len(anchors) if anchors else 3
        self.anchors = anchors or [(10, 13), (16, 30), (33, 23)]

        # Backbone (feature extractor)
        self.backbone = self._build_backbone()

        # Detection head
        self.detection_head = nn.Conv2d(
            256, 
            self.num_anchors * (5 + num_classes),  # 5 = x, y, w, h, confidence
            kernel_size=1
        )

    def _build_backbone(self) -> nn.Sequential:
        """Build efficient backbone for feature extraction."""
        return nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for object detection.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Detection tensor of shape (B, num_anchors * (5 + num_classes), H', W')
        """
        # Extract features
        features = self.backbone(x)

        # Generate detections
        detections = self.detection_head(features)

        return detections

    def decode_predictions(self, predictions: torch.Tensor, 
                         confidence_threshold: float = 0.5) -> List[Dict]:
        """
        Decode raw predictions into bounding boxes and class probabilities.

        Args:
            predictions: Raw model output
            confidence_threshold: Minimum confidence for detection

        Returns:
            List of detection dictionaries
        """
        batch_size = predictions.size(0)
        grid_h, grid_w = predictions.shape[-2:]

        # Reshape predictions
        predictions = predictions.view(
            batch_size, self.num_anchors, 5 + self.num_classes, grid_h, grid_w
        ).permute(0, 1, 3, 4, 2).contiguous()

        detections = []

        for b in range(batch_size):
            batch_detections = []

            for a in range(self.num_anchors):
                for i in range(grid_h):
                    for j in range(grid_w):
                        detection = predictions[b, a, i, j]

                        # Extract components
                        x, y, w, h, confidence = detection[:5]
                        class_probs = detection[5:]

                        # Apply confidence threshold
                        if confidence > confidence_threshold:
                            # Convert grid coordinates to image coordinates
                            x_center = (j + torch.sigmoid(x)) / grid_w
                            y_center = (i + torch.sigmoid(y)) / grid_h
                            width = self.anchors[a][0] * torch.exp(w) / 416  # Assuming 416x416 input
                            height = self.anchors[a][1] * torch.exp(h) / 416

                            # Get class prediction
                            class_id = torch.argmax(class_probs).item()
                            class_confidence = torch.softmax(class_probs, dim=0)[class_id].item()

                            batch_detections.append({
                                'bbox': [x_center.item(), y_center.item(), width.item(), height.item()],
                                'confidence': confidence.item(),
                                'class_id': class_id,
                                'class_confidence': class_confidence
                            })

            detections.append(batch_detections)

        return detections

    def non_max_suppression(self, detections: List[Dict], 
                           iou_threshold: float = 0.5) -> List[Dict]:
        """
        Apply Non-Maximum Suppression to remove duplicate detections.

        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for NMS

        Returns:
            Filtered list of detections
        """
        if not detections:
            return []

        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)

        filtered_detections = []

        while detections:
            # Take the detection with highest confidence
            best_detection = detections.pop(0)
            filtered_detections.append(best_detection)

            # Remove detections with high IoU overlap
            detections = [
                det for det in detections 
                if self._calculate_iou(best_detection['bbox'], det['bbox']) < iou_threshold
            ]

        return filtered_detections

    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Convert center coordinates to corner coordinates
        x1_min, y1_min = x1 - w1/2, y1 - h1/2
        x1_max, y1_max = x1 + w1/2, y1 + h1/2
        x2_min, y2_min = x2 - w2/2, y2 - h2/2
        x2_max, y2_max = x2 + w2/2, y2 + h2/2

        # Calculate intersection
        intersection_x_min = max(x1_min, x2_min)
        intersection_y_min = max(y1_min, y2_min)
        intersection_x_max = min(x1_max, x2_max)
        intersection_y_max = min(y1_max, y2_max)

        if intersection_x_max <= intersection_x_min or intersection_y_max <= intersection_y_min:
            return 0.0

        intersection_area = (intersection_x_max - intersection_x_min) * (intersection_y_max - intersection_y_min)

        # Calculate union
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - intersection_area

        return intersection_area / union_area if union_area > 0 else 0.0

# Example usage
def create_detector():
    """Create a YOLO detector for automotive object detection."""
    # Common automotive classes: car, truck, pedestrian, cyclist, traffic_light, etc.
    automotive_classes = [
        'car', 'truck', 'bus', 'motorcycle', 'bicycle', 
        'pedestrian', 'traffic_light', 'traffic_sign', 
        'road_sign', 'lane_marker'
    ]

    detector = YOLODetector(num_classes=len(automotive_classes))
    print(f"Created YOLO detector with {len(automotive_classes)} automotive classes")

    return detector

if __name__ == "__main__":
    detector = create_detector()

    # Test forward pass
    x = torch.randn(1, 3, 416, 416)
    output = detector(x)
    print(f"Output shape: {output.shape}")
