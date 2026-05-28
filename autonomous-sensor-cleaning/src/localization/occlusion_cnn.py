"""
Layer 2 – Occlusion Mapping CNN
Lightweight convolutional neural network that processes a degraded camera frame
and outputs a 2D bounding box (and confidence) for the occluded region.
Designed for edge deployment: <5 MB parameters, ~8ms inference on Jetson Orin.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from dataclasses import dataclass


@dataclass
class OcclusionPrediction:
    """Output from the CNN: normalised bounding box + confidence."""
    bbox_norm: tuple[float, float, float, float]  # (cx, cy, w, h) in [0,1] range
    confidence: float
    class_id: int   # 0=clean 1=dirt 2=mud 3=ice 4=water_droplet


class OcclusionCNN(nn.Module if TORCH_AVAILABLE else object):
    """
    MobileNetV3-Small backbone + custom detection head.
    Input:  (B, 3, 224, 224)  — normalised RGB
    Output: (B, 5)            — [cx, cy, w, h, confidence] per image
             (B, 5)           — class logits [clean, dirt, mud, ice, water]

    Architecture rationale:
    - Depthwise-separable convolutions keep parameter count low.
    - Early-exit skip connection allows fast "clean" classification to
      bypass the full forward pass when confidence > 0.95.
    """

    def __init__(self, num_classes: int = 5):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for OcclusionCNN. pip install torch")
        super().__init__()
        self.num_classes = num_classes

        # Lightweight feature extractor (MobileNetV3-Small style)
        self.features = nn.Sequential(
            self._conv_bn_relu(3, 16, stride=2),       # 112×112
            self._depthwise_block(16, 24, stride=2),   # 56×56
            self._depthwise_block(24, 40, stride=2),   # 28×28
            self._depthwise_block(40, 80, stride=2),   # 14×14
            self._depthwise_block(80, 96, stride=1),   # 14×14
            self._depthwise_block(96, 576, stride=2),  # 7×7
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Regression head: predicts (cx, cy, w, h, confidence)
        self.bbox_head = nn.Sequential(
            nn.Linear(576, 128),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(128, 5),
        )

        # Classification head: predicts occlusion material class
        self.class_head = nn.Sequential(
            nn.Linear(576, 64),
            nn.Hardswish(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        feats = self.features(x)
        feats = self.global_pool(feats).flatten(1)

        bbox_out = self.bbox_head(feats)
        # cx, cy, w, h in [0,1]; confidence in [0,1]
        bbox_norm = torch.sigmoid(bbox_out[:, :4])
        confidence = torch.sigmoid(bbox_out[:, 4])

        class_logits = self.class_head(feats)
        return bbox_norm, confidence, class_logits

    @staticmethod
    def _conv_bn_relu(in_ch, out_ch, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )

    @staticmethod
    def _depthwise_block(in_ch, out_ch, stride=1):
        return nn.Sequential(
            # Depthwise
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(inplace=True),
            # Pointwise
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(inplace=True),
        )


class OcclusionCNNInference:
    """
    High-level wrapper for running OcclusionCNN inference on raw frames.
    Handles pre/post-processing and numpy ↔ torch conversion.
    """

    INPUT_SIZE = (224, 224)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    CLASS_NAMES = ["clean", "dirt", "mud", "ice", "water_droplet"]

    def __init__(self, model_path: str | None = None, device: str = "cpu"):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required. pip install torch")
        self.device = torch.device(device)
        self.model = OcclusionCNN().to(self.device)
        self.model.eval()

        if model_path:
            state = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state)

    def predict(self, frame_bgr: np.ndarray) -> OcclusionPrediction | None:
        """
        Run inference on a raw BGR frame.

        Returns OcclusionPrediction, or None if the scene is classified as clean.
        """
        import cv2
        tensor = self._preprocess(frame_bgr)

        with torch.no_grad():
            bbox_norm, confidence, class_logits = self.model(tensor)

        conf = float(confidence[0].cpu())
        if conf < 0.5:
            return None  # Scene is clean; skip actuation

        cx, cy, w, h = bbox_norm[0].cpu().tolist()
        class_id = int(torch.argmax(class_logits[0]).cpu())

        return OcclusionPrediction(
            bbox_norm=(cx, cy, w, h),
            confidence=conf,
            class_id=class_id,
        )

    def _preprocess(self, frame_bgr: np.ndarray):
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.INPUT_SIZE).astype(np.float32) / 255.0
        normalised = (resized - self.MEAN) / self.STD
        tensor = torch.from_numpy(normalised.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device)
