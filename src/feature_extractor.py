from typing import Final

import cv2
import numpy as np
import timm
import torch
from torchvision import transforms


class FeatureExtractor:

    # MODEL_NAME: Final[str] = "vit_small_patch14_dinov2"
    MODEL_NAME: Final[str] = "tf_efficientnet_b0"

    def __init__(self, device: str | None = None) -> None:

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = (
            timm.create_model(
                self.MODEL_NAME,
                pretrained=True,
                num_classes=0,
            )
            .eval()
            .to(self.device)
        )

        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.485, 0.456, 0.406),
                    (0.229, 0.224, 0.225),
                ),
            ]
        )

    @torch.inference_mode()
    def extract(self, image: np.ndarray) -> np.ndarray:

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        embedding = self.model(tensor)

        embedding = embedding.squeeze().cpu().numpy().astype(np.float32)

        embedding /= np.linalg.norm(embedding)

        return embedding