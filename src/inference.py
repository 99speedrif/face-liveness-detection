
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


class LivenessPredictor:

    def __init__(
        self,
        model_path="models/best_model.pt"
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        checkpoint = torch.load(
            Path(model_path),
            map_location=self.device,
            weights_only=True
        )

        self.idx_to_class = {
            index: label
            for label, index
            in checkpoint["class_to_idx"].items()
        }

        self.model = models.mobilenet_v3_small(
            weights=None
        )

        in_features = (
            self.model.classifier[-1].in_features
        )

        self.model.classifier[-1] = nn.Linear(
            in_features, 2
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print(f"Model loaded on {self.device}")

    def predict(self, image: Image.Image):

        start = perf_counter()

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.inference_mode():

            outputs = self.model(tensor)

            probabilities = torch.softmax(
                outputs, dim=1
            )[0]

            confidence, prediction = (
                probabilities.max(dim=0)
            )

        prediction = prediction.item()
        confidence = confidence.item()

        scores = {
            self.idx_to_class[i]: round(score, 4)
            for i, score
            in enumerate(probabilities.cpu().tolist())
        }

        elapsed = (perf_counter() - start) * 1000

        return {
            "prediction": self.idx_to_class[prediction],
            "confidence": round(confidence, 4),
            "probabilities": scores,
            "inference_time_ms": round(elapsed, 2)
        }
