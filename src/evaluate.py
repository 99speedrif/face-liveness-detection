
from pathlib import Path
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# Configuration
DATA_DIR = Path("data/processed/test")
MODEL_PATH = Path("models/best_model.pt")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load test dataset
test_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print(f"Test images: {len(test_dataset)}")
print("Classes:", test_dataset.class_to_idx)

# Load saved checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

# Verify class mapping
assert (
    checkpoint["class_to_idx"]
    == test_dataset.class_to_idx
), "Class mapping mismatch!"

# Rebuild model architecture
model = models.mobilenet_v3_small(
    weights=None
)

in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    in_features, 2
)

# Load trained weights
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

# Run inference
all_labels = []
all_predictions = []

with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.tolist())

        all_predictions.extend(
            predictions.cpu().tolist()
        )

# Calculate classification metrics
accuracy = accuracy_score(
    all_labels, all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=["live", "spoof"],
    zero_division=0
)

print("\n===== TEST RESULTS =====")
print(f"Accuracy: {accuracy:.2%}")
print(f"Macro F1: {macro_f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(report)

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

print("Confusion matrix:")
print(cm)

# Anti-spoofing error rates
# Rows: actual class
# Columns: predicted class
live_correct = int(cm[0, 0])
live_rejected = int(cm[0, 1])
spoof_accepted = int(cm[1, 0])
spoof_correct = int(cm[1, 1])

apcer = spoof_accepted / (
    spoof_accepted + spoof_correct
)

bpcer = live_rejected / (
    live_rejected + live_correct
)

acer = (apcer + bpcer) / 2

print("\n===== ANTI-SPOOFING METRICS =====")
print(f"APCER: {apcer:.2%}")
print(f"BPCER: {bpcer:.2%}")
print(f"ACER:  {acer:.2%}")

# Save confusion matrix visualization
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Live", "Spoof"]
)

display.plot(cmap="Blues")

plt.title("Face Liveness - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.close()

# Save evaluation metrics
metrics = {
    "checkpoint_epoch": checkpoint["epoch"],
    "test_images": len(test_dataset),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "apcer": float(apcer),
    "bpcer": float(bpcer),
    "acer": float(acer),
    "confusion_matrix": cm.tolist()
}

with open(
    REPORT_DIR / "evaluation_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

with open(
    REPORT_DIR / "classification_report.txt",
    "w"
) as file:

    file.write(report)

print("\nEvaluation completed!")
print("Results saved to reports/")
