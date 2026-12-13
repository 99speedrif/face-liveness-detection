from pathlib import Path
import hashlib
import cv2
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Configuration
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

IMAGE_SIZE = 224
FRAMES_PER_VIDEO = 10
RANDOM_SEED = 42

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load metadata
df = pd.read_csv(RAW_DIR / "masks.csv")

# Validate source files
for _, row in df.iterrows():
    for column in ["photo", "attack"]:
        path = RAW_DIR / row[column]

        if not path.is_file():
            raise FileNotFoundError(path)

print(f"Validated {len(df)} subjects.")

# Assign subject IDs
df["subject_id"] = df["photo"].apply(
    lambda path: Path(path).stem
)

# Split subjects before extracting frames
train, remaining = train_test_split(
    df, test_size=0.4, random_state=RANDOM_SEED
)

val, test = train_test_split(
    remaining, test_size=0.5, random_state=RANDOM_SEED
)

splits = {
    "train": train,
    "val": val,
    "test": test
}

# Track processed images
records = []
seen_hashes = set()

stats = {
    "saved": 0,
    "unreadable": 0,
    "low_resolution": 0,
    "duplicates": 0,
    "write_failed": 0
}


def save_image(image, split, label, filename, subject_id):
    """Validate, resize and save an image."""

    if image is None:
        stats["unreadable"] += 1
        return

    height, width = image.shape[:2]

    if min(height, width) < 64:
        stats["low_resolution"] += 1
        return

    # Detect exact duplicate images
    image_hash = hashlib.sha256(
        image.tobytes()
    ).hexdigest()

    if image_hash in seen_hashes:
        stats["duplicates"] += 1
        return

    # Resize image
    image = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Create output directory
    output_folder = OUTPUT_DIR / split / label
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / filename

    if not cv2.imwrite(str(output_path), image):
        stats["write_failed"] += 1
        return

    seen_hashes.add(image_hash)

    # Record processed image metadata
    records.append({
        "path": output_path.as_posix(),
        "subject_id": subject_id,
        "split": split,
        "label": label
    })

    stats["saved"] += 1


def extract_frames(video_path):
    """Extract evenly spaced frames from a video."""

    cap = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return frames

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            return frames

        indices = np.linspace(
            0,
            total_frames - 1,
            min(FRAMES_PER_VIDEO, total_frames),
            dtype=int
        )

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = cap.read()

            if success:
                frames.append(frame)
            else:
                stats["unreadable"] += 1

    finally:
        cap.release()

    return frames


# Process each dataset split
for split_name, split_df in splits.items():

    print(f"\nProcessing {split_name} split...")

    for _, row in split_df.iterrows():

        subject_id = row["subject_id"]

        # Process genuine photo
        photo_path = RAW_DIR / row["photo"]
        image = cv2.imread(str(photo_path))

        save_image(
            image,
            split_name,
            "live",
            f"{subject_id}.jpg",
            subject_id
        )

        # Process attack video
        video_path = RAW_DIR / row["attack"]
        frames = extract_frames(video_path)

        for i, frame in enumerate(frames):

            save_image(
                frame,
                split_name,
                "spoof",
                f"{subject_id}_{i}.jpg",
                subject_id
            )

        print(
            f"Subject {subject_id}: "
            f"{len(frames)} attack frames extracted"
        )


# Generate dataset report
report = pd.DataFrame(
    records,
    columns=["path", "subject_id", "split", "label"]
)

report.to_csv(
    REPORT_DIR / "dataset_metadata.csv",
    index=False
)

pd.DataFrame([stats]).to_csv(
    REPORT_DIR / "data_quality.csv",
    index=False
)

print("\n===== DATA QUALITY REPORT =====")

for key, value in stats.items():
    print(f"{key}: {value}")

print("\n===== DATASET DISTRIBUTION =====")
print(report.groupby(["split", "label"]).size())

print("\nData pipeline completed!")