
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, UploadFile, File
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from src.inference import LivenessPredictor


predictor = None

MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png"
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    global predictor

    predictor = LivenessPredictor()

    yield

    predictor = None


app = FastAPI(
    title="Face Liveness Detection API",
    description=(
        "Experimental face anti-spoofing "
        "classification using MobileNetV3."
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():

    return {
        "message": "Face Liveness Detection API",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "device": str(predictor.device)
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG are supported."
        )

    contents = file.file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 5 MB."
        )

    try:

        image = Image.open(BytesIO(contents))

        if image.width * image.height > 20000000:

            raise HTTPException(
                status_code=413,
                detail="Image dimensions too large."
            )

        image.load()

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    return predictor.predict(image)
