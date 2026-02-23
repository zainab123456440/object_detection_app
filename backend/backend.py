from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
from PIL import Image, ImageDraw, ImageFont
import io
import base64

app = FastAPI(title="Object Detection API app")

# Allow requests from frontend (Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Hugging Face object detection model
detector = pipeline("object-detection", model="facebook/detr-resnet-50")


def draw_boxes(image, results, threshold=0.3):
    """Draw bounding boxes with labels."""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    for obj in results:
        score = obj["score"]
        if score < threshold:
            continue
        box = obj["box"]
        label = obj["label"]

        draw.rectangle(
            [box["xmin"], box["ymin"], box["xmax"], box["ymax"]],
            outline="red",
            width=3,
        )

        text = f"{label} {score:.2f}"

        # 🔧 FIX 1: use textbbox() instead of deprecated textsize()
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle(
            [
                (box["xmin"], box["ymin"] - text_height - 4),
                (box["xmin"] + text_width + 4, box["ymin"]),
            ],
            fill="red",
        )
        draw.text(
            (box["xmin"] + 2, box["ymin"] - text_height - 2),
            text,
            fill="white",
            font=font,
        )
    return image


@app.post("/detect")
async def detect(file: UploadFile = File(...), threshold: float = 0.3):
    """Detect objects in uploaded image."""
    # 🔧 FIX 2: safely check file content type
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Run object detection
    results = detector(image)

    # Draw bounding boxes
    labeled_img = draw_boxes(image.copy(), results, threshold)

    # Convert labeled image to base64
    buffer = io.BytesIO()
    labeled_img.save(buffer, format="PNG")
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {"detections": results, "image_base64": img_str}


# Run using: uvicorn main:app --reload
if __name__ == "__main__" :
 import uvicorn 
 uvicorn.run("backend:app", host="127.0.0.1", port= 8000, reload= True)
    