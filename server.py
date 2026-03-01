import io
import os
import time
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ultralytics import YOLO
from PIL import Image

app = FastAPI()

# 1. Fixed CORS: Allow your frontend to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model - Ensure this path is correct relative to this script
MODEL_PATH = "model-folders/pretrained_model.pt"
if not os.path.exists(MODEL_PATH):
    print(f"WARNING: Model not found at {MODEL_PATH}. Check your folders!")

model = YOLO(MODEL_PATH)

# Setup directories
RAW_DIR = "collected_local_images"
ANNOTATED_DIR = "annotated_results"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        # Read uploaded bytes
        contents = await file.read()
        
        # Convert bytes to PIL Image then to OpenCV BGR
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # Run Inference
        results = model.predict(source=frame, conf=0.25)
        
        # Use YOLO's built-in plotting (draws boxes and labels automatically)
        annotated_frame = results[0].plot()

        # Save the result
        filename = f"det_{int(time.time())}.jpg"
        annotated_path = os.path.join(ANNOTATED_DIR, filename)
        cv2.imwrite(annotated_path, annotated_frame)

        # Return the actual image file
        return FileResponse(annotated_path, media_type="image/jpeg")

    except Exception as e:
        print(f"Error during detection: {e}")
        # Throwing a 500 error allows the frontend 'catch' block to trigger
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run on port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)