from fastapi import FastAPI, File, UploadFile, HTTPException
from src.inference import InferenceEngine
from src.config import Config
import uvicorn
import os

app = FastAPI(title="Image Classifier API")

# Initialize inference engine
# Default to resnet unless specified
model_name = os.environ.get("MODEL_NAME", "resnet")
engine = InferenceEngine(model_name=model_name)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Image Classifier API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    contents = await file.read()
    try:
        result = engine.predict(contents)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
