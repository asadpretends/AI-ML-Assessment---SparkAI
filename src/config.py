import os

class Config:
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    DATA_URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
    
    IMG_SIZE = 224
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 10
    
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    MODEL_SAVE_PATH = "model_best.pth"
