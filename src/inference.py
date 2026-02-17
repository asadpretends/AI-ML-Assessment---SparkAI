import torch
from torchvision import transforms
from PIL import Image
import io
import os
from .config import Config
from .model import get_model
from .data import get_dataloaders

class InferenceEngine:
    def __init__(self, model_name='resnet'):
        self.device = Config.DEVICE
        self.model_name = model_name
        
        # Load class names
        # For this assessment with Ants vs Bees, we hardcode them to avoid 
        # dependency on the dataset presence during inference (e.g. in Docker).
        # In a real system, these would be loaded from a config artifact saved during training.
        self.class_names = ['ants', 'bees']

        self.model = get_model(model_name, num_classes=len(self.class_names))
        
        model_path = f"{model_name}_{Config.MODEL_SAVE_PATH}"
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print(f"Warning: Model weights not found at {model_path}")
            
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(Config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict(self, image_bytes):
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            
        return {
            "class": self.class_names[pred.item()],
            "confidence": float(conf.item())
        }
