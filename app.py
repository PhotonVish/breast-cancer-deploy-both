import io
import torch
import timm
from fastapi import FastAPI, UploadFile, File, Form
from PIL import Image
from torchvision import transforms
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()

# --- MODEL LOADING LOGIC ---
def load_model(model_type):
    if model_type == "convnext":
        model = timm.create_model('convnext_tiny', pretrained=False, num_classes=2)
        # 1. Load the checkpoint dictionary
        checkpoint = torch.load("models/convnext_model.pth", map_location="cpu", weights_only=False)
        # 2. Extract ONLY the weights and load them
        model.load_state_dict(checkpoint["model_state_dict"])
        
    else:
        # THE FIX IS HERE: Changed 'vit_tiny_patch16_224' to 'vit_base_patch16_224'
        model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=2)
        # 1. Load the checkpoint dictionary
        checkpoint = torch.load("models/vit_model.pth", map_location="cpu", weights_only=False)
        
        # 2. Extract ONLY the weights 
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint) 
    
    model.eval()
    return model

# Pre-load models to memory so prediction is instant
loaded_models = {
    "convnext": load_model("convnext"),
    "vit": load_model("vit")
}

# --- IMAGE PREPROCESSING ---
# Must be identical to the transforms in your notebooks
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- ROUTING ---

# 1. Tell FastAPI where your HTML folder is
app.mount("/static", StaticFiles(directory="static"), name="static")

# 2. Serve the HTML file on the main homepage URL
@app.get("/")
def read_index():
    return FileResponse("static/index.html")

# 3. Move the health check to a separate URL so it doesn't block the homepage
@app.get("/health")
def health_check():
    return {"status": "System Online", "project": "IDC vs Non-IDC Classification"}

# 4. The Prediction Endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...), model_choice: str = Form(...)):
    # 1. Read the uploaded image
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    
    # 2. Apply transforms
    input_tensor = transform(image).unsqueeze(0)
    
    # 3. Predict
    model = loaded_models.get(model_choice.lower(), loaded_models["convnext"])
    with torch.no_grad():
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)
        
    # 4. Map Result
    # 0 = Non-IDC (Benign/Normal), 1 = IDC (Malignant/Invasive)
    result = "IDC Positive (Invasive Ductal Carcinoma)" if predicted.item() == 1 else "Non-IDC (Negative/In-Situ)"
    
    return {
        "model_used": model_choice,
        "prediction": result,
        "class_id": predicted.item()
    }