import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import io
from PIL import Image
import torchvision.transforms as transforms
from model import UNetGenerator

app = FastAPI(title="Pix2Pix Image Restoration")

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.backends.mps.is_available():
    device = torch.device('mps')

print(f"Using device: {device}")


# Model Initialization
# Config confirmed as num_downs=7
model = UNetGenerator(input_nc=3, output_nc=3, num_downs=7, ngf=64).to(device)

CHECKPOINT_PATH = "v10_v2_1_ep25.pth"
# CHECKPOINT_PATH = "kiyas20.pth"
# CHECKPOINT_PATH = "vfinal2_43_latest_checkpoint.pth"

try:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = None
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'generator_state_dict' in checkpoint:
            state_dict = checkpoint['generator_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'netG' in checkpoint:
            state_dict = checkpoint['netG']
        elif 'G_state' in checkpoint:
            state_dict = checkpoint['G_state']
        else:
             state_dict = checkpoint
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    print("Model loaded successfully!")
    model.eval()
except Exception as e:
    print(f"Error loading model: {e}")
    # Fallback
    model = UNetGenerator(input_nc=3, output_nc=3, num_downs=7, ngf=64).to(device)

# Base transform for converting to tensor (without resize)
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

@app.get("/config")
async def get_config():
    return {"checkpoint": CHECKPOINT_PATH}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # 1. Resize maintaining aspect ratio
        target_size = 512
        w, h = image.size
        scale = target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        image = image.resize((new_w, new_h), Image.BICUBIC)
        
        # 2. Pad to square (512x512)
        # Create a gray background (127, 127, 127) which maps to ~0 after normalization
        new_image = Image.new("RGB", (target_size, target_size), (127, 127, 127))
        paste_x = (target_size - new_w) // 2
        paste_y = (target_size - new_h) // 2
        new_image.paste(image, (paste_x, paste_y))
        
        # 3. Preprocess
        input_tensor = to_tensor(new_image).unsqueeze(0).to(device)
        
        # 4. Inference
        with torch.no_grad():
            output_tensor = model(input_tensor)
        
        # 5. Postprocess
        output_tensor = (output_tensor + 1) / 2.0
        output_tensor = torch.clamp(output_tensor, 0, 1)
        output_image_full = transforms.ToPILImage()(output_tensor.squeeze(0).cpu())
        
        # 6. Crop back to original content area
        # We need to crop out the padding
        output_image_cropped = output_image_full.crop((paste_x, paste_y, paste_x + new_w, paste_y + new_h))
        
        # Save to buffer
        buffer = io.BytesIO()
        output_image_cropped.save(buffer, format="JPEG")
        buffer.seek(0)
        
        return Response(content=buffer.getvalue(), media_type="image/jpeg")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# Serves static files (Frontend)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
