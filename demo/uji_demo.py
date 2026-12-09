"""Uji kepala untuk demo: muat model, nilai keempat citra contoh, dan
bandingkan label yang terdeteksi dengan label sebenarnya dari dataset.
Logikanya sama persis dengan app.py, hanya tanpa tampilan Streamlit.
"""
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

LABELS = ["agriculture", "artisinal_mine", "bare_ground", "blooming", "blow_down",
          "clear", "cloudy", "conventional_mine", "cultivation", "habitation",
          "haze", "partly_cloudy", "primary", "road", "selective_logging",
          "slash_burn", "water"]
THRESHOLD = {"agriculture": 0.13, "artisinal_mine": 0.21, "bare_ground": 0.12,
             "blooming": 0.06, "blow_down": 0.95, "clear": 0.25, "cloudy": 0.21,
             "conventional_mine": 0.20, "cultivation": 0.10, "habitation": 0.24,
             "haze": 0.16, "partly_cloudy": 0.10, "primary": 0.24, "road": 0.17,
             "selective_logging": 0.06, "slash_burn": 0.05, "water": 0.18}

root = Path(__file__).resolve().parent
model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 17))
state = torch.load(root / "model_terbaik.pt", map_location="cpu", weights_only=True)
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
model.load_state_dict(state)
model.eval()
print("model termuat, parameter:", sum(p.numel() for p in model.parameters()))

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

for berkas in sorted((root / "contoh").glob("*.jpg")):
    gambar = Image.open(berkas).convert("RGB")
    with torch.no_grad():
        peluang = torch.sigmoid(model(tf(gambar).unsqueeze(0))).numpy()[0]
    terdeteksi = [LABELS[i] for i in range(17) if peluang[i] >= THRESHOLD[LABELS[i]]]
    asli = berkas.stem.split("__", 1)[1].split("+")
    print()
    print(berkas.name)
    print("  sebenarnya :", ", ".join(asli))
    print("  terdeteksi :", ", ".join(terdeteksi))
