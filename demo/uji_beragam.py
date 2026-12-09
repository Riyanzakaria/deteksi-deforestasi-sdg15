"""Menilai sekumpulan citra yang beragam sekaligus lalu menyusun
lembar ringkasannya: tiap citra dengan bacaan modelnya di bawahnya.
Dipakai untuk memeriksa perilaku model di banyak jenis citra.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent

LABELS = [
    "agriculture", "artisinal_mine", "bare_ground", "blooming", "blow_down",
    "clear", "cloudy", "conventional_mine", "cultivation", "habitation",
    "haze", "partly_cloudy", "primary", "road", "selective_logging",
    "slash_burn", "water",
]
THRESHOLD = {
    "agriculture": 0.13, "artisinal_mine": 0.21, "bare_ground": 0.12,
    "blooming": 0.06, "blow_down": 0.95, "clear": 0.25, "cloudy": 0.21,
    "conventional_mine": 0.20, "cultivation": 0.10, "habitation": 0.24,
    "haze": 0.16, "partly_cloudy": 0.10, "primary": 0.24, "road": 0.17,
    "selective_logging": 0.06, "slash_burn": 0.05, "water": 0.18,
}
INTI = {"slash_burn", "selective_logging", "artisinal_mine", "conventional_mine"}
NAMA = {
    "agriculture": "Pertanian", "artisinal_mine": "Tambang rakyat",
    "bare_ground": "Tanah terbuka", "blooming": "Vegetasi berbunga",
    "blow_down": "Pohon tumbang alami", "clear": "Langit cerah",
    "cloudy": "Mendung penuh", "conventional_mine": "Tambang besar",
    "cultivation": "Ladang skala kecil", "habitation": "Permukiman",
    "haze": "Berkabut/asap", "partly_cloudy": "Berawan sebagian",
    "primary": "Hutan utuh", "road": "Jalan", "selective_logging": "Penebangan pilihan",
    "slash_burn": "Bekas tebang bakar", "water": "Perairan",
}

DAFTAR = [
    # (berkas, judul tampil)
    ("indonesia/sawit_kalimantan_sentinel2.jpg", "Sawit Kalimantan (Sentinel-2)"),
    ("indonesia/lahan_terbuka_kalimantan_sentinel2.jpg", "Lahan dibuka, Kalimantan"),
    ("indonesia/sungai_kalimantan_sentinel2.jpg", "Sungai di hutan Kalimantan"),
    ("indonesia/hutan_kalimantan_sentinel2.jpg", "Hutan rawa Kalimantan"),
    ("contoh/train_5793__clear+conventional_mine+primary+water.jpg", "Data uji: tambang besar"),
    ("contoh/train_82__blooming+clear+cultivation+habitation+primary+slash_burn.jpg", "Data uji: bekas tebang bakar"),
    ("contoh_acak/train_33601__clear+primary+selective_logging.jpg", "Data uji: penebangan pilihan"),
    ("contoh_acak/train_6306__cloudy.jpg", "Data uji: mendung penuh"),
    ("contoh_acak/train_4524__agriculture+clear+habitation+primary+road+water.jpg", "Data uji: desa dan pertanian"),
    ("contoh_acak/train_19501__artisinal_mine+bare_ground+partly_cloudy+primary+road+water.jpg", "Data uji: tambang rakyat"),
]

siapkan = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = models.resnet50(weights=None)
model.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(model.fc.in_features, 17))
model.load_state_dict(torch.load(ROOT / "model_terbaik.pt", map_location="cpu", weights_only=True))
model.eval()

hasil_semua = []
sel = []
LEBAR, TINGGI_SEL = 300, 400
for berkas, judul in DAFTAR:
    img = Image.open(ROOT / berkas).convert("RGB")
    with torch.no_grad():
        prob = torch.sigmoid(model(siapkan(img).unsqueeze(0))).numpy()[0]
    skor = {lab: float(prob[i]) for i, lab in enumerate(LABELS)}
    kena = [lab for lab in LABELS if skor[lab] >= THRESHOLD[lab]]
    inti = [lab for lab in kena if lab in INTI]
    urutan = sorted(LABELS, key=lambda l: -skor[l])
    ringkas = ", ".join(f"{NAMA[l]} {skor[l] * 100:.0f}%" for l in urutan[:3])
    status = ("INDIKASI: " + ", ".join(NAMA[l] for l in inti)) if inti else "tidak ada indikasi inti"
    hasil_semua.append({"berkas": berkas, "judul": judul, "teratas": ringkas, "status": status})
    kanvas = Image.new("RGB", (LEBAR, TINGGI_SEL), "white")
    kanvas.paste(img.resize((LEBAR, 256)), (0, 0))
    d = ImageDraw.Draw(kanvas)
    d.text((8, 264), judul, fill="black")
    baris = ringkas.split(", ")
    for i, b in enumerate(baris):
        d.text((8, 286 + i * 20), b, fill="black")
    d.text((8, 352), status, fill=(178, 34, 34) if inti else (34, 120, 34))
    sel.append(kanvas)

kolom = 3
baris_n = (len(sel) + kolom - 1) // kolom
lembar = Image.new("RGB", (LEBAR * kolom, TINGGI_SEL * baris_n), "white")
for i, s in enumerate(sel):
    lembar.paste(s, ((i % kolom) * LEBAR, (i // kolom) * TINGGI_SEL))
lembar.save(ROOT / "hasil-beragam.png")
print(json.dumps(hasil_semua, indent=1, ensure_ascii=False))
print("lembar tersimpan: hasil-beragam.png")
