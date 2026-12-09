"""Demo Streamlit untuk proyek Learning Problem Kelompok 10.

Cara jalan: unggah satu citra satelit, model ResNet50 hasil pelatihan
proyek ini menebak 17 label sekaligus dan menampilkan peluang tiap label
dengan threshold per label yang sudah dibekukan sejak Tahap 4. Hasilnya
adalah skrining awal, bukan penentuan akhir bahwa suatu aktivitas benar
benar terjadi di lokasi itu.
"""
import os
from pathlib import Path

import streamlit as st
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

DESKRIPSI = {
    "agriculture": "Lahan pertanian atau perkebunan skala besar",
    "artisinal_mine": "Pertambangan rakyat skala kecil (label inti)",
    "bare_ground": "Tanah terbuka tanpa tutupan vegetasi",
    "blooming": "Tumbuhan berbunga musiman, gejala alam",
    "blow_down": "Pohon tumbang karena angin, gejala alam",
    "clear": "Cuaca cerah, citra jernih",
    "cloudy": "Seluruh citra tertutup awan",
    "conventional_mine": "Pertambangan konvensional atau industri (label inti)",
    "cultivation": "Lahan budidaya atau pengolahan lahan skala kecil",
    "habitation": "Permukiman atau bangunan tempat tinggal",
    "haze": "Citra berkabut atau berasap tipis",
    "partly_cloudy": "Sebagian wilayah citra tertutup awan",
    "primary": "Hutan primer atau hutan yang masih utuh",
    "road": "Jalan di dalam wilayah citra",
    "selective_logging": "Penebangan selektif (label inti)",
    "slash_burn": "Lahan bekas tebang bakar (label inti)",
    "water": "Badan air seperti sungai atau danau",
}

MODEL_URL = os.environ.get("MODEL_URL", "")


@st.cache_resource
def muat_model():
    jalur = Path(__file__).resolve().parent / "model_terbaik.pt"
    if not jalur.exists() and MODEL_URL:
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, jalur)
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 17))
    state = torch.load(jalur, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def prediksi(model, gambar):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        peluang = torch.sigmoid(model(tf(gambar).unsqueeze(0))).numpy()[0]
    return {lab: float(peluang[i]) for i, lab in enumerate(LABELS)}


st.set_page_config(page_title="Deteksi Deforestasi - Demo Model", layout="centered")
st.title("Deteksi Aktivitas Deforestasi dari Citra Satelit")
st.write(
    "Unggah satu citra satelit hutan tropis, model akan menebak 17 label "
    "sekaligus beserta peluangnya. Model yang dipakai adalah ResNet50 hasil "
    "pelatihan proyek Learning Problem Kelompok 10, dengan skor F2 0,9044 "
    "pada data uji. Empat label yang paling diperhatikan adalah slash_burn, "
    "selective_logging, artisinal_mine, dan conventional_mine, karena "
    "keempatnya adalah jejak aktivitas manusia penyebab deforestasi."
)

contoh_dir = Path(__file__).resolve().parent / "contoh"
contoh = sorted(contoh_dir.glob("*.jpg")) if contoh_dir.exists() else []
pilihan = st.selectbox(
    "Coba citra contoh dari data uji (label sebenarnya tercantum untuk dibandingkan):",
    ["(pilih sendiri lewat unggahan di bawah)"] + [c.name for c in contoh],
)
gambar = None
label_asli = None
if pilihan != "(pilih sendiri lewat unggahan di bawah)":
    berkas = contoh_dir / pilihan
    gambar = Image.open(berkas).convert("RGB")
    label_asli = berkas.stem.split("__", 1)[1].replace("_", " ") if "__" in berkas.stem else None

unggahan = st.file_uploader("Atau unggah citra sendiri (JPG atau PNG):", type=["jpg", "jpeg", "png"])
if unggahan is not None:
    gambar = Image.open(unggahan).convert("RGB")
    label_asli = None

if gambar is not None:
    st.image(gambar, caption="Citra yang dinilai", use_container_width=True)
    if label_asli:
        st.caption(f"Label sebenarnya pada dataset: {label_asli}")
    with st.spinner("Model sedang membaca citra..."):
        model = muat_model()
        hasil = prediksi(model, gambar)
    terdeteksi = [lab for lab in LABELS if hasil[lab] >= THRESHOLD[lab]]
    st.subheader("Label yang terdeteksi")
    if terdeteksi:
        for lab in terdeteksi:
            st.write(f"- **{lab}** — {DESKRIPSI[lab]} (peluang {hasil[lab]:.2f}, ambang {THRESHOLD[lab]:.2f})")
    else:
        st.write("Tidak ada label yang melewati ambang. Coba citra lain.")
    st.subheader("Peluang semua label")
    st.table({lab: round(hasil[lab], 4) for lab in LABELS})

st.divider()
st.caption(
    "Catatan: model membaca keadaan dan jejak pada satu citra bertanggal, "
    "bukan perubahan hutan dari waktu ke waktu. Keluaran di sini adalah "
    "skrining awal; penentuan deforestasi yang sesungguhnya tetap butuh "
    "citra pembanding atau peta perubahan hutan tahunan."
)
