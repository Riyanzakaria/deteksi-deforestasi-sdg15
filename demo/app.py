"""Demo Streamlit untuk model ResNet50 proyek Learning Problem Kelompok 10.

Menjalankan model hasil Tahap 4 pada satu citra satelit dan menampilkan
17 label beserta peluangnya, dengan nama label dan keterangan dalam
bahasa Indonesia. Susunan halamannya memakai tata letak panel samping
dan kartu, dengan sentuhan CSS supaya tampilannya lebih rapi.
"""
import random
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import models, transforms

LABELS = [
    "agriculture", "artisinal_mine", "bare_ground", "blooming", "blow_down",
    "clear", "cloudy", "conventional_mine", "cultivation", "habitation",
    "haze", "partly_cloudy", "primary", "road", "selective_logging",
    "slash_burn", "water",
]

# threshold per label dari Tahap 4, disetel di data validasi lalu dibekukan
THRESHOLD = {
    "agriculture": 0.13, "artisinal_mine": 0.21, "bare_ground": 0.12,
    "blooming": 0.06, "blow_down": 0.95, "clear": 0.25, "cloudy": 0.21,
    "conventional_mine": 0.20, "cultivation": 0.10, "habitation": 0.24,
    "haze": 0.16, "partly_cloudy": 0.10, "primary": 0.24, "road": 0.17,
    "selective_logging": 0.06, "slash_burn": 0.05, "water": 0.18,
}

LABEL_INTI = ["slash_burn", "selective_logging", "artisinal_mine", "conventional_mine"]

# nama tampil dan arti singkat tiap label, bahasa Indonesia
NAMA = {
    "agriculture": ("Pertanian dan perkebunan besar", "Lahan pertanian atau perkebunan skala luas"),
    "artisinal_mine": ("Tambang rakyat", "Pertambangan skala kecil oleh masyarakat"),
    "bare_ground": ("Tanah terbuka", "Lahan tanpa tutupan pohon, tanahnya terlihat"),
    "blooming": ("Vegetasi berbunga", "Vegetasi yang sedang berbunga, terlihat dari warna tajuknya"),
    "blow_down": ("Pohon tumbang alami", "Pohon tumbang karena angin atau sebab alami"),
    "clear": ("Langit cerah", "Cuaca cerah, citra terlihat jernih"),
    "cloudy": ("Mendung penuh", "Seluruh citra tertutup awan"),
    "conventional_mine": ("Tambang besar", "Pertambangan skala besar dengan alat berat"),
    "cultivation": ("Ladang skala kecil", "Lahan garapan petani setempat"),
    "habitation": ("Permukiman", "Ada bangunan atau tempat tinggal manusia"),
    "haze": ("Berkabut atau berasap", "Citra tertutup kabut atau asap tipis"),
    "partly_cloudy": ("Berawan sebagian", "Sebagian wilayah citra tertutup awan"),
    "primary": ("Hutan utuh", "Hutan primer yang masih rapat dan belum terganggu"),
    "road": ("Jalan", "Ada jalan melintasi wilayah citra"),
    "selective_logging": ("Penebangan pilihan", "Penebangan pohon tertentu, meninggalkan celah di tajuk"),
    "slash_burn": ("Bekas tebang bakar", "Pola lahan bekas pembakaran setelah penebangan"),
    "water": ("Perairan", "Ada sungai, danau, atau badan air lain"),
}

KETERANGAN_INDONESIA = {
    "kalimantan_selatan_kebakaran_gambut_2015.jpg":
        "Kalimantan Selatan, kebakaran lahan gambut, 19 Oktober 2015. "
        "Titik merah adalah titik panas, gumpalan abu adalah asap kebakaran. "
        "Citra satelit Aqua MODIS milik NASA, lewat Wikimedia Commons.",
    "kalimantan_kabut_asap_2019.jpg":
        "Kalimantan tertutup kabut asap kebakaran, 15 September 2019. "
        "Citra satelit MODIS milik NASA, lewat Wikimedia Commons.",
    "sawit_kalimantan_sentinel2.jpg":
        "Perkebunan kelapa sawit di Kalimantan Tengah, satelit Sentinel-2, "
        "16 Juni 2025. Ubin 256 x 256 piksel pada resolusi 10 meter per "
        "piksel, sebanding dengan citra latih Planet yang 256 x 256 piksel "
        "pada sekitar 3,7 meter per piksel. Sumber: Copernicus, katalog Earth Search.",
    "hutan_kalimantan_sentinel2.jpg":
        "Hutan rawa dan genangan air gelap di Kalimantan Tengah, satelit "
        "Sentinel-2, 16 Juni 2025. Ubin 256 x 256 piksel pada resolusi 10 "
        "meter per piksel. Sumber: Copernicus, katalog Earth Search.",
    "lahan_terbuka_kalimantan_sentinel2.jpg":
        "Lahan yang baru dibuka di Kalimantan Tengah, satelit Sentinel-2, "
        "16 Juni 2025. Ubin 256 x 256 piksel pada resolusi 10 meter per "
        "piksel. Sumber: Copernicus, katalog Earth Search.",
    "sungai_kalimantan_sentinel2.jpg":
        "Sungai berlumpur yang membelah hutan Kalimantan Tengah, satelit "
        "Sentinel-2, 16 Juni 2025. Ubin 256 x 256 piksel pada resolusi 10 "
        "meter per piksel. Sumber: Copernicus, katalog Earth Search.",
}

siapkan = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def muat_model():
    berkas = Path(__file__).resolve().parent / "model_terbaik.pt"
    if not berkas.exists():
        # File modelnya tidak ikut di repo GitHub karena ukurannya 90 MB,
        # jadi ditaruh di Hugging Face dan diunduh sekali saat aplikasi
        # pertama kali dibuka.
        url = ("https://huggingface.co/cla1roo/deteksi-deforestasi-resnet50"
               "/resolve/main/model_terbaik.pt")
        with st.spinner("Mengunduh model dari Hugging Face, tunggu sebentar..."):
            sementara = berkas.with_suffix(".pt.unduh")
            urllib.request.urlretrieve(url, sementara)
            sementara.rename(berkas)
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(model.fc.in_features, len(LABELS)),
    )
    model.load_state_dict(torch.load(berkas, map_location="cpu", weights_only=True))
    model.eval()
    return model


def nilai_citra(model, gambar):
    with torch.no_grad():
        tensor = siapkan(gambar).unsqueeze(0)
        peluang = torch.sigmoid(model(tensor)).numpy()[0]
    return {lab: float(peluang[i]) for i, lab in enumerate(LABELS)}


def label_dari_nama_berkas(nama):
    """Label sebenarnya dibaca dari nama berkas contoh, sesudah tanda '__'."""
    if "__" not in nama:
        return None
    mentah = nama.split("__", 1)[1].rsplit(".", 1)[0].split("+")
    return [NAMA[m][0] for m in mentah if m in NAMA]


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
[data-testid="stToolbar"] { display: none !important; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; }
h1 { font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; color: #14231A; }
h2, h3 { font-weight: 700; letter-spacing: -0.01em; color: #14231A; }
section[data-testid="stSidebar"] { background: #EFF6EF; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #DCE7DC; border-radius: 12px; padding: 14px 16px 10px 16px; box-shadow: 0 1px 2px rgba(20, 40, 25, 0.05); }
[data-testid="stMetricValue"] { color: #1E5631; font-weight: 800; }
[data-testid="stMetricLabel"] { font-weight: 600; color: #33463A; }
div[data-testid="stSelectbox"] > div > div { border-radius: 10px !important; border-color: #C4D6C4 !important; }
.stButton > button { border-radius: 10px; border-color: #C4D6C4; font-weight: 500; }
.stButton > button:hover { border-color: #1E5631; color: #1E5631; }
[data-testid="stExpander"] { border: 1px solid #DCE7DC; border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 12px; box-shadow: 0 2px 10px rgba(20, 40, 25, 0.10); }
div[data-testid="stAlert"] { border-radius: 12px; }
.pita { background: #173F24; border-radius: 14px; padding: 26px 30px 24px 30px; margin-bottom: 18px; }
.pita-kicker { font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #9DC3A5; font-weight: 600; margin-bottom: 8px; }
.pita-judul { font-size: 31px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.22; color: #FFFFFF; }
.ringkasan { background: #EFF6EF; border: 1px solid #D3E4D3; border-radius: 12px; padding: 16px 18px; font-size: 16.5px; line-height: 1.6; color: #22392A; margin: 6px 0 16px 0; }
.kartu { background: #FFFFFF; border: 1px solid #DCE7DC; border-top: 3px solid #1E5631; border-radius: 12px; padding: 13px 16px 12px 16px; box-shadow: 0 1px 2px rgba(20, 40, 25, 0.05); margin-bottom: 6px; }
.kartu.inti { border-top-color: #9E3D34; }
.kartu-nama { font-size: 14.5px; font-weight: 600; color: #33463A; display: flex; justify-content: space-between; align-items: center; }
.chip { font-size: 10px; font-weight: 700; letter-spacing: 0.08em; color: #FFFFFF; background: #9E3D34; border-radius: 20px; padding: 2px 8px; }
.kartu-nilai { font-size: 31px; font-weight: 800; color: #1E5631; line-height: 1.15; margin: 2px 0 8px 0; }
.kartu.inti .kartu-nilai { color: #9E3D34; }
.kartu-batang { height: 5px; background: #E4EDE4; border-radius: 4px; overflow: hidden; }
.kartu-isi { height: 5px; background: #1E5631; border-radius: 4px; }
.kartu.inti .kartu-isi { background: #9E3D34; }
.kartu-ket { font-size: 13px; color: #68766C; margin-top: 8px; line-height: 1.45; }
.meter-latar { height: 10px; background: #E4EDE4; border-radius: 6px; overflow: hidden; margin: 8px 0 6px 0; }
.meter-isi { height: 10px; background: #1E5631; border-radius: 6px; }
.meter-isi.waspada { background: #9E3D34; }
.meter-teks { font-size: 14px; color: #39463D; }
.kisi-kartu { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 8px; }
.kisi-kartu .kartu { margin-bottom: 0; height: 100%; box-sizing: border-box; display: flex; flex-direction: column; }
.kisi-kartu .kartu-ket { margin-top: auto; padding-top: 8px; }
</style>
"""

st.set_page_config(
    page_title="Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi "
               "Multi-Label Citra Satelit Berbasis Deep Learning",
    layout="centered",
)
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.header("Tentang demo ini")
    st.markdown(
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px">'
        '<div style="background:#FFFFFF;border:1px solid #DCE7DC;border-radius:10px;padding:10px 12px">'
        '<div style="font-size:11.5px;font-weight:600;color:#68766C">Skor F2 data uji</div>'
        '<div style="font-size:21px;font-weight:800;color:#1E5631">0,9044</div></div>'
        '<div style="background:#FFFFFF;border:1px solid #DCE7DC;border-radius:10px;padding:10px 12px">'
        '<div style="font-size:11.5px;font-weight:600;color:#68766C">Jumlah label</div>'
        '<div style="font-size:21px;font-weight:800;color:#1E5631">17</div></div></div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Model yang dipakai adalah ResNet50 yang dilatih pada dataset citra "
        "satelit Planet Amazon, 40.478 citra bersih."
    )
    st.markdown("**Cara kerja model, tiga langkah:**")
    st.markdown(
        "1. Citra diperkecil ke ukuran 224 x 224 piksel\n"
        "2. Model membaca pola pada citra: warna lahan, tekstur hutan, bentuk galian dan jalan\n"
        "3. Tiap label diberi nilai keyakinan, dan label dinyatakan terdeteksi "
        "bila nilainya melewati ambang yang sudah dibekukan sejak pelatihan selesai"
    )
    st.markdown("**Yang dibaca model adalah indikasi, bukan kejadiannya langsung.**")
    st.write(
        "Model tidak melihat orang menebang atau membakar. Yang dibaca adalah "
        "jejak yang tertinggal pada citra: pola lahan bekas terbakar, celah "
        "pada tajuk hutan, lubang galian, dan tanah yang terbuka. Karena itu "
        "hasilnya disebut indikasi atau dugaan awal, dan penentuan akhirnya "
        "tetap butuh pemeriksaan lanjutan."
    )
    st.divider()
    st.caption("Learning Problem Kelompok 10 - Praktisi Data Science (RPL24545)")
    st.caption("Riyan Zakaria Zulkarnain (244311058) dan Andrian Maulana (244311036)")

st.markdown(
    '<div class="pita"><div class="pita-kicker">Learning Problem Kelompok 10 &middot; Demo Model</div>'
    '<div class="pita-judul">Deteksi Aktivitas Deforestasi Hutan Tropis melalui Klasifikasi '
    'Multi-Label Citra Satelit Berbasis Deep Learning</div></div>',
    unsafe_allow_html=True,
)
st.write(
    "Pilih satu citra satelit, model akan membacanya dan menunjukkan indikasi "
    "apa saja yang terlihat: bekas tebang bakar, penebangan pilihan, tambang "
    "rakyat, tambang besar, dan 13 label pendukung lainnya. Empat label "
    "pertama itu yang paling diperhatikan, karena merupakan jejak aktivitas "
    "manusia penyebab deforestasi."
)

root = Path(__file__).resolve().parent

NAMA_TAMPIL_INDO = {
    "kalimantan_selatan_kebakaran_gambut_2015.jpg": "Indonesia - Kalimantan Selatan saat kebakaran gambut 2015 (satu wilayah besar)",
    "kalimantan_kabut_asap_2019.jpg": "Indonesia - Kalimantan tertutup kabut asap 2019 (satu wilayah besar)",
    "sawit_kalimantan_sentinel2.jpg": "Indonesia - Perkebunan sawit Kalimantan (ubin Sentinel-2, skala sama dengan data latih)",
    "hutan_kalimantan_sentinel2.jpg": "Indonesia - Hutan rawa Kalimantan (ubin Sentinel-2, skala sama dengan data latih)",
    "lahan_terbuka_kalimantan_sentinel2.jpg": "Indonesia - Lahan terbuka bekas pembukaan Kalimantan (ubin Sentinel-2, skala sama dengan data latih)",
    "sungai_kalimantan_sentinel2.jpg": "Indonesia - Sungai berlumpur di hutan Kalimantan (ubin Sentinel-2, skala sama dengan data latih)",
}


def nama_contoh(berkas):
    label = label_dari_nama_berkas(berkas.name) or []
    return "Contoh data uji - " + (label[0] if label else berkas.name)


pilihan_sumber = [("acak", "Citra acak dari data uji (ada label sebenarnya)")]
for b in sorted((root / "contoh").glob("*.jpg")):
    pilihan_sumber.append((str(b), nama_contoh(b)))
for b in sorted((root / "indonesia").glob("*.jpg")):
    pilihan_sumber.append((str(b), NAMA_TAMPIL_INDO.get(b.name, "Indonesia - " + b.name)))
pilihan_sumber.append(("unggah", "Unggah citra sendiri"))

terpilih = st.selectbox(
    "Pilih citra yang mau dinilai:",
    pilihan_sumber,
    format_func=lambda p: p[1],
)

gambar = None
label_asli = None
keterangan = None

if terpilih[0] == "acak":
    berkas_acak = sorted((root / "contoh_acak").glob("*.jpg"))
    if "acak_terpilih" not in st.session_state:
        st.session_state.acak_terpilih = random.choice(berkas_acak).name
    if st.button("Ambil citra acak lain"):
        st.session_state.acak_terpilih = random.choice(berkas_acak).name
    berkas = root / "contoh_acak" / st.session_state.acak_terpilih
    gambar = Image.open(berkas).convert("RGB")
    label_asli = label_dari_nama_berkas(berkas.name)

elif terpilih[0] == "unggah":
    unggahan = st.file_uploader("Unggah citra (JPG atau PNG):", type=["jpg", "jpeg", "png"])
    if unggahan is not None:
        gambar = Image.open(unggahan).convert("RGB")

else:
    berkas = Path(terpilih[0])
    gambar = Image.open(berkas).convert("RGB")
    if berkas.parent.name == "contoh":
        label_asli = label_dari_nama_berkas(berkas.name)
    elif berkas.parent.name == "indonesia":
        keterangan = KETERANGAN_INDONESIA.get(berkas.name, "")
        st.info(
            "Citra Indonesia tidak punya label sebenarnya, karena model "
            "dilatih dari citra Amazon. Hasilnya di sini murni untuk "
            "mencoba, bukan untuk dinilai benar atau salahnya."
        )

if gambar is not None:
    st.image(gambar, caption="Citra yang dinilai", use_container_width=True)
    if keterangan:
        st.caption(keterangan)
    if label_asli:
        st.caption("Label sebenarnya pada dataset: " + ", ".join(label_asli))

    model = muat_model()
    hasil = nilai_citra(model, gambar)

    terdeteksi = [lab for lab in LABELS if hasil[lab] >= THRESHOLD[lab]]
    inti_kena = [lab for lab in LABEL_INTI if lab in terdeteksi]
    urutan = sorted(LABELS, key=lambda l: -hasil[l])
    tertinggi = urutan[0]
    sinyal_inti = max(hasil[lab] for lab in LABEL_INTI)

    st.subheader("Hasil pembacaan model")
    kalimat = (
        f"Yang paling diyakini model pada citra ini adalah "
        f"<b>{NAMA[tertinggi][0]}</b> dengan keyakinan {hasil[tertinggi] * 100:.0f}%."
    )
    if inti_kena:
        kalimat += (
            " Indikasi aktivitas yang ditemukan: "
            + ", ".join(f"<b>{NAMA[lab][0]}</b> ({hasil[lab] * 100:.0f}%)" for lab in inti_kena)
            + "."
        )
    st.markdown(f'<div class="ringkasan">{kalimat}</div>', unsafe_allow_html=True)

    st.markdown("**Seberapa kuat indikasi aktivitas manusianya:**")
    label_inti_terkuat = max(LABEL_INTI, key=lambda l: hasil[l])
    if sinyal_inti < 0.01:
        teks_meter = (
            f"Keempat label inti nyaris nol pada citra ini "
            f"(tertinggi: {NAMA[label_inti_terkuat][0]}, {sinyal_inti * 100:.1f}%)"
        )
    else:
        teks_meter = (
            f"Sinyal terkuat dari empat label inti: {NAMA[label_inti_terkuat][0]} "
            f"dengan keyakinan {sinyal_inti * 100:.0f}%"
        )
    kelas_meter = "meter-isi waspada" if inti_kena else "meter-isi"
    st.markdown(
        f'<div class="meter-latar"><div class="{kelas_meter}" style="width:{sinyal_inti * 100:.1f}%"></div></div>'
        f'<div class="meter-teks">{teks_meter}</div>',
        unsafe_allow_html=True,
    )
    if inti_kena:
        st.error(
            "Ada indikasi aktivitas yang terdeteksi. Citra seperti ini yang "
            "biasanya diteruskan untuk diperiksa lebih lanjut di lapangan."
        )
    else:
        st.success("Tidak ada indikasi aktivitas inti yang cukup kuat pada citra ini.")

    if label_asli:
        nama_terdeteksi = {NAMA[lab][0] for lab in terdeteksi}
        tertangkap = [n for n in label_asli if n in nama_terdeteksi]
        st.info(
            f"Perbandingan dengan label sebenarnya: model menangkap "
            f"{len(tertangkap)} dari {len(label_asli)} label yang memang ada pada citra ini."
        )

    if terdeteksi:
        st.markdown("**Yang terlihat pada citra ini:**")
        kisi = '<div class="kisi-kartu">'
        for lab in sorted(terdeteksi, key=lambda l: -hasil[l]):
            nama, ket = NAMA[lab]
            adalah_inti = lab in LABEL_INTI
            chip = '<span class="chip">LABEL INTI</span>' if adalah_inti else ""
            kisi += (
                f'<div class="kartu{" inti" if adalah_inti else ""}">'
                f'<div class="kartu-nama"><span>{nama}</span>{chip}</div>'
                f'<div class="kartu-nilai">{hasil[lab] * 100:.0f}%</div>'
                f'<div class="kartu-batang"><div class="kartu-isi" style="width:{hasil[lab] * 100:.0f}%"></div></div>'
                f'<div class="kartu-ket">{ket}</div></div>'
            )
        kisi += "</div>"
        st.markdown(kisi, unsafe_allow_html=True)

    st.markdown("**Lima tebakan terkuat model:**")
    import altair as alt
    import pandas as pd
    data = pd.DataFrame(
        [{"Label": NAMA[lab][0], "Keyakinan (%)": round(hasil[lab] * 100)} for lab in urutan[:5]]
    )
    grafik = (
        alt.Chart(data)
        .mark_bar(color="#1E5631", cornerRadiusEnd=4)
        .encode(
            x=alt.X("Keyakinan (%):Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Label:N", sort="-x", title=None),
        )
        .properties(height=240)
        .configure_axis(grid=False, labelFont="Inter", titleFont="Inter", labelColor="#39463D")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(grafik, use_container_width=True)

    with st.expander("Lihat rincian semua label"):
        for lab in urutan:
            nama, _ = NAMA[lab]
            status = "terdeteksi" if lab in terdeteksi else "di bawah ambang"
            st.progress(hasil[lab], text=f"{nama}: {hasil[lab] * 100:.0f}% ({status})")

    st.caption(
        "Catatan: model membaca keadaan dan jejak pada satu citra bertanggal, bukan perubahan "
        "hutan dari waktu ke waktu. Keluaran di sini adalah skrining awal; penentuan deforestasi "
        "yang sesungguhnya tetap butuh citra pembanding atau peta perubahan hutan tahunan."
    )
