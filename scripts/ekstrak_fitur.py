"""Ekstraksi fitur warna dan tekstur untuk model baseline dan advanced.

Membaca daftar citra dari berkas split (latih dan validasi saja; data uji
sengaja tidak disentuh pada tahap ini), menghitung 9 fitur per citra, dan
menulis hasilnya ke data/processed/fitur_train.csv dan fitur_val.csv.
Bisa dijalankan ulang; berkas lama ditimpa dengan hasil yang sama.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

KOLOM_FITUR = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
               "kecerahan", "kontras", "rasio_hijau"]


def fitur_warna_tekstur(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    abu = a.mean(axis=2)
    return {
        "mean_r": r.mean(), "mean_g": g.mean(), "mean_b": b.mean(),
        "std_r": r.std(), "std_g": g.std(), "std_b": b.std(),
        "kecerahan": abu.mean(), "kontras": abu.std(),
        "rasio_hijau": float((g > r).mean()),
    }


def _satu(nama):
    f = fitur_warna_tekstur(RAW / "train-jpg" / f"{nama}.jpg")
    f["image_name"] = nama
    return f


def ekstrak(nama_split):
    frame = pd.read_csv(PROC / f"split_{nama_split}.csv", dtype=str)
    nama = frame["image_name"].tolist()
    with Pool(processes=2) as pool:
        hasil = pool.map(_satu, nama, chunksize=64)
    out = pd.DataFrame(hasil)[["image_name"] + KOLOM_FITUR]
    tujuan = PROC / f"fitur_{nama_split}.csv"
    out.to_csv(tujuan, index=False)
    print(f"{nama_split}: {len(out)} citra -> {tujuan.name}", flush=True)


if __name__ == "__main__":
    for s in ["train", "val"]:
        ekstrak(s)
    print("SELESAI")
