"""Evaluasi akhir dua model machine learning pada data uji (Tahap 5).

Ini pertama kalinya data uji dibuka. Yang dinilai adalah model hasil tuning
dari Tahap 3, dilatih ulang pada seluruh data latih dengan parameter terbaik
yang sudah ditemukan di sana, lalu diuji satu kali pada 6.072 citra uji
dengan threshold tetap 0,5. Tidak ada penyetelan apa pun yang memakai data
uji. Model deep learning dinilai terpisah di Colab karena butuh GPU dan
modelnya tersimpan di sana.

Hasilnya ditulis ke results/hasil_evaluasi_akhir_ml.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ekstrak_fitur import ekstrak  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42

LABELS = ["agriculture", "artisinal_mine", "bare_ground", "blooming", "blow_down",
          "clear", "cloudy", "conventional_mine", "cultivation", "habitation",
          "haze", "partly_cloudy", "primary", "road", "selective_logging",
          "slash_burn", "water"]
KOLOM_FITUR = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
               "kecerahan", "kontras", "rasio_hijau"]


def bangun_matriks_label(frame):
    return pd.DataFrame(
        [{lab: int(lab in set(str(tags).split())) for lab in LABELS} for tags in frame["tags"]],
        index=frame["image_name"].values)


def muat(nama_split):
    fitur = pd.read_csv(PROC / f"fitur_{nama_split}.csv").set_index("image_name")
    split = pd.read_csv(PROC / f"split_{nama_split}.csv", dtype=str).set_index("image_name")
    gabung = split.join(fitur, how="inner")
    assert len(gabung) == len(split), f"jumlah tidak cocok pada {nama_split}"
    X = gabung[KOLOM_FITUR].to_numpy(dtype=float)
    Y = bangun_matriks_label(gabung.reset_index()).to_numpy(dtype=int)
    return X, Y


def nilai(y_true, y_pred):
    per_label = {}
    for i, lab in enumerate(LABELS):
        per_label[lab] = {
            "positif_uji": int(y_true[:, i].sum()),
            "f2": round(float(fbeta_score(y_true[:, i], y_pred[:, i], beta=2, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4),
        }
    return {
        "f2_micro": round(float(fbeta_score(y_true, y_pred, beta=2, average="micro", zero_division=0)), 4),
        "f2_macro": round(float(fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0)), 4),
        "recall_micro": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "per_label": per_label,
    }


def main():
    # Fitur data uji baru dibuat sekarang, memang ini giliran Tahap 5.
    if not (PROC / "fitur_test.csv").exists():
        ekstrak("test")

    X_latih, Y_latih = muat("train")
    X_uji, Y_uji = muat("test")
    print(f"latih {X_latih.shape}, uji {X_uji.shape}", flush=True)

    hasil = {
        "tahap": "Tahap 5 - Predict & Evaluate (evaluasi akhir pada data uji)",
        "tanggal": "2026-12-09",
        "protokol": "Model hasil tuning Tahap 3 dilatih ulang pada seluruh data latih, dinilai satu kali pada data uji 6.072 citra, threshold 0,5. Tidak ada penyetelan yang memakai data uji.",
        "model": {},
    }

    t0 = time.time()
    lr = MultiOutputClassifier(Pipeline([
        ("skala", StandardScaler()),
        ("lr", LogisticRegression(C=20, class_weight=None, max_iter=1000, solver="lbfgs")),
    ]))
    lr.fit(X_latih, Y_latih)
    hasil["model"]["logistic_regression_tuning"] = nilai(Y_uji, lr.predict(X_uji))
    hasil["model"]["logistic_regression_tuning"]["waktu_latih_detik"] = round(time.time() - t0, 2)
    print("LR selesai:", hasil["model"]["logistic_regression_tuning"]["f2_micro"], flush=True)

    t0 = time.time()
    rf = MultiOutputClassifier(RandomForestClassifier(
        n_estimators=200, max_depth=30, min_samples_leaf=2, max_features="log2",
        class_weight="balanced", random_state=SEED, n_jobs=2))
    rf.fit(X_latih, Y_latih)
    hasil["model"]["random_forest_tuning"] = nilai(Y_uji, rf.predict(X_uji))
    hasil["model"]["random_forest_tuning"]["waktu_latih_detik"] = round(time.time() - t0, 2)
    print("RF selesai:", hasil["model"]["random_forest_tuning"]["f2_micro"], flush=True)

    tujuan = RES / "hasil_evaluasi_akhir_ml.json"
    tujuan.write_text(json.dumps(hasil, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan:", tujuan)


if __name__ == "__main__":
    main()
