"""Pelatihan model baseline dan advanced untuk Minggu 3 (Model Design).

Baseline  : Logistic Regression (one-vs-rest) di atas fitur warna tekstur.
Advanced  : Random Forest (one-vs-rest) dengan parameter awal.
Keduanya dilatih pada data latih dan dinilai pada data validasi saja.
Data uji tidak dibaca sama sekali pada tahap ini.
Hasil ditulis ke results/hasil_baseline_validasi.json,
results/hasil_advanced_validasi.json, dan results/skor_per_label_validasi.csv.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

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
    X = gabung[KOLOM_FITUR].to_numpy(dtype=np.float64)
    Y = bangun_matriks_label(gabung.reset_index()).to_numpy(dtype=int)
    return X, Y


def nilai(y_true, y_pred):
    per_label = {}
    for i, lab in enumerate(LABELS):
        per_label[lab] = {
            "f2": float(fbeta_score(y_true[:, i], y_pred[:, i], beta=2, zero_division=0)),
            "recall": float(recall_score(y_true[:, i], y_pred[:, i], zero_division=0)),
            "positif_validasi": int(y_true[:, i].sum()),
        }
    return {
        "f2_micro": float(fbeta_score(y_true, y_pred, beta=2, average="micro", zero_division=0)),
        "f2_macro": float(fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "per_label": per_label,
    }


def main():
    X_train, Y_train = muat("train")
    X_val, Y_val = muat("val")
    print("Latih:", X_train.shape, "| Validasi:", X_val.shape, flush=True)

    scaler = StandardScaler().fit(X_train)
    Xs_train, Xs_val = scaler.transform(X_train), scaler.transform(X_val)

    hasil = {}

    t0 = time.time()
    lr = MultiOutputClassifier(LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs"))
    lr.fit(Xs_train, Y_train)
    pred_lr = lr.predict(Xs_val)
    hasil["baseline"] = {
        "model": "Logistic Regression (one-vs-rest, MultiOutputClassifier)",
        "hyperparameter": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced",
                           "solver": "lbfgs", "threshold": 0.5,
                           "scaler": "StandardScaler di-fit hanya pada data latih"},
        "waktu_latih_detik": round(time.time() - t0, 2),
        **nilai(Y_val, pred_lr),
    }
    print("Baseline F2 micro validasi:", round(hasil["baseline"]["f2_micro"], 4), flush=True)

    t0 = time.time()
    rf = MultiOutputClassifier(RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced_subsample",
        n_jobs=1), n_jobs=-1)
    rf.fit(X_train, Y_train)
    pred_rf = rf.predict(X_val)
    hasil["advanced"] = {
        "model": "Random Forest (one-vs-rest, MultiOutputClassifier), parameter awal",
        "hyperparameter": {"n_estimators": 200, "random_state": 42,
                           "class_weight": "balanced_subsample",
                           "max_depth": None, "min_samples_leaf": 1, "threshold": 0.5},
        "waktu_latih_detik": round(time.time() - t0, 2),
        **nilai(Y_val, pred_rf),
    }
    print("Advanced F2 micro validasi:", round(hasil["advanced"]["f2_micro"], 4), flush=True)

    for kunci, nama in [("baseline", "hasil_baseline_validasi.json"),
                        ("advanced", "hasil_advanced_validasi.json")]:
        (RES / nama).write_text(json.dumps(hasil[kunci], indent=1, ensure_ascii=False), encoding="utf-8")

    baris = []
    for lab in LABELS:
        baris.append({
            "label": lab,
            "positif_validasi": hasil["baseline"]["per_label"][lab]["positif_validasi"],
            "baseline_f2": round(hasil["baseline"]["per_label"][lab]["f2"], 4),
            "baseline_recall": round(hasil["baseline"]["per_label"][lab]["recall"], 4),
            "advanced_f2": round(hasil["advanced"]["per_label"][lab]["f2"], 4),
            "advanced_recall": round(hasil["advanced"]["per_label"][lab]["recall"], 4),
        })
    pd.DataFrame(baris).to_csv(RES / "skor_per_label_validasi.csv", index=False)
    print("SELESAI")


if __name__ == "__main__":
    main()
