"""Tuning hyperparameter Tahap 3 (Tuning Advanced & Desain DL) untuk Kelompok 10.

Baseline  : Logistic Regression (one-vs-rest) - GridSearchCV kecil.
Advanced  : Random Forest (one-vs-rest) - RandomizedSearchCV terbatas.

Aturan yang dijaga skrip ini:
- Cross-validation (3-fold, KFold shuffle, seed 42) HANYA pada data latih.
- Skor sebelum vs sesudah tuning dihitung pada data VALIDASI, threshold 0,5 tetap.
- Data uji TIDAK dibaca sama sekali (tidak ada fitur_test.csv dan skrip ini
  tidak memuat split_test untuk evaluasi/tuning).
- Scaler untuk Logistic Regression berada di dalam Pipeline sehingga pada
  cross-validation scaler hanya di-fit pada lipatan latih (anti kebocoran).
- Pencarian Random Forest memakai n_estimators=40 per pohon demi waktu CPU
  (kalibrasi: satu fit 50 pohon pada 2/3 data latih = 60 detik di VM ini);
  model final di-refit pada seluruh data latih dengan n_estimators=200,
  sama seperti model awal Minggu 3, memakai parameter terbaik hasil search.
- Kontrol overfitting: F2 micro pada data latih vs validasi untuk Random
  Forest sebelum dan sesudah tuning dicatat di berkas hasil yang sama.

Hasil: results/hasil_tuning_hyperparameter.json (ditulis bertahap per tahap
agar progres tidak hilang bila proses terputus).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterSampler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
BERKAS_HASIL = RES / "hasil_tuning_hyperparameter.json"

SEED = 42
LABELS = ["agriculture", "artisinal_mine", "bare_ground", "blooming", "blow_down",
          "clear", "cloudy", "conventional_mine", "cultivation", "habitation",
          "haze", "partly_cloudy", "primary", "road", "selective_logging",
          "slash_burn", "water"]
KOLOM_FITUR = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
               "kecerahan", "kontras", "rasio_hijau"]

SKORER_F2 = make_scorer(fbeta_score, beta=2, average="micro", zero_division=0)
CV = KFold(n_splits=3, shuffle=True, random_state=SEED)

HASIL = {
    "tahap": "Tahap 3 - Tuning hyperparameter (Bab 6.2.4) dan kontrol overfitting (Bab 6.2.5)",
    "seed": SEED,
    "protokol": {
        "cross_validation": "KFold 3 lipatan, shuffle, seed 42, hanya pada data latih (28.335 citra)",
        "skor_tuning": "F2 micro multi-label (beta=2), scorer khusus make_scorer(fbeta_score)",
        "evaluasi_sebelum_sesudah": "data validasi (6.071 citra), threshold 0,5 tetap",
        "data_uji": "tidak dibaca dan tidak disentuh pada skrip ini",
    },
    "catatan_jalan": "Jalan pertama 3 Des 2026 berhenti pada tahap pencarian Random Forest karena format daftar kandidat ParameterSampler tidak dibungkus list satu elemen untuk GridSearchCV (TypeError sebelum fit pertama tahap itu). Hasil LR jalan pertama (terbaik C=20, class_weight=None, CV 0,7117, validasi 0,7158) tersimpan di berkas hasil versi jalan pertama dan digantikan hasil jalan ulang penuh setelah perbaikan, agar semua angka berasal dari satu jalan yang utuh.",
}


def simpan():
    BERKAS_HASIL.write_text(json.dumps(HASIL, indent=1, ensure_ascii=False), encoding="utf-8")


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
    return {
        "f2_micro": float(fbeta_score(y_true, y_pred, beta=2, average="micro", zero_division=0)),
        "f2_macro": float(fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
    }


def buat_lr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MultiOutputClassifier(
            LogisticRegression(max_iter=1000, solver="lbfgs"))),
    ])


def buat_rf(**params):
    dasar = dict(n_estimators=200, random_state=SEED, n_jobs=1)
    dasar.update(params)
    return MultiOutputClassifier(RandomForestClassifier(**dasar), n_jobs=-1)


def main():
    t_mulai = time.time()
    X_train, Y_train = muat("train")
    X_val, Y_val = muat("val")
    print("Latih:", X_train.shape, "| Validasi:", X_val.shape, flush=True)
    HASIL["ukuran_data"] = {"latih": int(len(X_train)), "validasi": int(len(X_val))}
    simpan()

    # ---------- Model SEBELUM tuning (parameter Minggu 3) ----------
    t0 = time.time()
    lr_awal = buat_lr()
    lr_awal.set_params(model__estimator__C=1.0, model__estimator__class_weight="balanced")
    lr_awal.fit(X_train, Y_train)
    skor_lr_awal_val = nilai(Y_val, lr_awal.predict(X_val))
    skor_lr_awal_train = nilai(Y_train, lr_awal.predict(X_train))
    HASIL["baseline_logistic_regression"] = {
        "parameter_awal": {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 1000},
        "latih_sebelum_tuning": skor_lr_awal_train,
        "validasi_sebelum_tuning": skor_lr_awal_val,
        "waktu_fit_awal_detik": round(time.time() - t0, 2),
    }
    print("LR awal F2 validasi:", round(skor_lr_awal_val["f2_micro"], 4), flush=True)

    t0 = time.time()
    rf_awal = buat_rf(class_weight="balanced_subsample")
    rf_awal.fit(X_train, Y_train)
    skor_rf_awal_val = nilai(Y_val, rf_awal.predict(X_val))
    skor_rf_awal_train = nilai(Y_train, rf_awal.predict(X_train))
    HASIL["advanced_random_forest"] = {
        "parameter_awal": {"n_estimators": 200, "class_weight": "balanced_subsample",
                           "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        "latih_sebelum_tuning": skor_rf_awal_train,
        "validasi_sebelum_tuning": skor_rf_awal_val,
        "waktu_fit_awal_detik": round(time.time() - t0, 2),
    }
    print("RF awal F2 validasi:", round(skor_rf_awal_val["f2_micro"], 4), flush=True)
    simpan()
    del lr_awal, rf_awal

    # ---------- Tuning baseline: GridSearchCV kecil ----------
    t0 = time.time()
    ruang_lr = {
        "model__estimator__C": [0.1, 0.5, 1.0, 5.0, 20.0],
        "model__estimator__class_weight": ["balanced", None],
    }
    grid_lr = GridSearchCV(buat_lr(), ruang_lr, scoring=SKORER_F2, cv=CV, refit=False)
    grid_lr.fit(X_train, Y_train)
    best_lr = {k.replace("model__estimator__", ""): v for k, v in grid_lr.best_params_.items()}
    HASIL["baseline_logistic_regression"]["ruang_pencarian"] = {
        "metode": "GridSearchCV", "C": ruang_lr["model__estimator__C"],
        "class_weight": ["balanced", None], "jumlah_kombinasi": 10, "lipatan_cv": 3}
    HASIL["baseline_logistic_regression"]["parameter_terbaik"] = best_lr
    HASIL["baseline_logistic_regression"]["skor_cv_terbaik"] = float(grid_lr.best_score_)
    HASIL["baseline_logistic_regression"]["waktu_search_detik"] = round(time.time() - t0, 2)
    print("LR terbaik:", best_lr, "CV:", round(grid_lr.best_score_, 4), flush=True)

    t0 = time.time()
    lr_tuned = buat_lr()
    lr_tuned.set_params(**{f"model__estimator__{k}": v for k, v in best_lr.items()})
    lr_tuned.fit(X_train, Y_train)
    skor_lr_tuned_val = nilai(Y_val, lr_tuned.predict(X_val))
    skor_lr_tuned_train = nilai(Y_train, lr_tuned.predict(X_train))
    HASIL["baseline_logistic_regression"]["latih_sesudah_tuning"] = skor_lr_tuned_train
    HASIL["baseline_logistic_regression"]["validasi_sesudah_tuning"] = skor_lr_tuned_val
    HASIL["baseline_logistic_regression"]["waktu_refit_final_detik"] = round(time.time() - t0, 2)
    print("LR tuned F2 validasi:", round(skor_lr_tuned_val["f2_micro"], 4), flush=True)
    simpan()
    del grid_lr, lr_tuned

    # ---------- Tuning advanced: RandomizedSearchCV terbatas ----------
    t0 = time.time()
    ruang_rf = {
        "estimator__max_depth": [None, 10, 20, 30],
        "estimator__min_samples_leaf": [1, 2, 4],
        "estimator__max_features": ["sqrt", "log2", 1.0],
        "estimator__class_weight": ["balanced_subsample", "balanced", None],
    }
    kandidat = list(ParameterSampler(ruang_rf, n_iter=8, random_state=SEED))
    # GridSearchCV menuntut tiap nilai parameter dibungkus list satu elemen
    kandidat = [{k: [v] for k, v in params.items()} for params in kandidat]
    for k in kandidat:
        k["estimator__n_estimators"] = [40]  # tahap search diringankan demi waktu CPU
    # Kandidat diambil acak dari ruang pencarian (ParameterSampler, seed 42),
    # lalu dievaluasi persis kedelapannya dengan GridSearchCV atas daftar itu.
    acak_rf = GridSearchCV(
        MultiOutputClassifier(RandomForestClassifier(random_state=SEED, n_jobs=1), n_jobs=-1),
        kandidat, scoring=SKORER_F2, cv=CV, refit=False)
    acak_rf.fit(X_train, Y_train)
    best_rf_search = {k.replace("estimator__", ""): v for k, v in acak_rf.best_params_.items()}
    daftar_kandidat = []
    for params, skor in zip(acak_rf.cv_results_["params"], acak_rf.cv_results_["mean_test_score"]):
        daftar_kandidat.append({
            "params": {k.replace("estimator__", ""): (str(v) if v is None else v) for k, v in params.items()},
            "skor_cv_f2_micro": float(skor)})
    HASIL["advanced_random_forest"]["ruang_pencarian"] = {
        "metode": "RandomizedSearchCV (kandidat dari ParameterSampler dievaluasi via GridSearchCV)", "jumlah_kandidat": 8, "lipatan_cv": 3,
        "max_depth": ["None", 10, 20, 30], "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 1.0],
        "class_weight": ["balanced_subsample", "balanced", "None"],
        "n_estimators_tahap_search": 40,
        "catatan_waktu": "n_estimators tahap search diturunkan ke 40 (dari 200) karena kalibrasi VM: satu fit 50 pohon pada 2/3 data latih membutuhkan 60 detik; 8 kandidat x 3 lipatan dengan 200 pohon tidak selesai dalam batas waktu CPU yang wajar. Model final di-refit dengan n_estimators=200."}
    HASIL["advanced_random_forest"]["kandidat_dan_skor_cv"] = daftar_kandidat
    HASIL["advanced_random_forest"]["parameter_terbaik_tahap_search"] = {
        k: (str(v) if v is None else v) for k, v in best_rf_search.items()}
    HASIL["advanced_random_forest"]["skor_cv_terbaik"] = float(acak_rf.best_score_)
    HASIL["advanced_random_forest"]["waktu_search_detik"] = round(time.time() - t0, 2)
    print("RF terbaik (search):", best_rf_search, "CV:", round(acak_rf.best_score_, 4), flush=True)
    simpan()
    del acak_rf

    # ---------- Refit final RF: parameter terbaik + n_estimators 200 ----------
    t0 = time.time()
    params_final = {k: v for k, v in best_rf_search.items() if k != "n_estimators"}
    rf_tuned = buat_rf(**params_final)
    rf_tuned.fit(X_train, Y_train)
    skor_rf_tuned_val = nilai(Y_val, rf_tuned.predict(X_val))
    skor_rf_tuned_train = nilai(Y_train, rf_tuned.predict(X_train))
    HASIL["advanced_random_forest"]["parameter_final"] = {
        **{k: (str(v) if v is None else v) for k, v in params_final.items()}, "n_estimators": 200}
    HASIL["advanced_random_forest"]["latih_sesudah_tuning"] = skor_rf_tuned_train
    HASIL["advanced_random_forest"]["validasi_sesudah_tuning"] = skor_rf_tuned_val
    HASIL["advanced_random_forest"]["waktu_refit_final_detik"] = round(time.time() - t0, 2)
    print("RF tuned F2 validasi:", round(skor_rf_tuned_val["f2_micro"], 4), flush=True)
    del rf_tuned

    # ---------- Kontrol overfitting (Bab 6.2.5) ----------
    HASIL["kontrol_overfitting_random_forest"] = {
        "sebelum_tuning": {
            "f2_micro_latih": skor_rf_awal_train["f2_micro"],
            "f2_micro_validasi": skor_rf_awal_val["f2_micro"],
            "selisih_latih_kurang_validasi": skor_rf_awal_train["f2_micro"] - skor_rf_awal_val["f2_micro"]},
        "sesudah_tuning": {
            "f2_micro_latih": skor_rf_tuned_train["f2_micro"],
            "f2_micro_validasi": skor_rf_tuned_val["f2_micro"],
            "selisih_latih_kurang_validasi": skor_rf_tuned_train["f2_micro"] - skor_rf_tuned_val["f2_micro"]},
        "catatan": "Skor latih dihitung pada data yang dipakai melatih model yang sama, jadi hanya dipakai sebagai indikator selisih generalisasi, bukan sebagai skor kinerja."}
    HASIL["kontrol_overfitting_logistic_regression"] = {
        "sebelum_tuning": {
            "f2_micro_latih": skor_lr_awal_train["f2_micro"],
            "f2_micro_validasi": skor_lr_awal_val["f2_micro"],
            "selisih_latih_kurang_validasi": skor_lr_awal_train["f2_micro"] - skor_lr_awal_val["f2_micro"]},
        "sesudah_tuning": {
            "f2_micro_latih": skor_lr_tuned_train["f2_micro"],
            "f2_micro_validasi": skor_lr_tuned_val["f2_micro"],
            "selisih_latih_kurang_validasi": skor_lr_tuned_train["f2_micro"] - skor_lr_tuned_val["f2_micro"]},
    }
    HASIL["total_waktu_detik"] = round(time.time() - t_mulai, 2)
    simpan()
    print("SELESAI total detik:", HASIL["total_waktu_detik"], flush=True)


if __name__ == "__main__":
    main()
