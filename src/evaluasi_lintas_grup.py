"""Evaluasi lintas-grup (leave-one-group-out) yang dapat direproduksi.

Setiap grup (person_id / sumber data) bergantian menjadi data UJI, sedangkan
model dilatih dari grup lain dengan pipeline yang sama seperti train.py
(augmentasi cermin + rotasi/jitter, MLP 128-64). Hasil disimpan ke
reports/evaluasi_lintas_grup.json agar angka di presentasi bisa ditelusuri.

Jalankan dari folder utama:  python src/evaluasi_lintas_grup.py
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import config
import features
from train import buat_model_mlp, muat_data


def latih_dan_uji(X_latih, y_latih, X_uji, y_uji):
    X_cermin = np.vstack([X_latih, features.cerminkan_fitur(X_latih)])
    y_cermin = np.concatenate([y_latih, y_latih])
    X_aug, y_aug = features.augmentasi_rotasi_jitter(X_cermin, y_cermin, seed=config.RANDOM_SEED)
    model = buat_model_mlp()
    model.fit(X_aug, y_aug)
    y_tebak = model.predict(X_uji)
    return y_tebak


def main():
    tabel = muat_data()
    kolom = features.nama_kolom_fitur()
    X = tabel[kolom].values.astype(np.float32)
    y = tabel["label"].values
    grup = tabel["person_id"].values

    hasil = {"jumlah_total": int(len(tabel)), "per_grup": {}}
    for g in sorted(set(grup)):
        uji = grup == g
        latih = ~uji
        y_tebak = latih_dan_uji(X[latih], y[latih], X[uji], y[uji])
        akurasi = accuracy_score(y[uji], y_tebak)
        labels = sorted(set(y[uji]) | set(y_tebak))
        f1 = f1_score(y[uji], y_tebak, average="macro", zero_division=0)
        mat = confusion_matrix(y[uji], y_tebak, labels=labels)
        recall = mat.diagonal() / np.maximum(mat.sum(axis=1), 1)
        per_huruf = {h: round(float(r), 3) for h, r in zip(labels, recall)}
        pasangan = []
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if i != j and mat[i, j] > 0:
                    pasangan.append((a, b, int(mat[i, j])))
        pasangan.sort(key=lambda p: p[2], reverse=True)
        hasil["per_grup"][g] = {
            "n_uji": int(uji.sum()),
            "n_latih": int(latih.sum()),
            "akurasi": round(float(akurasi), 4),
            "macro_f1": round(float(f1), 4),
            "recall_per_huruf": per_huruf,
            "huruf_recall_100": sum(1 for r in recall if r >= 0.999),
            "huruf_recall_kurang_70": [h for h, r in per_huruf.items() if r < 0.7],
            "top_tertukar": pasangan[:5],
        }
        print(f"[uji={g}] n_uji={uji.sum()} akurasi={akurasi:.3f} macroF1={f1:.3f}")

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / "evaluasi_lintas_grup.json"
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Disimpan:", out)


if __name__ == "__main__":
    main()
