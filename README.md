# Klasifikasi Penyakit Daun Cengkih di Sulawesi Tenggara Menggunakan MobileNetV3 dan ResNet-18 serta Rekomendasi Penanganan Berbasis Forward Chaining dan Certainty Factor

Proyek final (UAS) Kecerdasan Buatan (EEA63032), Kelas C.

**Demo:** https://uas-kecerdasan-buatan.streamlit.app/

Sistem menerima foto daun cengkih, mengklasifikasikannya dengan CNN (MobileNetV3-Small dan ResNet-18), lalu memakai hasil CNN dan jawaban gejala pengguna sebagai fakta untuk **forward chaining** dengan **certainty factor**. Keluarannya rekomendasi penanganan cacar daun cengkeh beserta sumber pedomannya.

```
Foto → cek gelap/buram → CNN (softmax / T) → tolak jika bukan daun atau p < 0,6
     → fakta CNN + gejala pengguna → forward chaining → CF → rekomendasi (+ jejak aturan)
```

## Isi repositori

| File | Isi |
|---|---|
| `klasifikasi-penyakit-daun-cengkih.ipynb` | Notebook training dan evaluasi (dijalankan di Kaggle, GPU T4, output disimpan) |
| `rules.json` | Basis aturan: 10 gejala, 7 hipotesis, 11 aturan IF–THEN beserta sumber |
| `streamlit_app.py` | Aplikasi Streamlit (unggah foto, jawab gejala, jejak penalaran, edit aturan langsung) |
| `app.py` | Versi Gradio dari aplikasi yang sama (cadangan) |
| `uji_ketahanan.py` | Uji shortcut dan ketahanan (latar/objek ditutup, gelap, blur, JPEG, resolusi) pada data uji; hasil di `hasil_model_cengkih/uji_shortcut_ketahanan.csv` |
| `requirements.txt` | Dependensi aplikasi Streamlit (torch versi CPU) |
| `requirements-notebook.txt` | Dependensi notebook |

Bobot model (`resnet18.pth`, `mobilenet_v3_small.pth`) dan `meta.json` dihasilkan oleh notebook ke folder `hasil_model_cengkih/`.

## Menjalankan aplikasi

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Versi Gradio (cadangan):

```bash
pip install gradio
# folder hasil_model_cengkih berisi meta.json, resnet18.pth, mobilenet_v3_small.pth, rules.json
python app.py --model-dir hasil_model_cengkih          # lokal: http://127.0.0.1:7860
python app.py --model-dir hasil_model_cengkih --share  # Colab: tautan publik sementara
```

## Data

- Dataset: *anotasi gambar* v3, dataset cengkeh, Roboflow Universe — https://universe.roboflow.com/dataset-cengkeh/anotasi-gambar — lisensi **CC BY 4.0**.
- 1.174 gambar, 3 kelas: `bukan-daun-penyakit-cengkeh`, `cacar`, `sehat`. Tanpa augmentasi dari Roboflow.
- Split asli Roboflow bocor: 104 dari 120 gambar test berasal dari sesi foto yang sama dengan train/valid. Karena itu data dibagi ulang **per sesi foto** (jeda < 120 detik, maks. 10 menit; 105 sesi) dengan `StratifiedGroupKFold`.

## Hasil utama (test 189 gambar, 20 sesi)

| Model | F1 macro (crop) | F1 macro (gambar utuh) | CV F1 (5 fold) | Parameter | Latensi CPU |
|---|---|---|---|---|---|
| MobileNetV3-Small | 0,993 | 0,993 | 0,974 ± 0,030 | 1,52 juta | 10,5 ms |
| ResNet-18 | 0,981 | 0,987 | 0,978 ± 0,017 | 11,18 juta | 30,6 ms |

Perbedaan kedua model tidak signifikan (McNemar). CI 95% F1 per sesi lebar (batas bawah 0,65–0,88). Aplikasi memakai ResNet-18, yang terpilih lewat CV.

## Sumber aturan

- Direktorat Perlindungan Perkebunan, Ditjen Perkebunan Kementan. (2021). *Buku Saku Pengenalan dan Pengendalian OPT pada Tanaman Cengkeh*.
- Ditjen Perkebunan Kementan. *Cacar Daun Cengkeh (CDC)*. SinTa. https://sinta.ditjenbun.pertanian.go.id/cacar-daun-cengkeh-cdc/
- Wahyuno, D., & Martini, E. (2015). *Pedoman Budi Daya Cengkeh di Kebun Campur*. World Agroforestry Centre (ICRAF).

Pedoman OPT cengkeh khusus dari BPTP Sulawesi Tenggara tidak ditemukan di sumber yang dapat diakses publik, sehingga ketiga sumber di atas dipakai sebagai pengganti (Sulawesi Tenggara tercantum sebagai daerah sebaran CDC di buku saku Ditjenbun).

Nilai `cf_pakar` masih usulan awal dan perlu divalidasi pakar.

## Keterbatasan

Citra berasal dari dataset publik tanpa keterangan lokasi, sehingga belum ada uji pada foto kebun di Sulawesi Tenggara. Lokasi di judul merujuk pada konteks penerapan dan pedoman penanganan.

## Pernyataan penggunaan AI

- **Alat:** Claude (Anthropic).
- **Bagian yang dibantu:** peninjauan dan penulisan ulang notebook (split per sesi, CV, kalibrasi, ablasi), perbaikan error, penelusuran sumber pedoman OPT, draf `rules.json`, aplikasi Gradio dan Streamlit, skrip uji ketahanan, kerangka slide, draf paper, dan desain poster.
- **Cara memeriksa:** notebook dijalankan sendiri di Kaggle dan semua angka diambil dari output run tersebut; sumber pedoman dicek ke dokumen aslinya; aplikasi diuji dengan foto uji sendiri; setiap rujukan paper dicek ke sumber aslinya dan setiap angka dicocokkan dengan output notebook/CSV.
