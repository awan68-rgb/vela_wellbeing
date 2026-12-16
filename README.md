# Vela Wellbeing

Vela Wellbeing adalah proyek pembelajaran machine learning yang mencoba memperkirakan **kategori berat badan dari usia dan kebiasaan sehari-hari**. Pengguna menjawab pertanyaan tentang pola makan dan aktivitas, lalu aplikasi menampilkan perkiraan kategori dan panduan umum.

> **Penting:** hasil aplikasi adalah perkiraan untuk eksplorasi/skrining, bukan diagnosis medis atau saran pengobatan. Model belum divalidasi untuk penggunaan klinis.

## Tujuan proyek

Kami ingin memahami apakah informasi seperti kebiasaan makan, minum, aktivitas fisik, dan waktu layar dapat membantu memperkirakan salah satu dari tujuh kategori berat badan pada dataset. Proyek ini juga menjadi latihan menyeluruh: memahami data, menguji beberapa model, mengevaluasinya dengan hati-hati, lalu menggunakan model terpilih di aplikasi web sederhana.

## Alur pengerjaan

1. **Memahami masalah** — menetapkan bahwa model ditujukan untuk eksplorasi pola pada data, bukan untuk mendiagnosis seseorang.
2. **Memeriksa data** — melihat isi, kualitas, sebaran kategori, duplikasi, dan hubungan antarvariabel.
3. **Menyiapkan data** — menghapus 24 baris duplikat yang persis sama dan menentukan fitur yang digunakan.
4. **Mencoba model** — membandingkan 16 eksperimen, termasuk Dummy baseline, Logistic Regression, Decision Tree, Random Forest, dan HistGradientBoosting; beberapa percobaan juga menguji oversampling, tuning, dan regularisasi.
5. **Memilih dan menguji model** — membandingkan eksperimen dengan Group Cross-Validation menggunakan Macro-F1, lalu mengukur model terpilih pada data test yang tidak digunakan untuk memilih model.
6. **Membuat aplikasi** — menyimpan pipeline terpilih dan memakainya di aplikasi Streamlit agar dapat dicoba melalui formulir.

Notebook utama untuk mengikuti proses analisis adalah [`klasifikasi_obesitas_revisi.ipynb`](./klasifikasi_obesitas_revisi.ipynb). Notebook [`klasifikasi_obesitas.ipynb`](./klasifikasi_obesitas.ipynb) adalah arsip eksperimen lama; gunakan notebook revisi untuk alur dan hasil final.

## Data dan temuan awal

Data yang disertakan adalah **Estimation of Obesity Levels Based on Eating Habits and Physical Condition** dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition). Dataset berisi 2.111 baris dan 17 kolom, termasuk label kategori. Data berasal dari individu di Meksiko, Peru, dan Kolombia; menurut UCI, sekitar 77% datanya dibuat secara sintetis dan sisanya dikumpulkan melalui platform web.

Beberapa hal yang memengaruhi pendekatan proyek:

- Dataset tidak memiliki nilai kosong, dan tujuh kategori target tersebar relatif merata.
- Ditemukan 24 baris duplikat persis. Setelah dibersihkan, 2.087 baris dipakai untuk pengembangan dan pengujian: 1.670 untuk development dan 417 untuk test.
- Tinggi dan berat badan tidak dipakai sebagai fitur model utama. Keduanya dapat digunakan untuk menghitung BMI yang sangat berkaitan dengan label; memasukkannya berisiko membuat model sekadar menebak ulang label dari BMI, bukan menguji sinyal kebiasaan.
- Model menggunakan 13 fitur, seperti usia, frekuensi makan sayur, konsumsi air, aktivitas fisik, waktu layar, serta beberapa kebiasaan lain.
- Karena ada jawaban/fitur yang berulang, validasi dikelompokkan agar pola yang sama tidak tersebar begitu saja antara bagian latihan dan validasi.

Temuan dari analisis ini adalah bahwa dataset cocok untuk latihan klasifikasi, tetapi tidak mewakili semua orang atau populasi. Proporsi data sintetis yang besar membatasi seberapa jauh hasilnya dapat diterapkan pada kondisi nyata.

## Hasil eksperimen

Eksperimen terbaik yang disimpan adalah **B05 — Random Forest tanpa sampling**. Pada data test yang disisihkan, hasilnya:

| Ukuran evaluasi | Hasil |
| --- | ---: |
| Accuracy | 83,2% |
| Balanced accuracy | 82,5% |
| Macro-F1 | 82,9% |
| Group CV Macro-F1 (validasi) | 82,4% |

Angka tersebut menggambarkan performa pada pembagian data dari dataset ini, bukan jaminan akurasi untuk orang baru di dunia nyata. Ada juga tanda model terlalu menyesuaikan diri dengan data latihan: Macro-F1 Group CV pada data latihan sekitar 99,9%, sementara pada validasi sekitar 82,4%. Karena itu, hasil perlu dibaca dengan hati-hati dan model memerlukan pengujian pada data eksternal sebelum penggunaan yang lebih serius.

Rincian eksperimen tersedia di [`experiment_comparison_cv.csv`](./experiment_comparison_cv.csv), sedangkan informasi model terpilih ada di [`final_obesity_model_info.json`](./final_obesity_model_info.json).

## Aplikasi

Aplikasi di [`app.py`](./app.py) dibuat dengan Streamlit. Pengguna menjawab pertanyaan singkat tentang kebiasaan, lalu model memperkirakan satu dari tujuh kategori: underweight, normal, overweight tingkat I/II, atau obesity kelas I/II/III. Aplikasi juga memberikan panduan umum; panduan tersebut bukan alasan medis yang dipastikan oleh model.

Pengguna dapat mencoba sebagai tamu tanpa akun. Dalam mode tamu, jawaban tidak disimpan setelah sesi/browser ditutup. Jika fitur akun diaktifkan dengan Supabase, profil dan riwayat asesmen pengguna yang masuk akan disimpan di Supabase.

## Menjalankan aplikasi secara lokal

Perlu Python 3.13 dan file model [`final_obesity_pipeline.joblib`](./final_obesity_pipeline.joblib) yang tersedia di repositori.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS atau Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit akan menampilkan alamat lokal untuk membuka aplikasi di browser. Membuka halaman GitHub saja tidak menjalankan aplikasinya.

### Mengaktifkan akun dan riwayat (opsional)

Mode tamu tidak memerlukan konfigurasi database. Untuk mengaktifkan akun dan penyimpanan riwayat, siapkan proyek Supabase lalu buat `.streamlit/secrets.toml` secara lokal:

```toml
[supabase]
url = "URL_PROYEK_SUPABASE"
anon_key = "SUPABASE_ANON_KEY"
service_key = "SUPABASE_SERVICE_ROLE_KEY"
```

Jangan isi contoh tersebut dengan kredensial sungguhan di README atau commit ke Git. File `secrets.toml` sudah diabaikan oleh `.gitignore`; service role key harus dijaga sebagai rahasia.

## Isi repositori

| File | Kegunaan |
| --- | --- |
| `klasifikasi_obesitas_revisi.ipynb` | Notebook utama: pemahaman data, persiapan, eksperimen, evaluasi, dan penyimpanan model |
| `klasifikasi_obesitas.ipynb` | Notebook eksperimen lama/arsip |
| `estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition.csv` | Dataset yang dianalisis |
| `experiment_comparison_cv.csv` | Ringkasan perbandingan eksperimen |
| `final_obesity_pipeline.joblib` | Pipeline model yang digunakan aplikasi |
| `final_obesity_model_info.json` | Identitas model, fitur, dan metrik evaluasi |
| `app.py` | Antarmuka aplikasi Streamlit |
| `db.py` | Integrasi autentikasi dan penyimpanan opsional dengan Supabase |
