# GSPRec Music Recommendation Prototype

Prototype rekomendasi musik yang mengimplementasikan GSPRec (*Graph Signal Processing for Collaborative Filtering*) pada subset dataset Last.fm.

## Struktur folder

```text
kapita/
├── app.py
├── gsprec.ipynb
├── README.md
├── requirements.txt
├── static/
│   └── index.html
└── artifacts/
    ├── X.npz
    ├── arrays.npz
    ├── config.json
    └── tracks.csv
```

## Menjalankan prototype

Gunakan Python 3.10 atau lebih baru. Buka terminal pada folder `kapita`, lalu jalankan:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```

Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
pip install -r requirements.txt
uvicorn app:app --reload
```

Buka `http://127.0.0.1:8000` pada browser.

Artifacts model sudah disertakan sehingga prototype dapat dijalankan tanpa mengunduh dataset atau menjalankan ulang notebook. File `tracks.csv` berisi metadata judul dan artis yang digunakan untuk pencarian lagu.

## Penggunaan aplikasi

1. Cari lagu berdasarkan judul, artis, atau ID track.
2. Tambahkan satu atau beberapa lagu ke daftar pilihan.
3. Pilih jumlah rekomendasi (Top-5, Top-10, Top-20, atau Top-30).
4. Tekan **Hitung rekomendasi**.
5. Periksa hasil ranking, rincian skor band-pass (BP), low-pass (LP), skor akhir, koordinat spektral, dan lima pengguna training dengan skor fold-in tertinggi.

## Parameter model

Parameter utama tidak diubah oleh pengguna saat aplikasi berjalan. Aplikasi menggunakan nilai yang disimpan dalam `artifacts/config.json` dan dipilih dari validation set:

- `c` dan `w`: dipilih melalui 2D grid search pada validation set.
- `phi`: dipilih melalui tuning pada validation set.
- `d = 2` dan `alpha = 0.4`: parameter diffusion.
- `r = 64`: jumlah eigenpair terkecil yang disimpan.

Nilai parameter pada paket ini: `c = 0.8`, `w = 0.2`, dan `phi = 0.3`.

Jumlah rekomendasi merupakan pengaturan tampilan Top-N, bukan parameter pembelajaran model.

## Peran urutan interaksi

Timestamp dan urutan riwayat Last.fm digunakan pada proses offline untuk membentuk transisi item-item, melakukan simetrisasi, dan membangun graf melalui multi-hop diffusion. Saat aplikasi digunakan, pengguna baru memilih kumpulan lagu sebagai sinyal input. Backend melakukan *fold-in* menggunakan matriks dan eigenvector yang sudah dihitung; eigen decomposition tidak diulang pada setiap permintaan.

## Evaluasi

Metrik Popularity dan GSPRec yang ditampilkan di aplikasi dihitung pada test set dengan 582 pengguna evaluasi. Hasil test set tidak dihitung dari lagu yang dipilih pada sesi demo.

Notebook juga menyediakan bagian ablation untuk membandingkan LP-only, BP-only, GSPRec lengkap, tanpa graf item-item dari urutan interaksi, dan graf item-item langsung tanpa diffusion. Ablation tersebut perlu dijalankan pada notebook untuk menghasilkan angka pada test set; hasilnya akan diekspor ke `config.json` dan otomatis ditampilkan jika tersedia.

## Menjalankan ulang notebook dan memperbarui artifacts

1. Jalankan notebook `gsprec.ipynb` dari atas sampai bagian tuning, evaluasi, dan ablation.
2. Pastikan bagian export artifacts dijalankan paling akhir.
3. Salin folder `artifacts/` hasil notebook ke folder aplikasi ini untuk mengganti artifacts lama.
4. Restart server FastAPI agar konfigurasi dan model baru dimuat.

Notebook membutuhkan akses ke dataset Hugging Face yang digunakan pada eksperimen. Menjalankan aplikasi dari artifacts yang sudah disertakan tidak membutuhkan akses internet.

## Catatan interpretasi grafik

Grafik respons Gaussian pada aplikasi menggunakan eigenvalue ternormalisasi dari 64 eigenpair terkecil yang disimpan. Grafik tersebut bukan representasi seluruh spektrum Laplacian dari 0 sampai 2. Nilai eigenvalue minimum dan maksimum yang digunakan ditampilkan di bawah grafik.
