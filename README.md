# Dapur Indeks — Pencarian Resep Nusantara (Tugas 3 TKI)

Prototipe aplikasi pencarian resep kuliner Indonesia berbasis **Streamlit** untuk **Tugas 3 Mata Kuliah Temu Kembali Informasi**, membandingkan pendekatan leksikal klasik (**TF-IDF/VSM** dan **Okapi BM25**), pencarian semantik modern (**Sentence-Transformers**), serta fusi peringkat (**Hybrid Search — Reciprocal Rank Fusion / RRF**) pada korpus **200 dokumen unik** resep kuliner Indonesia.

> **Catatan Teknis:** Sistem ini tidak memahami makna teks seperti manusia. Seluruh peringkat dokumen dihasilkan dari perhitungan statistik istilah (TF-IDF/BM25) dan kedekatan representasi vektor (*cosine similarity*).

---

## Identitas Proyek

- **Model Embedding:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Live Demo (Streamlit):** `https://[isi-url-streamlit-anda].streamlit.app`
- **Video Demonstrasi:** `https://[isi-url-video-demo-anda]`

---

## Struktur Folder

Struktur direktori proyek di lokal (`D:\Tugas 3 Temu Kembali Informasi`):

```text
Dapur-Indeks-Pencarian-resep-Nusantara/
├── data/
│   ├── dataset_crawling_kuliner_200.csv # 200 dokumen unik hasil crawling Tugas 1
│   └── ground_truth_kuliner.json        # 10 query tetap & set doc_id relevan
├── outputs/
│   ├── evaluasi_ringkasan_tugas3.csv    # Ringkasan metrik P@5, R@5, MRR, MAP@5
│   ├── evaluasi_per_query_tugas3.csv    # Rincian skor metrik per query
│   └── perbandingan_top5_tugas3.csv     # Perbandingan peringkat Top-5 antar metode
├── app.py                               # Aplikasi web Streamlit ("Dapur Indeks")
├── requirements.txt                     # Daftar dependensi Python
└── README.md                            # Dokumentasi proyek
```

> **Catatan:** `app.py` menggunakan resolusi path otomatis (`BASE_DIR = Path(__file__).resolve().parent`) sehingga file di `data/` dan `outputs/` terdeteksi tanpa perlu mengubah *working directory* secara manual, dengan *fallback* ke direktori root bila diperlukan.

---

## Fitur Utama

1. **Empat Metode Pencarian + Mode Komparasi:**
   - **TF-IDF / VSM** (*cosine similarity* berbasis `TfidfVectorizer`).
   - **Okapi BM25** dengan parameter $k_1 = 1{,}2$ dan $b = 0{,}75$.
   - **Semantic Search** menggunakan *normalized embeddings* dari `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (*dot product* / *cosine similarity*).
   - **Hybrid Search (RRF)** menggabungkan peringkat BM25 dan Semantic Search dengan konstanta $k = 60$:
     $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$
   - **Bandingkan Semua** melalui tab terpisah untuk inspeksi hasil Top-$K$ secara berdampingan.
2. **Antarmuka Editorial (*Dapur Indeks*):**
   - Tata letak arsip cetak dengan kombinasi tipografi **Playfair Display**, **Plus Jakarta Sans**, dan **Space Mono** serta palet warna hangat (`#f4f1ea`, `#141413`, `#b23a24`).
   - Tombol *quick query* satu klik menggunakan *callback* `on_click` (bebas dari `StreamlitWidgetAlreadyInstantiatedError`).
   - *Relevance bar* proporsional di samping skor serta *expander* untuk melihat teks resep lengkap dan sumber dokumen.
3. **Optimasi Performa:**
   - Menggunakan `@st.cache_data` dan `@st.cache_resource` untuk menghindari perhitungan ulang indeks dan pemuatan ulang model.
4. **Integrasi Evaluasi Offline:**
   - Menampilkan tabel `outputs/evaluasi_ringkasan_tugas3.csv` secara otomatis di bagian bawah halaman bila file tersedia.

---

## Konfigurasi & Parameter

| Komponen | Nilai / Parameter |
| :--- | :--- |
| Jumlah Korpus | 200 dokumen unik resep kuliner Indonesia |
| Model Embedding | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| BM25 | $k_1 = 1{,}2$, $b = 0{,}75$ |
| Hybrid RRF | $k = 60$ |
| Nilai $K$ Evaluasi | $5$ |
| Jumlah Query Evaluasi | 10 query tetap (`ground_truth_kuliner.json`) |

---

## Ringkasan Evaluasi Offline ($K = 5$)

| Metode | Precision@5 | Recall@5 | MRR | MAP@5 |
| :--- | :---: | :---: | :---: | :---: |
| **BM25** | 0,0400 | 0,0400 | 0,1627 | 0,0250 |
| **Semantic Search** | 0,0200 | 0,0200 | 0,1297 | 0,0200 |
| **Hybrid (RRF)** | 0,0200 | 0,0200 | 0,1546 | 0,0200 |
| **TF-IDF/VSM** | 0,0200 | 0,0200 | 0,0983 | 0,0100 |

---

## Instalasi & Menjalankan Secara Lokal (Windows / PowerShell)

1. **Masuk ke direktori proyek:**
   ```powershell
   cd "D:\Tugas 3 Temu Kembali Informasi"
   ```

2. **Buat (jika belum ada) dan aktifkan *virtual environment*:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Jika skrip diblokir oleh kebijakan Windows, jalankan `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` satu kali lalu ulangi aktivasi.)*

3. **Instal seluruh dependensi:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **(Opsional) Precompute embedding ke `data/doc_embeddings.npy` agar *loading* awal lebih cepat:**
   ```powershell
   python -c "import re, numpy as np, pandas as pd; from pathlib import Path; from sentence_transformers import SentenceTransformer; p = Path('data/dataset_crawling_kuliner_200.csv'); df = pd.read_csv(p); col = next(c for c in ['content','text','deskripsi','resep','body','isi'] if c in df.columns); texts = df[col].fillna('').astype(str).apply(lambda s: re.sub(r'\s+',' ',s).strip()); texts = texts[texts.str.len()>0].drop_duplicates().tolist(); m = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'); emb = m.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True); np.save('data/doc_embeddings.npy', emb); print(emb.shape)"
   ```

5. **Jalankan aplikasi Streamlit:**
   ```powershell
   streamlit run app.py
   ```
   Aplikasi akan terbuka di browser pada alamat `http://localhost:8501`.

---


## Catatan & Keterbatasan

- Peringkat dokumen dihasilkan dari kecocokan statistik istilah dan kedekatan representasi vektor, bukan pemahaman makna seperti manusia.
---
