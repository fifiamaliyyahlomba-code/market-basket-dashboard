# Market Basket Analysis — Segmentasi Pelanggan & Hybrid Recommendation

Dashboard Streamlit untuk hasil analisis: **RFM + K-Means**, **Apriori** (global & per segmen),
**Item-Based Collaborative Filtering**, dan **Hybrid Recommendation**.

## Isi folder
| File / folder | Fungsi |
|---|---|
| `Final_Project_Market_Basket.ipynb` | Kode analisis lengkap + output (preprocessing → evaluasi → ekspor) |
| `app.py` | Aplikasi Streamlit (5 halaman) |
| `data/` | Hasil olahan dari notebook yang dibaca aplikasi (±2,6 MB) |
| `requirements.txt` | Library untuk aplikasi Streamlit |
| `requirements-notebook.txt` | Library tambahan untuk menjalankan notebook |
| `Dataset_Bersih_Market_Basket.xlsx` | Dataset bersih (dihasilkan notebook; tidak perlu di-upload ke GitHub) |

## 1. Menjalankan dashboard di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser akan terbuka di `http://localhost:8501`.

## 2. Menjalankan ulang analisis (opsional)
1. Taruh `Assignment-1_Data.csv` (dari zip Kaggle) di folder yang sama dengan notebook.
2. `pip install -r requirements-notebook.txt`
3. Buka `Final_Project_Market_Basket.ipynb` → **Run All** (±1 menit).
   Notebook membuat ulang folder `data/` dan file Excel bersih.

## 3. Deploy ke Streamlit Community Cloud (gratis)
1. Buat repository baru di GitHub (Public), mis. `market-basket-dashboard`.
2. Upload **`app.py`, folder `data/`, `requirements.txt`** (dan boleh `README.md` + notebook).
   Jangan upload CSV mentah atau file Excel besar.
3. Buka https://share.streamlit.io → login dengan akun GitHub → **Create app** (New app).
4. Isi: Repository = repo tadi, Branch = `main`, Main file path = `app.py` → **Deploy**.
5. Tunggu build selesai (1–3 menit). Anda mendapat URL seperti `https://nama-app.streamlit.app`.
6. Salin URL itu ke `link_aplikasi.txt` dan ke slide PPT.

Jika build gagal, buka **Manage app → Logs**. Penyebab paling umum: file `data/` belum ter-upload atau `requirements.txt` tidak ada.
