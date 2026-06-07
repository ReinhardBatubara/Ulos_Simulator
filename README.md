# 🧵 Simulator Ulos — Klasifikasi Kain Ulos Batak AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.2-092E20?style=for-the-badge&logo=django&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Gemini AI](https://img.shields.io/badge/Gemini_AI-2.5_Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Aplikasi web berbasis AI untuk mengklasifikasikan jenis kain Ulos Batak secara otomatis melalui foto.**

[Demo Lokal](#-cara-menjalankan) · [Fitur](#-fitur) · [Arsitektur](#-arsitektur-sistem) · [Dataset](#-dataset--model)

</div>

---

## 📖 Tentang Proyek

**Simulator Ulos** adalah aplikasi web chatbot berbasis kecerdasan buatan yang mampu mengidentifikasi dan mengklasifikasikan **14 jenis kain Ulos Batak** dari foto yang dikirimkan pengguna. Aplikasi ini juga dilengkapi kemampuan tanya-jawab seputar budaya ulos melalui integrasi RAG (Retrieval-Augmented Generation) dengan n8n dan Gemini AI.

Proyek ini merupakan bagian dari **Tugas Akhir** pengembangan sistem klasifikasi kain tradisional Batak menggunakan Deep Learning.

---

## ✨ Fitur

| Fitur | Keterangan |
|-------|-----------|
| 📷 **Klasifikasi via Kamera** | Potret langsung kain ulos menggunakan kamera perangkat |
| 🖼️ **Upload dari Galeri** | Unggah foto dari penyimpanan lokal |
| 🤖 **Klasifikasi AI (CNN)** | Model MobileNetV2 fine-tuned untuk 14 kelas ulos |
| 🔍 **Fallback Gemini AI** | Identifikasi objek non-ulos menggunakan Google Gemini |
| 💬 **Chatbot RAG** | Tanya-jawab seputar budaya ulos via n8n + Gemini |
| 📊 **Confidence Score** | Tampilkan tingkat keyakinan prediksi dengan progress bar |
| 📱 **Responsif** | Tampilan optimal di desktop maupun HP |
| 🔒 **Privasi** | Gambar dihapus otomatis dari server setelah dianalisis |

---

## 🧵 Kelas Ulos yang Didukung (14 Kelas)

| No | Nama Ulos | No | Nama Ulos |
|----|-----------|-----|-----------|
| 1  | Antak Antak | 8  | Ragi Hidup |
| 2  | Bintang Maratur | 9  | Ragi Hotang |
| 3  | Harungguan | 10  | Runjak |
| 4  | Mangiring | 11  | Sadum |
| 5  | Marinjam Sisi | 12  | Sibolang |
| 6  | Pina Lobu Lobu | 13  | Sitolu Tuho |
| 7  | Pinussaan | 14  | Suri Suri |

---

## 🏗️ Arsitektur Sistem

```
┌─────────────────────────────────────────────────┐
│                  Browser / Client                │
│         (HTML + CSS + JS — ChatGPT-style UI)     │
└────────────────────┬───────────────┬─────────────┘
                     │ Upload Image  │ Text Chat
                     ▼               ▼
┌─────────────────────────────────────────────────┐
│              Django Web Server                   │
│  ┌──────────────────────────────────────────┐   │
│  │              GATE 1: CNN Model           │   │
│  │     MobileNetV2 (ulos_final_model.h5)    │   │
│  │   224×224 px → 14-class softmax output  │   │
│  └──────────┬───────────────────────────────┘   │
│             │                                    │
│    Score ≥ 0.71 → Ulos terdeteksi               │
│    Score 0.41–0.70 → Minta upload ulang          │
│    Score ≤ 0.40 → Bukan Ulos                     │
│             │                                    │
│  ┌──────────▼───────────────────────────────┐   │
│  │           GATE 2: Gemini AI              │   │
│  │    Identifikasi objek non-ulos via       │   │
│  │    Google Gemini 2.5 Flash (fallback)    │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────┬───────────────────────┘
                          │ n8n Webhook
                          ▼
┌─────────────────────────────────────────────────┐
│           n8n Cloud (RAG Pipeline)               │
│      Gemini AI + Knowledge Base Ulos Batak       │
└─────────────────────────────────────────────────┘
```

---

## 📦 Teknologi yang Digunakan

### Backend
- **Django 5.2** — Web framework Python
- **TensorFlow 2.15 + Keras** — Model inference CNN
- **MobileNetV2** — Arsitektur CNN (fine-tuned)
- **Google Generative AI (Gemini 2.5 Flash)** — Fallback object detection & RAG
- **Pillow** — Image preprocessing
- **NumPy** — Numerical computation
- **Requests** — HTTP ke n8n webhook

### Frontend
- **HTML5 + Vanilla CSS + JavaScript** — Tanpa framework frontend
- **Inter Font (Google Fonts)** — Typography modern
- **Font Awesome 6** — Icon set
- **Marked.js** — Render Markdown dari bot response

### Infrastruktur
- **n8n Cloud** — RAG pipeline orchestration
- **SQLite** — Database (session Django)

---

## 🚀 Cara Menjalankan

### Prasyarat

- Python 3.10 atau lebih baru
- Git
- File model `ulos_final_model.h5` (tidak disertakan di repo karena ukuran ~11 MB)
- Gemini API Key dari [Google AI Studio](https://aistudio.google.com/)

### 1. Clone Repository

```bash
git clone https://github.com/ReinhardBatubara/Ulos_Simulator.git
cd Ulos_Simulator
```

### 2. Buat Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependensi

```bash
pip install -r requirements.txt
```

### 4. Letakkan File Model

Tempatkan file berikut di **root folder** proyek (sejajar dengan folder `ulos_project/`):

```
Ulos_Simulator/
├── ulos_final_model.h5    ← letakkan di sini
├── label_classes.pkl      ← letakkan di sini
├── class_names.json       ← letakkan di sini
├── ulos_project/
└── requirements.txt
```

### 5. Konfigurasi API Key Gemini

Buka `ulos_project/classifier/views.py`, isi daftar `GEMINI_API_KEYS`:

```python
GEMINI_API_KEYS = [
    "ISI_API_KEY_GEMINI_ANDA_DI_SINI",
    # tambahkan key cadangan jika ada
]
```

> Dapatkan API Key gratis di: https://aistudio.google.com/app/apikey

### 6. Jalankan Server

```bash
cd ulos_project
python manage.py migrate
python manage.py runserver
```

Buka browser: **http://127.0.0.1:8000/**

---

## 📁 Struktur Folder

```
Ulos_Simulator/
│
├── 📄 README.md                    ← Dokumentasi GitHub (file ini)
├── 📄 requirements.txt             ← Daftar dependensi Python
├── 📄 .gitignore                   ← File yang dikecualikan dari Git
│
├── 📁 ulos_project/                ← Django project root
│   ├── 📄 manage.py
│   │
│   ├── 📁 ulos_project/            ← Konfigurasi Django
│   │   ├── settings.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   │
│   └── 📁 classifier/              ← Aplikasi utama
│       ├── views.py                ← Logic klasifikasi + API endpoint
│       ├── urls.py                 ← URL routing
│       ├── models.py
│       └── 📁 templates/
│           └── 📁 classifier/
│               └── index.html      ← UI Chat (ChatGPT-style)
│
├── 📄 ulos_final_model.h5          ← Model CNN (tidak di-push ke Git)
├── 📄 label_classes.pkl            ← Label encoder
└── 📄 class_names.json             ← Nama kelas ulos
```

---

## 🔬 Dataset & Model

### Model
- **Arsitektur:** MobileNetV2 (pre-trained ImageNet + fine-tuning)
- **Input Size:** 224 × 224 × 3 (RGB)
- **Output:** 14-class softmax
- **Format:** Keras HDF5 (`.h5`)
- **Preprocessing:** `mobilenet_v2.preprocess_input()` (range [-1, 1])

### Threshold Keputusan
| Rentang Score | Keputusan |
|---------------|-----------|
| ≥ 0.71 | ✅ Ulos terdeteksi (kelas top-1) |
| 0.41 – 0.70 | ⚠️ Gambar buram / belum jelas |
| ≤ 0.40 | ❌ Bukan ulos → Gemini fallback |

### Filter Gambar Polos
Sistem menolak gambar yang terlalu polos (satu warna) sebelum di-infer:
- Pixel std < 8.0
- Unique colors ≤ 10
- Edge strength < 2.0

---

## 🔑 Variabel Konfigurasi Penting

File: `ulos_project/classifier/views.py`

| Variabel | Keterangan | Default |
|----------|-----------|---------|
| `GEMINI_API_KEYS` | List API key Gemini (rotasi otomatis) | — |
| `N8N_WEBHOOK_URL` | URL webhook n8n untuk chatbot RAG | URL cloud |
| `GEMINI_MODEL_NAME` | Nama model Gemini | `gemini-2.5-flash` |
| `NOT_ULOS_THRESHOLD` | Batas bawah score ulos | `0.40` |
| `VALID_ULOS_THRESHOLD` | Batas atas confidence valid | `0.71` |
| `TOP_K` | Jumlah prediksi top-k | `3` |

---

## 🛡️ Privasi & Keamanan

- 📌 Gambar yang diunggah **dihapus otomatis** dari server setelah analisis selesai (`try...finally`)
- 📌 Gambar dikembalikan ke client sebagai **Base64 Data URL** (tidak disimpan di server)
- 📌 API key Gemini tidak di-hardcode di frontend
- 📌 CSRF protection aktif di semua form POST

---

## 👨‍💻 Pengembang

**Reinhard Batubara**
- GitHub: [@ReinhardBatubara](https://github.com/ReinhardBatubara)

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan **Tugas Akhir / Skripsi**.  
Penggunaan ulang kode diperbolehkan dengan menyertakan atribusi.

---

<div align="center">
  <sub>Dibuat dengan ❤️ untuk melestarikan budaya kain Ulos Batak</sub>
</div>
