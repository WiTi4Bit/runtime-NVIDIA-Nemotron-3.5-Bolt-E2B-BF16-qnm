# runtime-NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm

Runtime inferensi CPU-only berbasis C (`qnm_chat.c`) untuk menjalankan berkas model terkuantisasi **`.qnm` (`QNM1`)** dari repositori Hugging Face [`WiTi4Bit/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm`](https://huggingface.co/WiTi4Bit/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm), tanpa ketergantungan pada `libllama`, `libggml`, maupun CUDA.

## Model & Format `.qnm`

* **Sumber Model:** [`WiTi4Bit/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm`](https://huggingface.co/WiTi4Bit/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm)
* **Struktur Kontainer (`QNM1`):** menyatukan header `QNM1`, metadata TLV (`config.json` *text-only*, berkas tokenizer/SentencePiece, dan konfigurasi tokenizer), *index* JSON, serta *payload* tensor dalam satu berkas mandiri.
* **Mode Tensor yang Didukung Runtime:**
  * `q4m` / `qnm`: kuantisasi per blok (standar blok 32) dengan skala `f16` dan kode terkemas (termasuk jalur cepat Q4M × Q16/Q8 integer AVX2/FMA dan opsi presisi `FP32` via `QNM_CHAT_EXACT=1`).
  * `fp4-split2` & `fp8-split2`: tata letak aliran nibble dengan skala `f16` per blok.
  * `fp16-split4`: empat aliran nibble `FP16`.
  * `raw`: tensor non-float / parameter khusus yang disalin apa adanya.
* **Fitur Arsitektur di `qnm_chat.c`:** dukungan *mmap* berkas `.qnm` (tanpa menyalin seluruh bobot ke RAM), *thread pool* persisten multi-thread, KV-cache persisten antar-giliran dengan pemangkasan otomatis saat konteks penuh, serta dukungan arsitektur Gemma 4 (termasuk *per-layer embeddings* / PLE, pembagian KV antar-layer, dan *layer scalar*).

## Kompilasi (Build) dengan `gcc`

`qnm_chat.c` menyediakan cabang `#ifdef _WIN32` dan cabang POSIX/Linux untuk *thread pool*, penunjuk waktu resolusi tinggi, pembacaan baris input, serta alokasi memori teralignasi. Pastikan `qnm_runtime.h` dan `qnm_runtime.c` berada di direktori proyek Anda.

### Linux (`gcc`)

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
    -o qnm_chat qnm_chat.c qnm_runtime.c -lm
```

### Windows (`MinGW-w64 gcc`)

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 \
    -o qnm_chat.exe qnm_chat.c qnm_runtime.c -lm
```

> **Catatan Windows:** Pada `MinGW-w64`, opsi `-pthread` umumnya tidak diperlukan karena `qnm_chat.c` menggunakan Win32 threads (`_beginthreadex`, `CRITICAL_SECTION`, dan `CONDITION_VARIABLE`) pada blok `#ifdef _WIN32`. Jika membangun pustaka dinamis DLL (`-shared -DQNM_NO_MAIN`), pastikan ekspor simbol dan implementasi `qnm_runtime.c` sesuai dengan target Windows.

## Cara Menjalankan

Arahkan argumen pertama ke berkas `model.qnm` atau direktori yang memuat `model.qnm`:

### Linux

```bash
# Mode chat interaktif
./qnm_chat /path/ke/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm/model.qnm

# Mode one-shot dengan prompt tunggal
./qnm_chat /path/ke/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm -p "Jelaskan cara kerja kuantisasi blok 32 secara ringkas."

# Atur jumlah thread, temperatur, dan ukuran konteks
./qnm_chat /path/ke/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm/model.qnm \
    --ctx 4096 --threads 8 -t 0.7 --top-p 0.90
```

### Windows

```bat
:: Mode chat interaktif
qnm_chat.exe C:\path\ke\NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm\model.qnm

:: Mode one-shot dengan prompt tunggal
qnm_chat.exe C:\path\ke\NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-qnm -p "Jelaskan cara kerja kuantisasi blok 32 secara ringkas."
```

## Opsi CLI, Perintah Interaktif & Lingkungan

* **Opsi CLI:**
  * `-p`, `--prompt TEKS`: jawab satu pertanyaan lalu keluar (*one-shot*).
  * `-s`, `--system TEKS`: atur *system prompt* (default: Bahasa Indonesia).
  * `-n`, `--max-new N`: maksimum token jawaban (default `32000`, dibatasi kapasitas konteks).
  * `-t`, `--temp F`: temperatur sampling; `0` untuk *greedy* (default `0.7`).
  * `--top-k N` / `--top-p F`: parameter penyaringan *top-k* (default `0`) dan *nucleus sampling* (default `0.90`).
  * `--rep-penalty F` / `--rep-window N`: penalti pengulangan token (default `1.0`) dan jendelanya (default `256`).
  * `--ctx N` / `--threads N`: ukuran konteks (default `4096`) dan jumlah thread komputasi (default otomatis).
  * `--attention MODE`: mode pembobotan *attention* (`dr9` atau `softmax`).
  * `--stream` / `-v`, `--verbose` / `-h`, `--help`: flush keluaran per token, log detail ke `stderr`, dan bantuan.
* **Perintah Mode Interaktif:**
  * `/help`, `/reset`, `/system TEKS`, `/temp F`, `/topk N`, `/topp F`, `/penalty F`, dan `/quit`.
* **Variabel Lingkungan:**
  * `QNM_CHAT_EXACT=1`: paksa komputasi dot `Q4M × FP32` presisi penuh (lebih akurat, lebih lambat).
  * `QNM_CHAT_NO_POPULATE=1`: nonaktifkan *prefault mmap* untuk model yang melebihi kapasitas RAM bebas.

## Pengembang & Lisensi

* **Pengembang:** Tim Riset Independent Rekayasa AI Pokdartik (`witiai@pokdartik.or.id`)
* **Hak Cipta:** POKDARTIK 2026
* **Lisensi:** MIT — Tidak untuk komersil.
