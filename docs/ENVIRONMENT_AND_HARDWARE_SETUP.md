# Environment, Microarchitecture & Hardware Setup Guide

**Project:** Regional-Language Deepfake, Voice-Clone & Out-of-Context WhatsApp Panic Shield  
**Target Hardware:** AMD Ryzen 9 8945HS (Zen 4, 8 Cores / 16 Threads, AVX-512 VNNI), 14.0 GiB RAM (8.6 GiB Available), Zero Discrete NVIDIA GPU  
**Operating System:** Linux x86_64 (Kernel 6.x+)  
**Python Runtime:** Python 3.12.16  

---

## 1. System Packages & Audio/Video Codecs
Verify host FFmpeg supports Opus and AAC audio decoding:
```bash
sudo apt update && sudo apt install -y ffmpeg libopus-dev libchromaprint-tools build-essential
ffmpeg -version | grep -E "enable-libopus|enable-chromaprint"
```

## 2. In-Memory Ephemeral Storage Configuration
Ensure `/dev/shm` is mounted with write permissions for zero-disk retention:
```bash
ls -ld /dev/shm
# Expected: drwxrwxrwt (tmpfs in RAM)
```

## 3. Python Virtual Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r backend/requirements.txt
```

## 4. Hardware Optimization Flags for AMD Zen 4
Add the following to `.env` or system profile to enable AVX-512 VNNI vectorization:
```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CT2_USE_EXPERIMENTAL_PACKED_GEMM=1
export OPENBLAS_NUM_THREADS=4
```

## 5. Model Weights Export & Quantization
### Step A: Export AASIST-L to ONNX INT8 with Fixed Input Shape
```bash
python tools/export_aasist_onnx.py \
  --checkpoint SpeechAntiSpoofingBenchmarks/AASIST-L \
  --output backend/app/models/aasist_l_int8.onnx \
  --sample_rate 16000 \
  --samples 64600 \
  --opset 17
```

### Step B: Validate faster-whisper CTranslate2 Model
```bash
python -c "
from faster_whisper import WhisperModel
model = WhisperModel('small', device='cpu', compute_type='int8', cpu_threads=4)
print('faster-whisper-small INT8 loaded successfully on Zen 4 CPU')
"
```
