# 🎵 mHuBERT Training Manager

A **Gradio-based GUI** for managing, preprocessing, and training **mHuBERT (utter-project/mHuBERT-147)** models.  
The workflow is inspired by **RVC (Retrieval-based Voice Conversion)** and is designed for **speech representation learning, voice training, and fine-tuning**.

---

## 🚀 Features

- **Project-based workflow**
  - Create and manage multiple training projects
  - Organize raw audio, processed audio, checkpoints, and logs

- **Audio Preprocessing**
  - Normalizes, trims, and validates audio
  - Supports `.wav`, `.mp3`, `.flac`, `.ogg`
  - Enforces **1–30s** audio length requirement

- **Training Pipeline**
  - Contrastive HuBERT model with projection layers
  - Custom `Trainer` with VRAM monitoring
  - Training progress with live logs
  - Supports **resume from checkpoint**

- **Interactive Gradio UI**
  - Project management tab
  - Preprocessing tab
  - Training tab (start, stop, logs, VRAM usage tips)
  - Status monitoring tab

- **GPU-Friendly**
  - FP16 training when CUDA is available
  - VRAM usage monitoring during training
  - Safe for RTX 4070 Super (12GB) and similar GPUs

---

## 📦 Requirements

Install the dependencies with:

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```
# Core Libraries
torch==2.5.1
torchaudio==2.5.1
transformers==4.41.0 
datasets==2.19.0

# Audio Processing
librosa==0.11.0
soundfile==0.12.1
pydub==0.25.1

# Data Handling
numpy==1.26.4
pandas==2.2.2

# Utilities
tqdm==4.66.2
psutil==5.9.8
packaging==24.0

# System Compatibility
accelerate==0.30.1
safetensors==0.4.3

# Dependencies
scipy==1.13.0
resampy==0.4.2
audioread==3.0.1

# GUI
gradio==5.42.0
```

---

## ⚙️ Conda Environment Setup

### 1. Create a new environment

#### Default location (managed by Conda):
```bash
conda env create -f environment.yml
```
This will create an environment named **mhubert** under Conda’s default envs folder (usually `.conda/envs/mhubert`).

#### Custom location (user-defined path):
```bash
conda env create -f environment.yml --prefix D:\myenvs\mhubert
```
- Installs the environment into `D:\myenvs\mhubert`
- You can pick any drive or folder, e.g. `E:\conda_envs\mhubert`

---

## ⚙️ Usage

### 1. Run the Training Manager
```bash
python guiV2.py
```

By default, it launches on `http://127.0.0.1:7860`.

#### Public Sharing (optional)
```bash
python guiV2.py --share
```
or
```bash
python guiV2.py --share True
```

---

### 2. Workflow

#### 📁 **Projects Tab**
- Create a new project by entering a name and uploading audio files.
- Project folders will be created under `./projects/{project_name}/`.

#### 🔄 **Preprocessing Tab**
- Processes raw audio into normalized/trimmed WAVs.
- Ensures duration between **1–30 seconds**.

#### 🚀 **Training Tab**
- Configure **batch size, learning rate, and epochs**.
- Choose to **resume from last checkpoint** or start fresh.
- Monitor **VRAM usage** (e.g., batch 6 ≈ 9.2GB on RTX 4070 Super).
- Training logs update live.

#### 📊 **Status Tab**
- Check current training state.
- Review logs and progress.

---

## 📂 Project Directory Structure

```
projects/
└── my_voice_model/
    ├── raw_audio/          # User-uploaded audio
    ├── processed_audio/    # Preprocessed WAV files
    ├── dataset_cache/      # Cached HuggingFace dataset
    ├── checkpoints/        # Training checkpoints
    ├── output/             # Final trained model
    ├── logs/               # Training logs
    └── config.json         # Project configuration
```

---

## 🧠 Model Details

- Base: **utter-project/mHuBERT-147**
- Custom `ContrastiveHuBERT` wrapper adds:
  - Projection layer (768 → 256)
  - Contrastive loss (cosine similarity)
- Training with **HuggingFace `Trainer`** API
- Outputs:
  - HuggingFace-compatible model in `output/`
  - RVC-compatible checkpoints

---

## 💡 Training Tips

- For **RTX 4070 Super (12GB)**:
  - Batch size 8 → ~10.5GB VRAM (optimal)
  - Batch size 6 → ~9.2GB VRAM (safe)
  - Batch size 4 → ~7.8GB VRAM (very safe)
- Start with **batch size 6** if unsure.
- Use `Resume training` for long sessions.

---

## 📝 License

This project is intended for **research and personal use**.  
Check the licenses of upstream models (utter-project/mHuBERT-147) before commercial usage.

---

## 🙌 Acknowledgements

- [HuggingFace Transformers](https://github.com/huggingface/transformers)  
- [HuggingFace Datasets](https://github.com/huggingface/datasets)  
- [RVC Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) for workflow inspiration  
- [Gradio](https://github.com/gradio-app/gradio) for the web interface
