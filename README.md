# Image Captioning with CNN-LSTM

> Deep Learning project for automatic image captioning using CNN (Xception) + LSTM architecture.

## 📋 Overview

This project implements an image captioning system that generates descriptive captions for images using:
- **Encoder**: Pre-trained Xception CNN for feature extraction (2048-dim vectors)
- **Decoder**: LSTM with attention for sequence generation

## 🏗 Architecture

```
┌─────────────┐      ┌─────────────┐
│   Xception  │ ──▶  │    LSTM     │ ──▶  Generated Caption
│   (Encoder)  │      │  (Decoder)  │
│  2048-dim    │      │   256-dim   │
└─────────────┘      └─────────────┘
```

## 📊 Results

| Metric | Score |
|--------|-------|
| BLEU-1 | 0.377 |
| BLEU-4 | 0.045 |
| Final Loss | 0.267 |

- **Vocabulary Size**: 7,319 words
- **Max Caption Length**: 35 tokens
- **Training Epochs**: 50

## 📁 Project Structure

```
captioning/
├── src/
│   ├── data_preprocessing.py   # Data loading & cleaning
│   ├── feature_extraction.py   # Xception feature extraction
│   ├── model.py                # CNN-LSTM model definition
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # BLEU score evaluation
│   └── inference.py            # Inference & beam search
├── models/                      # Saved model checkpoints
├── data/                        # Dataset files
├── notebooks/                   # Jupyter notebooks
├── docs/                        # Documentation
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Download Flickr8k dataset and place in `data/`:
- `Flickr8k_Dataset/` - Images
- `Flickr8k_text/` - Captions and splits

### 3. Training
```bash
python src/train.py --epochs 50 --batch_size 32
```

### 4. Inference
```bash
python src/inference.py --image_path path/to/image.jpg
```

## 🔧 Requirements

```
tensorflow>=2.10.0
numpy>=1.21.0
pillow>=9.0.0
nltk>=3.8.0
tqdm>=4.64.0
matplotlib>=3.5.0
```

## 📝 Dataset

- **Flickr8k**: 8,000 images with 5 captions each
- Train: 6,000 | Dev: 1,000 | Test: 1,000

## 📄 License

MIT License