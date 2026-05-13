# Tomato Leaf Pathology Detector

This project is a final year project starter for tomato leaf disease detection using:

- A `CNN` baseline for single-image classification
- A `CNN + GRU` model for short sequence and video-based prediction
- A `Streamlit` web interface for project demo and presentation

## Project structure

```text
app.py
requirements.txt
src/
  config.py
  data/
  evaluation/
  inference/
  models/
  training/
scripts/
  train_demo.py
data/
models/
outputs/
```

## Prepare the real tomato dataset

Download a PlantVillage-style dataset locally, then run:

```bash
python scripts/prepare_tomato_dataset.py --source-dir "C:\path\to\PlantVillage"
```

This filters tomato classes and creates:

```text
data/processed/images/splits/
  train/
  val/
  test/
```

## Recommended dataset layout

Put your processed images here:

```text
data/processed/images/
  Bacterial Spot/
  Early Blight/
  Healthy/
  Late Blight/
  Leaf Mold/
  Mosaic Virus/
  Septoria Leaf Spot/
  Spider Mites/
  Target Spot/
  Yellow Leaf Curl Virus/
```

Each class folder should contain image files such as `.jpg`, `.jpeg`, or `.png`.

## Install

```bash
pip install -r requirements.txt
```

## Run the website

```bash
streamlit run app.py
```

## Train the CNN baseline properly

```bash
python scripts/train_cnn_baseline.py --epochs 15 --batch-size 16
```

This saves:

- `models/best_cnn.pt`
- `outputs/baseline_evaluation/metrics.json`
- `outputs/baseline_evaluation/training_curves.png`
- `outputs/baseline_evaluation/confusion_matrix.png`

## Evaluate on the test set only

```bash
python scripts/evaluate_cnn_baseline.py
```

## Train the advanced CNN + GRU model

Arrange sequence data like this:

```text
data/processed/sequences/
  Early Blight/
    seq_001/
      frame_001.jpg
      frame_002.jpg
    seq_002/
  Healthy/
    seq_001/
```

Then run:

```bash
python scripts/train_cnn_gru.py --epochs 12 --batch-size 4
```

This saves:

- `models/best_cnn_rnn.pt`
- `outputs/cnn_gru_training_report.json`

## CNN + RNN design

- `TomatoCNN` uses a ResNet18 backbone for spatial feature extraction.
- `TomatoCNNGRU` uses the CNN backbone on each frame, then sends frame features into a GRU.
- The web app uses the CNN model for image inference and the CNN+GRU model for video inference.

## Important note

The app is connected to `models/best_cnn.pt` automatically. Once you prepare the dataset and train the CNN baseline, the website will start using the trained checkpoint for image predictions.
