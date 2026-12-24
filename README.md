# Environmental ML experiments

The three scripts run independently. Reviews, images and narration are separate workflows. Use Python 3.11 and an IMDB-Dataset.csv containing review and sentiment columns with at least four reviews per class (positive and negative). Data is not bundled.

## Run locally

```sh
git clone https://github.com/YeshwanthRajSelvaraj/Machine-Learning-for-Environmental-Insights-A-Triple-Model-Approach-to-Waste-Management-Sentiment.git
cd Machine-Learning-for-Environmental-Insights-A-Triple-Model-Approach-to-Waste-Management-Sentiment
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python Sentiment-Analysis-GRU.py --epochs 1 --min-count 1
```

For PowerShell, activate with `.venv\\Scripts\\Activate.ps1`. Check arguments with `python Sentiment-Analysis-GRU.py --help` before installing dependencies. Use the default minimum frequency of five for larger datasets. The vocabulary must contain at least one retained training word.

## Sentiment baseline

```mermaid
flowchart LR
    CSV[Review CSV] --> Clean[Lowercase and remove stop words]
    Clean --> Split[Stratified split]
    Split -->|70% training| W[Fit Word2Vec]
    W --> Pool[Mean of known word vectors]
    Split -->|30% held out| Pool
    Pool --> GRU[Two-layer GRU]
    GRU --> Scores[Two class scores]
```

The model averages word vectors into a single 300-dimensional input per review. The GRU therefore sees one time step and cannot learn word order. Reviews without known words map to zero. Training reports held-out accuracy and saves `word2vec_model.model` and `sentiment_modelGRU.pth` under `artifacts/`. Use a new `--output` directory to preserve earlier checkpoints.
## Waste image classifier

Use a separate Python 3.11 environment. Prepare a directory containing a subdirectory per class, such as `waste_dataset/glass` and `waste_dataset/paper`. Include enough labeled images to populate both splits.

```sh
python -m pip install -r requirements-images.txt
python garbage_classification_model.py waste_dataset --epochs 1 --preview
```

TensorFlow reads a seeded 80/20 split without moving source images. A frozen MobileNetV2 backbone with ImageNet weights feeds a trainable classifier at 224 by 224 pixels. The first run downloads weights. The model and class names go to `artifacts/waste/`. The optional Gradio preview prints a loopback URL after training.

## Spoken reviews

Use a fresh Python 3.11 environment. The speech service receives the text over the network. Use synthetic or authorized public input only. Provide a CSV with a header and English review text in column one.

```sh
python -m pip install -r requirements-audio.txt
python Text-to-Speech-Model.py TestReviews.csv --preview
```

This script uses gTTS for synthesis and writes MP3s to `artifacts/audio/`. The optional Gradio player cycles through the generated files. Rerunning with the same output directory replaces matching filenames.

---

If you find this project useful, please consider giving it a ⭐ star!
