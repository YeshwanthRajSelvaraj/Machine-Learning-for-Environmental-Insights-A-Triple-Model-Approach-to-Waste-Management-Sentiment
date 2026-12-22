"""Train a Word2Vec + pooled GRU baseline on a review CSV."""
import argparse
import re
from pathlib import Path


def train(args):
    import numpy as np
    import pandas as pd
    import torch
    from gensim.models import Word2Vec
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from sklearn.model_selection import train_test_split
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader

    torch.manual_seed(42)
    df = pd.read_csv(args.csv, usecols=["review", "sentiment"])
    labels = df.sentiment.map({"negative": 0, "positive": 1})
    if labels.isna().any() or labels.nunique() != 2 or labels.value_counts().min() < 4:
        raise ValueError("Use positive and negative labels, at least four rows each")
    documents = [
        [w for w in re.findall("[a-z]+", text.lower()) if w not in ENGLISH_STOP_WORDS]
        for text in df.review.fillna("").astype(str)
    ]
    train_ids, test_ids = train_test_split(
        np.arange(len(df)), test_size=0.3, random_state=42, stratify=labels
    )
    embeddings = Word2Vec(
        sentences=[documents[i] for i in train_ids], vector_size=300,
        window=5, min_count=args.min_count, workers=1, seed=42
    )

    def vector(words):
        known = [embeddings.wv[w] for w in words if w in embeddings.wv]
        return np.mean(known, axis=0) if known else np.zeros(300, dtype=np.float32)

    x = torch.from_numpy(np.stack([vector(words) for words in documents]))
    y = torch.tensor(labels.to_numpy(), dtype=torch.long)

    def batches(ids, shuffle):
        return DataLoader(TensorDataset(x[ids], y[ids]), batch_size=64, shuffle=shuffle)

    class SentimentGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(300, 128, 2, batch_first=True)
            self.fc = nn.Linear(128, 2)

        def forward(self, vectors):
            out, _ = self.gru(vectors.unsqueeze(1))
            return self.fc(out[:, -1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentimentGRU().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    loader = batches(train_ids, True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}, mean batch loss {total/len(loader):.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, targets in batches(test_ids, False):
            correct += (model(inputs.to(device)).argmax(1).cpu() == targets).sum().item()
    print(f"Held-out accuracy {correct/len(test_ids):.2%} on {len(test_ids)} reviews")
    args.output.mkdir(parents=True, exist_ok=True)
    embeddings.save(str(args.output / "word2vec_model.model"))
    torch.save(model.state_dict(), args.output / "sentiment_modelGRU.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("IMDB-Dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.min_count < 1:
        parser.error("epochs and min-count must be positive")
    train(args)
