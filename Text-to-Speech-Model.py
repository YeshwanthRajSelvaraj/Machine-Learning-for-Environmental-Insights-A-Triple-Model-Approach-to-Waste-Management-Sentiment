"""Convert the first column of a CSV with a header into English speech."""
import argparse
import csv
from pathlib import Path


def convert(args):
    from gtts import gTTS

    args.output.mkdir(exist_ok=True, parents=True)
    files = []
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        next(rows, None)
        for i, row in enumerate(rows):
            if not row or not row[0].strip():
                continue
            filename = args.output / f"review-{i:05d}.mp3"
            gTTS(text=row[0], lang="en").save(str(filename))
            files.append(str(filename.resolve()))
    print(f"Wrote {len(files)} files to {args.output}")
    if args.preview and files:
        import gradio as gr

        def play_next(index):
            return files[index], (index + 1) % len(files)

        with gr.Blocks() as app:
            index = gr.State(0)
            player = gr.Audio(label="Review")
            gr.Button("Next").click(play_next, index, [player, index])
        app.launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/audio"))
    parser.add_argument("--preview", action="store_true")
    convert(parser.parse_args())
