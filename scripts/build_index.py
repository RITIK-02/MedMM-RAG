import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import json
import argparse
from PIL import Image
from src.embeddings.index_builder import IndexBuilder

def load_text_jsonl(path):
    docs = []
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            docs.append({
                "id": obj["id"],
                "text": obj["text"],
                "meta": obj.get("meta", {})
            })
    return docs

def load_image_jsonl(path):
    images = []
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            img = Image.open(obj["path"]).convert("RGB")
            images.append({
                "id": obj["id"],
                "image": img,
                "caption": obj.get("caption", "No caption available"),
                "meta": obj.get("meta", {})
            })
    return images

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-jsonl", required=True, help="Path to text docs JSONL")
    parser.add_argument("--image-meta", required=True, help="Path to image metadata JSONL")
    args = parser.parse_args()

    print("Loading data...")
    text_docs = load_text_jsonl(args.text_jsonl)
    image_docs = load_image_jsonl(args.image_meta)

    print("Building index...")
    builder = IndexBuilder()
    builder.add_text_docs(text_docs)
    builder.add_image_docs(image_docs)

    print("Index building complete!")

if __name__ == "__main__":
    main()
