# scripts/precision_at_k.py
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
import csv
import chromadb
import numpy as np
from PIL import Image
from src.embeddings.image_embedder import ImageEmbedder
from src.embeddings.text_embedder import TextEmbedder

PERSIST_PATH = "data/processed/chroma"
IMAGE_COLLECTION = "med_images"
TEXT_COLLECTION = "med_text"

def query_image(client, emb_img, img_path, k=5):
    col = client.get_collection(IMAGE_COLLECTION)
    img = Image.open(img_path).convert("RGB")
    vec = emb_img.embed_image(img)
    vec = np.array(vec).astype("float32").reshape(1,-1).tolist()
    res = col.query(query_embeddings=vec, n_results=k, include=["metadatas","uris"])
    # return list of uids or filenames from metadatas
    if res and res.get("metadatas"):
        return [m.get("uid") or m.get("filename") for m in res["metadatas"][0]]
    return []

def query_text(client, emb_text, text_query, k=5):
    col = client.get_collection(TEXT_COLLECTION)
    vec = emb_text.embed_text(text_query)
    vec = np.array(vec).astype("float32").reshape(1,-1).tolist()
    res = col.query(query_embeddings=vec, n_results=k, include=["metadatas","uris"])
    if res and res.get("metadatas"):
        return [m.get("uid") or m.get("filename") for m in res["metadatas"][0]]
    return []

def precision_at_k(preds, truths, k):
    # preds: list of lists; truths: list of sets
    ps = []
    for p, t in zip(preds, truths):
        hit = sum(1 for x in p[:k] if x in t)
        ps.append(hit / k)
    return sum(ps) / len(ps) if ps else 0.0

def main(eval_csv_path, k=5):
    client = chromadb.PersistentClient(path=PERSIST_PATH)
    emb_img = ImageEmbedder()
    emb_text = TextEmbedder()

    preds = []
    truths = []

    with open(eval_csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            qtype = row["query_type"].strip().lower()
            qval = row["query_value"].strip()
            gt = set(x.strip() for x in row["ground_truth_ids"].split(";") if x.strip())

            if qtype == "image":
                p = query_image(client, emb_img, qval, k=k)
            else:
                p = query_text(client, emb_text, qval, k=k)
            preds.append(p)
            truths.append(gt)

    p_at_k = precision_at_k(preds, truths, k)
    p_at_1 = precision_at_k(preds, truths, 1)
    print(f"Precision@{k}: {p_at_k:.4f}")
    print(f"Precision@1: {p_at_1:.4f}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python scripts/precision_at_k.py eval.csv [k]")
        sys.exit(1)
    csv_path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    main(csv_path, k)
