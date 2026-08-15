import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# scripts/test_query_chroma.py
import chromadb
import numpy as np
from PIL import Image
from src.embeddings.image_embedder import ImageEmbedder
from src.embeddings.text_embedder import TextEmbedder   # if exists; if not, we'll use a random vec
import sys

PERSIST_PATH = "data/processed/chroma"
IMAGE_COLLECTION = "med_images"
TEXT_COLLECTION = "med_text"

def get_client():
    return chromadb.PersistentClient(path=PERSIST_PATH)

def print_collection_info(client, name):
    col = client.get_collection(name)
    ids = col.get().get("ids", [])
    print(f"Collection '{name}' contains {len(ids)} items")
    # print a single metadata sample if available
    if ids:
        sample_id = ids[0]
        try:
            item = col.get(ids=[sample_id], include=["metadatas","documents"])
            print(" Sample metadata:", item.get("metadatas"))
        except Exception as e:
            print(" Could not show sample metadata:", e)

def test_image_query(client):
    print("\n=== Image retrieval test ===")
    emb = ImageEmbedder()
    sample_image = "data/raw/iu_xray_kaggle/images/images_normalized/1_IM-0001-3001.dcm.png"  # <- change this to a real image path you have
    try:
        img = Image.open(sample_image).convert("RGB")
    except Exception as e:
        print("Could not open sample image:", e)
        return

    vec = emb.embed_image(img)
    vec = np.array(vec).astype("float32").reshape(1, -1).tolist()
    col = client.get_collection(IMAGE_COLLECTION)
    out = col.query(query_embeddings=vec, n_results=5, include=["metadatas","documents","distances"])
    print("Results:", out)

def test_text_query(client):
    print("\n=== Text retrieval test ===")
    from src.embeddings.text_embedder import TextEmbedder
    import numpy as np

    emb = TextEmbedder()
    query = "right lower lobe consolidation"   # change to any clinical query you want
    vec = emb.embed_text(query)                # returns (768,)
    vec = np.array(vec).astype("float32").reshape(1, -1).tolist()

    col = client.get_collection(TEXT_COLLECTION)
    out = col.query(query_embeddings=vec, n_results=5, include=["metadatas","documents","distances"])
    print("Results:", out)


def main():
    client = get_client()
    print("Opened Chroma at:", PERSIST_PATH)
    print_collection_info(client, IMAGE_COLLECTION)
    print_collection_info(client, TEXT_COLLECTION)
    test_image_query(client)
    test_text_query(client)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
