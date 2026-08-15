import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# scripts/image_to_text_link.py
import chromadb
import numpy as np
from PIL import Image
from src.embeddings.image_embedder import ImageEmbedder

PERSIST_PATH = "data/processed/chroma"
IMAGE_COLLECTION = "med_images"
TEXT_COLLECTION = "med_text"

def main(sample_image_path: str, top_k: int = 5):
    client = chromadb.PersistentClient(path=PERSIST_PATH)
    img_col = client.get_collection(IMAGE_COLLECTION)
    text_col = client.get_collection(TEXT_COLLECTION)

    emb = ImageEmbedder()
    img = Image.open(sample_image_path).convert("RGB")
    vec = emb.embed_image(img)
    vec = np.array(vec).astype("float32").reshape(1, -1).tolist()

    # Query image collection for nearest images (optional)
    img_out = img_col.query(query_embeddings=vec, n_results=top_k, include=["metadatas","uris","distances","documents"])
    print("Top images (from med_images):")
    print(img_out)

    # Option A: find text chunks that reference the best filename(s)
    if img_out.get("metadatas"):
        filenames = [m.get("filename") for m in img_out["metadatas"][0] if m.get("filename")]
        print("Candidate filenames from top images:", filenames)

        # Query text collection using each filename as a filter if you have a `filename` metadata
        for fn in filenames[:3]:
            print(f"\n-- Text chunks with filename == {fn} --")
            try:
                res = text_col.query(n_results=top_k, where={"filename": fn}, include=["metadatas","documents","distances"])
                print(res)
            except Exception as e:
                print("filter search failed (maybe metadata field name differs):", e)

    # Option B: also query med_text using the image embedding directly (cross-modal)
    try:
        text_out = text_col.query(query_embeddings=vec, n_results=top_k, include=["metadatas","documents","distances"])
        print("\nTop text chunks by embedding similarity (image->text):")
        print(text_out)
    except Exception as e:
        print("Direct image->text query failed:", e)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python scripts/image_to_text_link.py <sample_image_path> [top_k]")
        sys.exit(1)
    img_path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    main(img_path, k)
