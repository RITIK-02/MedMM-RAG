# tools/check_image_embed_dim.py

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
# from PIL import Image
# from src.embeddings.image_embedder import ImageEmbedder

# ie = ImageEmbedder()
# print("Device:", ie.device)
# dim = ie.get_embedding_dim()
# print("Image embedding dimension reported by model:", dim)

# # quick local image test (pick a small PNG in repo or create a blank)
# img = Image.new("RGB", (224,224), color=(128,128,128))
# emb = ie.embed_image(img)   # shape (1, D)
# print("embed numpy shape:", emb.shape)
# print("first 5 values:", emb[0][:5])

# tools/rebuild_med_images.py
# import chromadb
# from src.embeddings.index_builder import IndexBuilder
# from chromadb.config import Settings

# # NOTE: persistent path must match what IndexBuilder used (default "data/processed/chroma")
# persist_dir = "data/processed/chroma"
# client = chromadb.PersistentClient(path=persist_dir)

# # delete existing collection (if present)
# try:
#     client.delete_collection("med_images")
#     print("Deleted old collection med_images")
# except Exception as e:
#     print("Delete collection error (maybe not existing):", e)

# now rebuild: create builder and call add_image_docs with your image items loader
# builder = IndexBuilder(persist_dir=persist_dir)

# # load your image_items in the project-specific format:
# # image_items must be a list of dicts: {"id": str, "image": PIL.Image.Image, "caption": str, "meta": {...}}
# from data.loaders import load_image_items  # replace with your actual loader
# image_items = load_image_items()           # implement this or import your loader

# builder.add_image_docs(image_items)
# print("Rebuilt med_images with current embedder.")


# import chromadb
# from src.embeddings.index_builder import IndexBuilder
# from PIL import Image
# import os
# import pandas as pd

# # ----------------------
# # IU X-RAY DATA PATHS
# # ----------------------
# CSV_PATH = "data/raw/iu_xray_kaggle/indiana_projections.csv"
# IMAGE_ROOT = "data/raw/iu_xray_kaggle/images/images_normalized"

# def load_image_items():
#     df = pd.read_csv(CSV_PATH)

#     items = []
#     for _, row in df.iterrows():
#         filename = row["filename"]   # e.g., "CXR1234_IM_0001.dcm.png"
#         img_path = os.path.join(IMAGE_ROOT, filename)

#         if not os.path.exists(img_path):
#             print("WARNING: missing image:", img_path)
#             continue

#         # load PIL image
#         image = Image.open(img_path).convert("RGB")

#         items.append({
#             "id": row["filename"],        # unique ID
#             "image": image,               # PIL image
#             "caption": "",                # IU-Xray projections have no caption; fill with empty or load reports
#             "meta": {
#                 "view": row.get("view", None),
#                 "patient_id": row.get("patient_id", None),
#             }
#         })

#     return items

# # ----------------------
# # REBUILD
# # ----------------------

# persist_dir = "data/processed/chroma"
# client = chromadb.PersistentClient(path=persist_dir)

# # remove old collection
# try:
#     client.delete_collection("med_images")
#     print("Deleted old med_images collection.")
# except:
#     print("med_images collection not found — creating new one.")

# builder = IndexBuilder(persist_dir=persist_dir)

# image_items = load_image_items()
# print("Loaded", len(image_items), "items from IU X-ray.")

# builder.add_image_docs(image_items)
# print("Rebuilt med_images successfully.")

# import numpy as np

# # Replace this with your embedder call
# def embed_text_stub(text: str):
#     # example: return embedder.embed_text(text)  # must return a list/np.array
#     return np.random.randn(512)  # temporary test: simulate 512-dim

# vec = embed_text_stub("test")
# print("type:", type(vec))
# arr = np.array(vec)
# print("shape:", arr.shape)
# assert arr.shape[-1] == 512, "Embedding dim must be 512"
# print("OK: embedding is 512-d")

import chromadb
import numpy as np
from chromadb.config import Settings  # some chroma versions use this

PERSIST_DIR = "./chroma_db"

# create client (adapt if your chroma import differs)
client = chromadb.Client(
)

COL_NAME = "my_collection_512"

# delete collection if it exists (start clean)
try:
    client.delete_collection(COL_NAME)
except Exception:
    pass

# create collection
collection = client.create_collection(name=COL_NAME)

# example docs
docs = ["This is document one.", "Second doc here."]
ids = ["doc0", "doc1"]

# --- IMPORTANT: make sure embeddings are lists of length 512 ---
def embed_text_stub(text: str):
    # replace with your embedder call, and ensure .tolist()
    v = np.random.randn(512)        # simulate 512-dim output
    return v.tolist()

embs = [embed_text_stub(d) for d in docs]

# sanity check
for i, e in enumerate(embs):
    if not isinstance(e, list):
        raise TypeError("Embedding must be a Python list")
    if len(e) != 512:
        raise ValueError(f"Embedding {i} length {len(e)} != 512")

collection.add(ids=ids, documents=docs, embeddings=embs)
print("Added", len(ids))

# quick query
# results = collection.query(
#     query_embeddings=[embeddings[0]],
#     n_results=2
# )
# print(results)

# stored = collection.get(ids=[ids[0]])
# print(stored.keys())  # see fields returned
# # depending on your Chroma version you may get embeddings back or not

# fetch everything for doc0
res = collection.get(ids=["doc0"], include=["embeddings", "documents", "metadatas"])
print(res.keys())          # should include 'embeddings'
print("emb shape:", np.array(res["embeddings"][0]).shape)

import numpy as np

def normalize(e):
    a = np.array(e, dtype=float)
    n = np.linalg.norm(a)
    return (a / (n + 1e-12)).tolist()

embs_norm = [normalize(e) for e in embs]
client.delete_collection(COL_NAME)
collection = client.create_collection(name=COL_NAME)
collection.add(ids=ids, documents=docs, embeddings=embs_norm)

# now queries with normalized query vector — L2 between normalized vecs relates to cosine.
q = normalize(embs_norm[0])  # query with the same doc's embedding
results = collection.query(query_embeddings=[q], n_results=2)
print(results)

import numpy as np
for i,e in enumerate(embs):
    a = np.array(e, dtype=float)
    print(i, "len:", a.shape, "norm:", np.linalg.norm(a))

res = collection.get(ids=ids, include=["embeddings", "documents", "metadatas"])
print(res)
