import chromadb
from chromadb.config import Settings
from .text_embedder import TextEmbedder
from .image_embedder import ImageEmbedder
import uuid
import math
from tqdm import tqdm
import numpy as np


class IndexBuilder:
    def __init__(self, persist_dir="data/processed/chroma"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.text_collection = self.client.get_or_create_collection(
            "med_text"
        )
        self.image_collection = self.client.get_or_create_collection(
            "med_images"
        )
        self.text_embedder = TextEmbedder()
        self.image_embedder = ImageEmbedder()

    # def add_text_docs(self, docs):
    #     # docs: list of dicts: {"id", "text", "meta"}
    #     embeddings = self.text_embedder.embed([d["text"] for d in docs])
    #     self.text_collection.add(
    #         ids=[d["id"] for d in docs],
    #         embeddings=embeddings.tolist(),
    #         documents=[d["text"] for d in docs],
    #         metadatas=[d.get("meta", {}) for d in docs],
    #     )
    def add_text_docs(self, docs, batch_size=32, embed_max_length=512, chunk_size=5000):
        """
        docs: list of dicts with a 'text' key (and optional metadata)
        batch_size: how many texts to encode per forward pass
        embed_max_length: tokenizer truncation length
        chunk_size: maximum number of items to send in one Chroma .add() call
                    (must be <= your Chroma server's max batch size; default 5000)
        """
        # Prepare texts and metadata
        texts = [d["text"] for d in docs]
        metadatas = [d.get("meta", {}) for d in docs]  # adapt to your field names

        # 1) Compute embeddings in safe batches using your TextEmbedder
        # Ensure the embedder uses matching batch_size and max_length
        embeddings = self.text_embedder.embed(
            texts,
            batch_size=batch_size,
            max_length=embed_max_length,
        )  # returns numpy array (N, D)

        # 2) Prepare ids (strings)
        n = len(texts)
        ids = [str(uuid.uuid4()) for _ in range(n)]

        # 3) Add to Chroma in chunks (convert embeddings to lists)
        # Convert embeddings to Python list-of-lists to be safe for Chroma client
        if isinstance(embeddings, np.ndarray):
            embeddings_list = embeddings.tolist()
        else:
            # if it's already a list-like, try to coerce
            embeddings_list = [list(e) for e in embeddings]

        total_chunks = math.ceil(n / chunk_size)
        for i in tqdm(range(total_chunks), desc="Adding to Chroma", leave=True):
            start = i * chunk_size
            end = min(n, (i + 1) * chunk_size)

            chunk_ids = ids[start:end]
            chunk_embs = embeddings_list[start:end]
            chunk_meta = metadatas[start:end]
            chunk_docs = texts[start:end]

            # Chroma add
            self.text_collection.add(
                ids=chunk_ids,
                embeddings=chunk_embs,
                metadatas=chunk_meta,
                documents=chunk_docs,
            )

        print(f"Added {n} documents to Chroma in {total_chunks} chunk(s).")

    def add_image_docs(self, image_items):
        # image_items: {"id", "image", "caption", "meta"}
        # image is PIL.Image or path; caption is textual description/report
        import numpy as np

        img_embs = []
        ids, docs, metas = [], [], []

        for item in image_items:
            emb = self.image_embedder.embed_image(item["image"])
            img_embs.append(emb[0])
            ids.append(item["id"])
            docs.append(item["caption"])  # text shown to LLM
            metas.append(item.get("meta", {}))

        self.image_collection.add(
            ids=ids,
            embeddings=np.stack(img_embs).tolist(),
            documents=docs,
            metadatas=metas,
        )
