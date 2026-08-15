# src/retrieval/retriever.py
import chromadb
from chromadb.config import Settings
from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder
import numpy as np

class MultimodalRetriever:
    def __init__(self, persist_dir="data/processed/chroma", top_k=5):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.text_collection = self.client.get_collection("med_text")
        self.image_collection = self.client.get_collection("med_images")
        self.text_embedder = TextEmbedder()  # 768-d PubMedBERT
        self.image_embedder = ImageEmbedder()  # 512-d MedCLIP (for image indexing)
        self.top_k = top_k

    def _to_1d_numpy(self, arr):
        """Convert tensor/array to 1-D numpy array."""
        if arr is None:
            return None
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        arr = np.asarray(arr)
        if arr.ndim > 1 and arr.shape[0] == 1:
            arr = arr.reshape(-1)
        return arr.astype(float)

    def retrieve(self, question: str):
        """
        Returns (text_results, image_results) where each is the dict returned by 
        chroma.Collection.query for a single query.
        """
        # Use PubMedBERT (768-d) to query text collection
        q_text_emb = self.text_embedder.embed_text(question)
        q_text_emb = self._to_1d_numpy(q_text_emb)
        
        text_results = self.text_collection.query(
            query_embeddings=[q_text_emb.tolist()],
            n_results=self.top_k,
        )

        # For image collection, check what dimension it was indexed with
        # If it's 768-d (PubMedBERT), use text_embedder
        # If it's 512-d (MedCLIP), use image_embedder
        
        # Try to determine dimension by checking collection metadata
        try:
            # Attempt with PubMedBERT embedding first (768-d)
            image_results = self.image_collection.query(
                query_embeddings=[q_text_emb.tolist()],
                n_results=self.top_k,
            )
        except Exception as e:
            # If that fails, try MedCLIP embedding (512-d)
            if "dimension" in str(e).lower():
                q_img_emb = self.image_embedder.embed_text(question)
                q_img_emb = self._to_1d_numpy(q_img_emb)
                image_results = self.image_collection.query(
                    query_embeddings=[q_img_emb.tolist()],
                    n_results=self.top_k,
                )
            else:
                raise e

        return text_results, image_results

# # src/retrieval/retriever.py  (replace the retrieve method with this)
# import chromadb
# from chromadb.config import Settings
# from src.embeddings.text_embedder import TextEmbedder
# from src.embeddings.image_embedder import ImageEmbedder
# import numpy as np

# class MultimodalRetriever:
#     def __init__(self, persist_dir="data/processed/chroma", top_k=5):
#         # Keep the image embedder (for indexing images) but use text embedder for text queries.
#         # Using PersistentClient; if your code uses different client, this still mirrors original.
#         self.client = chromadb.PersistentClient(path=persist_dir)
#         self.text_collection = self.client.get_collection("med_text")
#         self.image_collection = self.client.get_collection("med_images")
#         self.text_embedder = TextEmbedder()
#         self.image_embedder = ImageEmbedder()
#         self.top_k = top_k

#     def _to_1d_numpy(self, arr):
#         # Accept torch tensors or numpy arrays and produce 1-D numpy float list
#         if arr is None:
#             return None
#         if hasattr(arr, "detach"):
#             arr = arr.detach().cpu().numpy()
#         arr = np.asarray(arr)
#         if arr.ndim > 1 and arr.shape[0] == 1:
#             arr = arr.reshape(-1)
#         return arr.astype(float)

#     def retrieve(self, question: str):
#         """
#         Returns (text_results, image_results) where each is the dict returned by chroma.Collection.query
#         for a single query (documents/ids/distances lists are single-element lists).
#         """
#         # 1. Text-based retrieval (use PubMedBERT)
#         # Use embed_text for single-string queries
#         # q_text_emb = self.text_embedder.embed_text(question)
#         # q_text_emb = self._to_1d_numpy(q_text_emb)
#         # # chroma expects a list of embeddings for batch queries
#         # text_results = self.text_collection.query(
#         #     query_embeddings=[q_text_emb.tolist()],
#         #     n_results=self.top_k,
#         # )

#         # # 2. Image-based retrieval: use the text embedder to query image captions/indexed text
#         # q_img_emb = self.text_embedder.embed_text(question)
#         # q_img_emb = self._to_1d_numpy(q_img_emb)
#         # image_results = self.image_collection.query(
#         #     query_embeddings=[q_img_emb.tolist()],
#         #     n_results=self.top_k,
#         # )
#         # Use MedCLIP text embedding (512-d) to query both collections
#         q_emb = self.image_embedder.embed_text(question)   # returns numpy (1,D) or (D,)
#         q_emb = self._to_1d_numpy(q_emb)

#         # query the text collection (text docs indexed with MedCLIP vectors)
#         text_results = self.text_collection.query(
#             query_embeddings=[q_emb.tolist()],
#             n_results=self.top_k,
#         )

#         # query the image collection (if images were indexed with MedCLIP image embeddings, this aligns well)
#         image_results = self.image_collection.query(
#             query_embeddings=[q_emb.tolist()],
#             n_results=self.top_k,
#         )


#         return text_results, image_results
