# import chromadb
# from chromadb.config import Settings
# from src.embeddings.text_embedder import TextEmbedder
# from src.embeddings.image_embedder import ImageEmbedder

# class MultimodalRetriever:
#     def __init__(self, persist_dir="data/processed/chroma", top_k=5):
#         self.client = chromadb.PersistentClient(path=persist_dir)
#         self.text_collection = self.client.get_collection("med_text")
#         self.image_collection = self.client.get_collection("med_images")
#         self.text_embedder = TextEmbedder()
#         self.image_embedder = ImageEmbedder()
#         self.top_k = top_k

#     def retrieve(self, question: str):
#         # 1. Text-based retrieval
#         q_text_emb = self.text_embedder.embed(question)
#         text_results = self.text_collection.query(
#             query_embeddings=q_text_emb.tolist(),
#             n_results=self.top_k,
#         )

#         # 2. Image-based retrieval (using MedCLIP text encoder)
#         q_img_emb = self.image_embedder.embed_text(question)
#         image_results = self.image_collection.query(
#             query_embeddings=q_img_emb.tolist(),
#             n_results=self.top_k,
#         )

#         return text_results, image_results

import chromadb
from chromadb.config import Settings
from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder

class MultimodalRetriever:
    def __init__(self, persist_dir="data/processed/chroma", top_k=5):
        # Keep the image embedder (for indexing images) but use text embedder for text queries.
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.text_collection = self.client.get_collection("med_text")
        self.image_collection = self.client.get_collection("med_images")
        self.text_embedder = TextEmbedder()
        self.image_embedder = ImageEmbedder()
        self.top_k = top_k

    def retrieve(self, question: str):
        # 1. Text-based retrieval (use PubMedBERT)
        q_text_emb = self.text_embedder.embed(question)
        text_results = self.text_collection.query(
            query_embeddings=q_text_emb.tolist(),
            n_results=self.top_k,
        )

        # 2. Image-based retrieval: use the same text embedder to query image captions
        #    (we stored image captions as 'documents' in med_images collection)
        q_img_emb = self.text_embedder.embed(question)
        image_results = self.image_collection.query(
            query_embeddings=q_img_emb.tolist(),
            n_results=self.top_k,
        )

        return text_results, image_results
