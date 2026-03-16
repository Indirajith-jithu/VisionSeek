import faiss
import pickle
import numpy as np


class SearchService:

    def __init__(self, index_path, metadata_path, model):

        self.index = faiss.read_index(index_path)

        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

        self.model = model

    def search(self, query, k=5):

        query_embedding = self.model.encode_text([query])

        scores, ids = self.index.search(query_embedding, k)

        results = []

        for score, idx in zip(scores[0], ids[0]):

            image_path = self.metadata[int(idx)]

            results.append({
                "image": image_path,
                "score": float(score)
            })

        return results