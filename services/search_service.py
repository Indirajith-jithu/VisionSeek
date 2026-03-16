import faiss
import pickle
import numpy as np
from services.explanation_service import ExplanationService


class SearchService:

    def __init__(self, index_path, metadata_path, model):

        self.index = faiss.read_index(index_path)

        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

        self.model = model
        self.explainer = ExplanationService()
    def _search(self, query, k=5):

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
    
    def search(self, query, k=5):

        query_embedding = self.model.encode_text([query])

        scores, ids = self.index.search(query_embedding, k)

        image_paths = [self.metadata[idx] for idx in ids[0]]

        explanations = self.explainer.generate_explanations(query, image_paths)

        results = []

        for img, score, exp in zip(image_paths, scores[0], explanations):

            results.append({
                "image": img,
                "score": float(score),
                "explanation": exp
            })

        return results