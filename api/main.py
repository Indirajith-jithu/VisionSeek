from fastapi import FastAPI
from pydantic import BaseModel

from models.clip_model import CLIPModelWrapper
from services.search_service import SearchService


app = FastAPI()

# Load model + vector store once
clip_model = CLIPModelWrapper()

search_service = SearchService(
    "services\image_index.faiss",
    "services\image_paths.pkl",
    clip_model
)


class QueryRequest(BaseModel):
    query: str


@app.post("/search")
def search_images(request: QueryRequest):

    results = search_service.search(request.query)

    return {
        "query": request.query,
        "results": results
    }