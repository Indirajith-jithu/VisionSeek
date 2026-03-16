import requests
import base64
import os
from concurrent.futures import ThreadPoolExecutor



class ExplanationService:

    def __init__(self):

        self.api_key = os.getenv("OPENROUTER_API_KEY")

        self.url = "https://openrouter.ai/api/v1/chat/completions"

        self.model = "nvidia/nemotron-nano-12b-v2-vl:free"

    def encode_image(self, image_path):

        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()

    def _generate_single(self, query, image_path):

        base64_image = self.encode_image(image_path)

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""
The user query is: "{query}".

Determine whether the image matches the query.

Rules:
- If the image is similar to the query, explain briefly in 1–2 sentences why it matches.
- If the image is NOT similar to the query, start the response with: "No similar" and then give 1–2 sentences explaining why it does not match.
- Keep the answer concise.
"""
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(self.url, headers=headers, json=payload)

        result = response.json()
        # print(result)
        return result["choices"][0]["message"]["content"]
    
    def generate_explanations(self, query, image_paths):

        with ThreadPoolExecutor(max_workers=5) as executor:

            futures = [
                executor.submit(self._generate_single, query, img)
                for img in image_paths
            ]

        return [f.result() for f in futures]
    


if __name__ == "__main__":
    explainer = ExplanationService()

    explanation = explainer.generate_explanation(
        query="dog in car",
        image_path="images\\00166.jpg"
    )

    print(explanation)