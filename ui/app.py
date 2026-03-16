import streamlit as st
import requests
from PIL import Image

API_URL = "http://localhost:8000/search"

st.set_page_config(page_title="Visual Search", layout="wide")

st.title("🔎 AI Visual Search")
st.write("Search images using natural language")

query = st.text_input("Enter your query")

if st.button("Search"):

    if query == "":
        st.warning("Please enter a query")
    else:
        with st.spinner("Searching..."):
            response = requests.post(API_URL, json={"query": query})

        data = response.json()

        results = data["results"]

        st.subheader("Results")

        cols = st.columns(5)

        for i, result in enumerate(results):

            img_path = result["image"]
            score = result["score"]
            explanation = result.get("explanation", "No explanation available")

            image = Image.open(img_path)

            with cols[i]:
                st.image(image, use_container_width=True)
                st.caption(f"Score: {score:.3f}")
                with st.expander("🧠 Explanation"):
                    st.write(explanation)