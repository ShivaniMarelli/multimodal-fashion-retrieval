import streamlit as st
import torch
import clip
import numpy as np
from PIL import Image

st.title("Fashion Image Retrieval")

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _ = clip.load("ViT-B/32", device=device)

image_embeddings = np.load("image_embeddings.npy")
image_paths = np.load("image_paths.npy")
image_embeddings = torch.tensor(image_embeddings).to(device)

query = st.text_input("Enter search query")

if query:
    with torch.no_grad():
        text = clip.tokenize([query]).to(device)
        text_embedding = model.encode_text(text)
        text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)

    scores = (image_embeddings @ text_embedding.T).squeeze()
    topk = scores.topk(5)

    st.subheader("Top Results")
    for idx in topk.indices:
        img = Image.open(image_paths[idx])
        st.image(img, use_container_width=True)
