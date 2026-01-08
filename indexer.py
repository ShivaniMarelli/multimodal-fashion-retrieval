import os
import torch
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm

IMAGE_DIR = "data/images"
EMB_SAVE_PATH = "image_embeddings.npy"
PATHS_SAVE_PATH = "image_paths.npy"

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

image_paths = [
    os.path.join(IMAGE_DIR, img)
    for img in os.listdir(IMAGE_DIR)
    if img.lower().endswith((".jpg", ".png", ".jpeg"))
]

image_embeddings = []

with torch.no_grad():
    for img_path in tqdm(image_paths):
        image = Image.open(img_path).convert("RGB")
        image_input = preprocess(image).unsqueeze(0).to(device)
        embedding = model.encode_image(image_input)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        image_embeddings.append(embedding.cpu().numpy())

image_embeddings = np.vstack(image_embeddings)

np.save(EMB_SAVE_PATH, image_embeddings)
np.save(PATHS_SAVE_PATH, np.array(image_paths))
