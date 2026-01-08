# Multimodal Fashion & Context Image Retrieval

This project implements a multimodal image retrieval system that allows users to search fashion images using natural language queries. The system understands descriptions related to clothing, color, environment, and overall style, and retrieves the most relevant images from a fashion image collection.

This work was developed as part of the Glance ML Internship Assignment, with a primary focus on machine learning logic and retrieval performance rather than frontend engineering.

## Problem Overview

Given a free-form text query such as “Casual weekend outfit for a city walk”, the system retrieves the most relevant fashion images by capturing semantic meaning from both text and images in a shared embedding space.

## Project Structure

fashion/
├── indexer.py
├── retriever.py
├── app.py
├── README.md
├── requirements.txt
├── image_embeddings.npy
├── image_paths.npy
└── data/
    └── images/ (not included due to size)

## Approach

The solution is implemented as a two-stage pipeline.

In the indexing stage, all images are processed using a pretrained vision–language model (CLIP). Each image is converted into a fixed-length vector embedding, and these embeddings are stored along with their corresponding image paths for efficient retrieval.

In the retrieval stage, a user’s text query is encoded into the same embedding space. Cosine similarity is then used to compare the text embedding with image embeddings, and the top-k most similar images are returned.

This design supports zero-shot retrieval and does not require any additional model training or manual annotation.

## Model Used

CLIP (ViT-B/32) is used to generate joint image and text embeddings, with cosine similarity applied for vector matching.

## Setup Instructions

Create and activate a virtual environment:

python -m venv venv  
venv\Scripts\activate  

Install required dependencies:

pip install -r requirements.txt  

## Indexing Images

Generate image embeddings by running:

python indexer.py  

This step produces the files image_embeddings.npy and image_paths.npy.

## Running Retrieval (Command Line)

To search images using a natural language query:

python retriever.py  

Enter a query when prompted, and the system will return the top matching images.

## Running the UI (Optional)

A lightweight Streamlit-based UI is provided for interactive querying:

streamlit run app.py  

## Example Queries

Professional business attire inside a modern office  
Casual weekend outfit for a city walk  
Someone wearing a blue shirt sitting on a park bench  
A red tie and a white shirt in a formal setting  
A person in a bright yellow raincoat  

## Results

The system retrieves visually relevant fashion images for multi-attribute and contextual queries. Example output screenshots are included in the submission report.

## Limitations

Fine-grained compositional understanding may not always be perfect. Environmental context is learned implicitly, and retrieval quality depends on the diversity and size of the dataset.

## Future Improvements

Future work could include explicit modeling of clothing attributes and colors, integration of scene classification for better context understanding, fashion-specific fine-tuning of embeddings, and scaling retrieval using dedicated vector databases.

## Notes

Image data is excluded from the repository due to size constraints. The project emphasizes modular design, scalability, and clear ML reasoning.
