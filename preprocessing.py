import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import os

# create embeddings folder
os.makedirs("embeddings", exist_ok=True)

# load dataset
df = pd.read_csv("data/dataset - Sheet1.csv")

# split disease and symptoms
split_cols = df['disease'].str.split(r'\s{2,}', n=1, expand=True)
df['disease'] = split_cols[0]
df['symptoms'] = split_cols[1]

# remove missing values
df = df.fillna("")

# ensure everything is string
df["disease"] = df["disease"].astype(str)
df["symptoms"] = df["symptoms"].astype(str)
df["cure"] = df["cure"].astype(str)

# create combined medical text
df["text"] = (
    "Disease: " + df["disease"] +
    ". Symptoms: " + df["symptoms"] +
    ". Cure: " + df["cure"]
)

print("Processed dataset:\n")
print(df[["disease", "symptoms", "cure"]].head())

# load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# create embeddings
texts = df["text"].tolist()
embeddings = model.encode(texts)

embeddings = np.array(embeddings).astype("float32")

# build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# save index
faiss.write_index(index, "embeddings/disease_index.faiss")

# save text chunks
with open("embeddings/disease_texts.pkl", "wb") as f:
    pickle.dump(texts, f)

print("\nEmbeddings created successfully!")