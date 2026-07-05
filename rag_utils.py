import pickle
import re
from pathlib import Path
import pandas as pd

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Base directory for relative paths
BASE_DIR = Path(__file__).resolve().parent

#  Load embedding model once
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

#  Load FAISS index (path relative to this file)
index_path = str(BASE_DIR / "embeddings" / "disease_index.faiss")
index = faiss.read_index(index_path)

# Load stored texts
texts_path = BASE_DIR / "embeddings" / "disease_texts.pkl"
with open(texts_path, "rb") as f:
    disease_texts = pickle.load(f)

# directory to store surrogate model artifacts
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

# surrogate model filenames
VEC_PATH = models_dir / "tfidf_vectorizer.pkl"
MODEL_PATH = models_dir / "surrogate_model.pkl"
EXPLAINER_PATH = models_dir / "shap_explainer.pkl"


def clean_text(text):
    """
    Remove duplicates, extra spaces, and noisy formatting
    """
    text = text.replace("\n", " ")
    text = " ".join(text.split())

    # Remove repeated phrases
    words = text.split()
    unique_words = []
    for w in words:
        if w not in unique_words:
            unique_words.append(w)

    return " ".join(unique_words[:80])  # limit length


def _train_surrogate_model(train_csv=None, force=False):
    """
    Train a simple TF-IDF + LogisticRegression surrogate model to predict relevance
    from `short_question` + `short_answer` -> `label` using the provided training CSV.
    Saves vectorizer, model, and SHAP explainer to disk.
    """

    if VEC_PATH.exists() and MODEL_PATH.exists() and EXPLAINER_PATH.exists() and not force:
        # already trained
        try:
            with open(VEC_PATH, "rb") as f:
                vectorizer = pickle.load(f)
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(EXPLAINER_PATH, "rb") as f:
                explainer = pickle.load(f)
            return vectorizer, model, explainer
        except Exception:
            pass

    train_path = (
        Path(train_csv)
        if train_csv
        else Path(__file__).resolve().parent / "data" / "train_data_chatbot.csv"
    )

    df = pd.read_csv(train_path)
    # create simple text feature: question + answer
    df = df.fillna("")
    df["feature_text"] = df["short_question"].astype(str) + " " + df["short_answer"].astype(str)

    X_text = df["feature_text"].tolist()
    y = df["label"].astype(int).tolist()

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X = vectorizer.fit_transform(X_text)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)

    # create SHAP explainer (LinearExplainer works well for linear models)
    try:
        import shap

        # use a small background sample
        bg = X[np.random.choice(X.shape[0], min(200, X.shape[0]), replace=False)].toarray()
        explainer = shap.LinearExplainer(clf, bg, feature_perturbation="interventional")
    except Exception:
        explainer = None

    with open(VEC_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(EXPLAINER_PATH, "wb") as f:
        pickle.dump(explainer, f)

    return vectorizer, clf, explainer


def _parse_tags(tags_string):
    if not tags_string or not isinstance(tags_string, str):
        return []

    matches = re.findall(r"'([^']+)'|\"([^\"]+)\"", tags_string)
    tags = [m[0] or m[1] for m in matches if m[0] or m[1]]
    if not tags:
        tags = [tag.strip().strip("[]\"'") for tag in re.split(r"[,;]", tags_string) if tag.strip()]

    normalized = [tag.lower().strip() for tag in tags if tag.strip()]
    return normalized


def _is_doc_relevant(doc, expected_terms):
    doc_text = doc.lower()
    for term in expected_terms:
        if term in doc_text:
            return True
        if all(word in doc_text for word in term.split() if word):
            return True
    return False


def explain_retrieval(query, top_k=3, negative_count=None, reply=None):
    docs = retrieve_disease_info(query, top_k=top_k)
    # Provide a short explanation for each retrieved doc using the surrogate model
    explanation = explain_query_docs(query, docs)
    return docs, explanation


def explain_query_docs(query, docs, negative_count=4, reply=None):
    """
    Explain relevance of each `doc` for `query` using SHAP on the surrogate model.
    Returns dict with explanations per document: model score and top positive/negative tokens.
    Falls back to TF-IDF importance if SHAP fails.
    """
    # train or load surrogate model
    vectorizer, clf, explainer = _train_surrogate_model()

    results = []

    feature_names = []
    try:
        feature_names = vectorizer.get_feature_names_out()
    except Exception:
        feature_names = []

    for i, doc in enumerate(docs):
        combined = query + " " + doc
        X = vectorizer.transform([combined])

        proba = float(clf.predict_proba(X)[0][1]) if hasattr(clf, "predict_proba") else float(clf.decision_function(X)[0])

        top_pos = []
        top_neg = []
        
        # Try SHAP explanation first
        if explainer is not None:
            try:
                shap_vals = explainer.shap_values(X.toarray())
                
                # shap_vals shape: (n_features,) or (2, n_features) depending on version
                if isinstance(shap_vals, list) or (hasattr(shap_vals, "shape") and shap_vals.ndim == 2 and shap_vals.shape[0] > 1):
                    # binary classifier -> take class 1
                    vals = shap_vals[1] if isinstance(shap_vals, list) else shap_vals[1]
                else:
                    vals = shap_vals

                vals = np.array(vals).ravel()
                
                # map non-zero tfidf indices to tokens
                nz = X.nonzero()[1]
                
                token_importances = []
                for idx in nz:
                    token = feature_names[idx] if feature_names and idx < len(feature_names) else str(idx)
                    token_importances.append((token, float(vals[idx])))

                # sort by importance
                token_importances = sorted(token_importances, key=lambda x: -abs(x[1]))
                
                top_pos = [(t, float(v)) for t, v in token_importances if float(v) > 0][:3]
                top_neg = [(t, float(v)) for t, v in token_importances if float(v) < 0][:3]
            except Exception:
                top_pos = []
                top_neg = []
        
        # Fallback to TF-IDF importance if SHAP failed or explainer is None
        if not top_pos and not top_neg:
            try:
                X_dense = X.toarray()[0]
                nz = X.nonzero()[1]
                
                # Use model coefficients (if available) for positive/negative importance
                token_scores = []
                if hasattr(clf, 'coef_'):
                    # LogisticRegression has coefficients for each feature
                    coef = clf.coef_[0]
                    for idx in nz:
                        token = feature_names[idx] if feature_names and idx < len(feature_names) else str(idx)
                        # Combine TF-IDF score with model coefficient
                        tfidf_score = float(X_dense[idx])
                        coef_score = float(coef[idx]) if idx < len(coef) else 0.0
                        importance = float(tfidf_score * coef_score)
                        token_scores.append((token, importance))
                else:
                    # Fallback to just TF-IDF score
                    for idx in nz:
                        token = feature_names[idx] if feature_names and idx < len(feature_names) else str(idx)
                        score = float(X_dense[idx])
                        token_scores.append((token, score))
                
                # Sort by score
                token_scores = sorted(token_scores, key=lambda x: x[1], reverse=True)
                
                # Separate positive and negative
                top_pos = [(t, float(v)) for t, v in token_scores if float(v) > 0][:3]
                top_neg = [(t, float(v)) for t, v in token_scores if float(v) < 0][:3]
            except Exception:
                top_pos = []
                top_neg = []
        
        results.append({
            "doc_index": i,
            "doc": doc,
            "score": proba,
            "top_positive_tokens": top_pos,
            "top_negative_tokens": top_neg,
        })

    return {"query": query, "summary": f"Explained {len(docs)} docs", "explanations": results}


def retrieve_disease_info(query, top_k=3, threshold=1.5):
    """
    Retrieve most relevant medical info using FAISS
    """

    # 🔹 Convert query to embedding
    query_vec = model.encode([query])
    query_vec = np.array(query_vec).astype("float32")

    # 🔹 Search FAISS index
    distances, indices = index.search(query_vec, top_k)

    results = []

    for idx, dist in zip(indices[0], distances[0]):

        #  Filter irrelevant results (distance threshold)
        if dist < threshold:
            text = disease_texts[idx]

            # Clean the text
            text = clean_text(text)

            # Avoid duplicates
            if text not in results:
                results.append(text)

    # Limit final context size
    return results[:3]