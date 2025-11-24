import streamlit as st
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import os

st.set_page_config(page_title="Semantic Text Similarity", layout="wide")
st.title("Semantic Text Similarity 🌐")
st.write("Сравнивайте смысловое сходство предложений — вручную, через CSV или HuggingFace датасеты.")

# ======================================================
#  Модельдер
# ======================================================
models_available = [
    "MiniLM",
    "BERT",
    "RoBERTa",
    "MiniLM (Multilingual)",
    "RuSBERT (RU)"
]

@st.cache_resource
def load_model(name):
    if name == "MiniLM":
        return SentenceTransformer('all-MiniLM-L6-v2')
    elif name == "BERT":
        return SentenceTransformer('bert-base-nli-mean-tokens')
    elif name == "RoBERTa":
        return SentenceTransformer('roberta-base-nli-stsb-mean-tokens')
    elif name == "MiniLM (Multilingual)":
        return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    else:
        return SentenceTransformer('DeepPavlov/rubert-base-cased-sentence')

# ======================================================
#  Batch Similarity
# ======================================================
def compute_similarity_batch(model, df, col1="sentence1", col2="sentence2", batch_size=4):
    sims = []
    for i in range(0, len(df), batch_size):
        batch_s1 = df[col1].iloc[i:i+batch_size].tolist()
        batch_s2 = df[col2].iloc[i:i+batch_size].tolist()

        emb1 = model.encode(batch_s1, batch_size=batch_size, convert_to_tensor=True)
        emb2 = model.encode(batch_s2, batch_size=batch_size, convert_to_tensor=True)

        batch_sims = util.cos_sim(emb1, emb2).diagonal().cpu().numpy()
        sims.extend(batch_sims)

        del emb1, emb2
        torch.cuda.empty_cache()

    return sims

# ======================================================
#  Метрики
# ======================================================
def compute_metrics(df, sim_col):
    pear, _ = pearsonr(df["score"], df[sim_col])
    spear, _ = spearmanr(df["score"], df[sim_col])
    mse = np.mean((df["score"] - df[sim_col])**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(df["score"] - df[sim_col]))
    r2 = 1 - (np.sum((df["score"] - df[sim_col])**2) /
              np.sum((df["score"] - np.mean(df["score"]))**2))
    return {
        "Pearson": pear,
        "Spearman": spear,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }

# ======================================================
#  1️⃣ Ручной ввод
# ======================================================
st.subheader("1️⃣ Ввод предложений вручную")

sent1 = st.text_area("Предложение 1")
sent2 = st.text_area("Предложение 2")

models_manual = st.multiselect(
    "Выберите модели (макс. 2):",
    models_available,
    default=["MiniLM"],
    max_selections=2,
    key="manual_models"
)

if st.button("Сравнить вручную"):
    if not sent1.strip() or not sent2.strip():
        st.warning("Введите оба предложения!")
    else:
        results = {}
        for model_name in models_manual:
            model = load_model(model_name)
            emb1 = model.encode(sent1, convert_to_tensor=True)
            emb2 = model.encode(sent2, convert_to_tensor=True)
            sim = float(util.cos_sim(emb1, emb2))
            results[model_name] = sim

        st.subheader("Результаты:")
        for name, sim in results.items():
            st.write(f"**{name}** → {sim:.3f}")

# ======================================================
#  2️⃣ CSV
# ======================================================
st.subheader("2️⃣ Загрузка CSV")
uploaded_file = st.file_uploader("Выберите CSV файл", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df.head())

    max_rows = st.number_input(
        "Максимум строк для обработки:",
        min_value=50,
        max_value=len(df),
        value=min(500, len(df))
    )
    df = df.head(max_rows)

    models_csv = st.multiselect(
        "Выберите модели (макс. 2):",
        models_available,
        default=["MiniLM"],
        max_selections=2,
        key="csv_models"
    )

    if st.button("Вычислить для CSV"):
        results_df = df.copy()

        for model_name in models_csv:
            st.info(f"Модель {model_name} обрабатывает...")
            model = load_model(model_name)

            sims = compute_similarity_batch(model, df)
            results_df[f"{model_name}_similarity"] = sims

            if "score" in df.columns:
                metrics = compute_metrics(results_df, f"{model_name}_similarity")
                st.write(f"### 📊 {model_name} Метрики")
                st.json(metrics)

        os.makedirs("data", exist_ok=True)
        results_df.to_csv("data/results.csv", index=False)

        st.success("Результаты сохранены → data/results.csv")

# ======================================================
#  3️⃣ HuggingFace датасеты
# ======================================================
st.subheader("3️⃣ HuggingFace датасеты")

dataset_choice = st.selectbox("Выберите датасет:", [
    "STS Benchmark",
    "Quora Question Pairs (QQP)",
    "RuSTS (RU)"
])

models_hf = st.multiselect(
    "Выберите модели (макс. 2):",
    models_available,
    default=["MiniLM"],
    max_selections=2,
    key="hf_models"
)

max_rows_hf = st.number_input(
    "Максимум строк:",
    min_value=50,
    max_value=2000,
    value=500
)

if st.button("Загрузить и анализировать"):
    try:
        if dataset_choice == "STS Benchmark":
            data = load_dataset("stsb_multi_mt", name="en")
            df = data["test"].to_pandas()
            df.rename(columns={"similarity_score": "score"}, inplace=True)

        elif dataset_choice == "Quora Question Pairs (QQP)":
            data = load_dataset("glue", "qqp")
            df = data["validation"].to_pandas()
            df.rename(columns={
                "question1": "sentence1",
                "question2": "sentence2",
                "label": "score"
            }, inplace=True)

        else:  # RuSTS
            data = load_dataset("ai-forever/ru-stsbenchmark-sts")
            split = "test" if "test" in data else "validation"
            df = pd.DataFrame(data[split])
            df.rename(columns={
                "sentence1": "sentence1",
                "sentence2": "sentence2",
                "similarity": "score"
            }, inplace=True)

        df = df.head(max_rows_hf)

        st.success(f"{dataset_choice} загружен! ({len(df)} строк)")
        st.dataframe(df.head())

        results_df = df.copy()

        for model_name in models_hf:
            st.info(f"Модель {model_name} считает сходство...")
            model = load_model(model_name)

            sims = compute_similarity_batch(model, df)
            results_df[f"{model_name}_similarity"] = sims

            metrics = compute_metrics(results_df, f"{model_name}_similarity")
            st.write(f"### 📊 {model_name}")
            st.json(metrics)

        os.makedirs("data", exist_ok=True)
        results_df.to_csv("data/results.csv", index=False)
        st.success("Готово! Результаты сохранены → data/results.csv")

    except Exception as e:
        st.error(f"Ошибка загрузки датасета: {e}")

