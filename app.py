import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Dapur Indeks — Arsip Pencarian Kuliner",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# KONFIGURASI PATH & PARAMETER
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent


def resolve_path(filename: str, subdirs: tuple[str, ...]) -> Path:
    candidates = [BASE_DIR / d / filename for d in subdirs] + [BASE_DIR / filename]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


CSV_PATH = resolve_path("dataset_crawling_kuliner_200.csv", ("data",))
EMB_PATH = resolve_path("doc_embeddings.npy", ("data",))
EVAL_SUMMARY_PATH = resolve_path("evaluasi_ringkasan_tugas3.csv", ("outputs",))

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60

QUICK_QUERIES = [
    "resep ayam penyet sambal pedas",
    "masakan berkuah santan gurih",
    "camilan manis pisang keju praktis",
    "sambal terasi bawang tahan lama",
    "menu sarapan cepat tanpa ribet",
]

# ==============================================================================
# GAYA ARCHIVAL / EDITORIAL INDEX
# ==============================================================================
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500;1,600&family=Plus+Jakarta+Sans:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');

      :root {
        --bg: #f4f1ea;
        --paper: #faf8f4;
        --ink: #141413;
        --ink-soft: #3a3935;
        --muted: #6f6c63;
        --rule: #d5cfc2;
        --rule-strong: #141413;
        --accent: #b23a24;
      }

      /* Reset chrome bawaan Streamlit */
      #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
      }

      .stApp {
        background: var(--bg);
        color: var(--ink);
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      }

      .block-container {
        max-width: 1020px;
        padding-top: 2.5rem;
        padding-bottom: 4.5rem;
      }

      /* Masthead bergaya jurnal cetak */
      .topbar {
        display: flex;
        justify-content: flex-end;
        align-items: center;
        border-top: 2px solid var(--rule-strong);
        border-bottom: 1px solid var(--rule);
        padding: 0.45rem 0;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 1.8rem;
      }

      .hero {
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(220px, 310px);
        align-items: start;
        gap: 2.2rem;
        margin-bottom: 2rem;
      }

      .hero-title {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-size: clamp(2.9rem, 5.4vw, 4.15rem);
        font-weight: 700;
        line-height: 0.98;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin: 0;
      }

      .hero-title span {
        color: var(--accent);
        font-style: italic;
        font-weight: 600;
        padding-right: 0.08em;
      }

      .hero-desc {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.88rem;
        line-height: 1.6;
        color: var(--ink-soft);
        border-left: 1px solid var(--rule-strong);
        padding-left: 1rem;
        margin: 0.2rem 0 0;
      }

      /* Input teks pencarian */
      div[data-testid="stTextInput"] input {
        background: var(--paper) !important;
        color: #141413 !important;
        -webkit-text-fill-color: #141413 !important;
        border: 1px solid var(--ink) !important;
        border-radius: 0 !important;
        min-height: 46px !important;
        padding: 0.72rem 0.95rem !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.98rem !important;
      }

      div[data-testid="stTextInput"] input:focus {
        border-color: var(--accent) !important;
        box-shadow: none !important;
      }

      /* Selectbox (Metode & Top-K di samping tombol CARI) */
      div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: var(--paper) !important;
        border: 1px solid var(--ink) !important;
        border-radius: 0 !important;
        min-height: 46px !important;
        box-shadow: none !important;
      }

      div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
      div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
      div[data-testid="stSelectbox"] div[data-baseweb="select"] div,
      div[data-testid="stSelectbox"] div[data-baseweb="select"] input {
        color: #141413 !important;
        -webkit-text-fill-color: #141413 !important;
        opacity: 1 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.82rem !important;
        font-weight: 700 !important;
      }

      div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
        fill: #141413 !important;
        color: #141413 !important;
        opacity: 1 !important;
      }

      /* Dropdown menu saat dibuka */
      div[data-baseweb="popover"] ul[role="listbox"],
      div[data-baseweb="popover"] ul[role="listbox"] li {
        background-color: var(--paper) !important;
        color: #141413 !important;
        -webkit-text-fill-color: #141413 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.82rem !important;
      }

      div[data-baseweb="popover"] ul[role="listbox"] li:hover,
      div[data-baseweb="popover"] ul[role="listbox"] li[aria-selected="true"] {
        background-color: var(--bg) !important;
        color: var(--accent) !important;
        -webkit-text-fill-color: var(--accent) !important;
      }

      /* Tombol utama (CARI) */
      .stButton > button[kind="primary"],
      .stButton > button[kind="primary"] * {
        background: var(--ink) !important;
        color: var(--paper) !important;
        -webkit-text-fill-color: var(--paper) !important;
        border-color: var(--ink) !important;
        border-radius: 0 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
      }

      .stButton > button[kind="primary"] {
        border: 1px solid var(--ink) !important;
        min-height: 46px !important;
        padding: 0.72rem 1.2rem !important;
      }

      .stButton > button[kind="primary"]:hover,
      .stButton > button[kind="primary"]:hover * {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        color: var(--paper) !important;
        -webkit-text-fill-color: var(--paper) !important;
      }

      /* Tombol contoh query (secondary) */
      .stButton > button[kind="secondary"] {
        background: transparent !important;
        color: var(--ink-soft) !important;
        -webkit-text-fill-color: var(--ink-soft) !important;
        border: none !important;
        border-bottom: 1px solid var(--rule) !important;
        border-radius: 0 !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding: 0.3rem 0.1rem !important;
      }

      .stButton > button[kind="secondary"]:hover {
        color: var(--accent) !important;
        -webkit-text-fill-color: var(--accent) !important;
        border-bottom-color: var(--accent) !important;
      }

      /* Baris metadata di bawah pencarian */
      .meta-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 1.8rem;
        border-top: 1px solid var(--rule-strong);
        border-bottom: 1px solid var(--rule);
        padding: 0.68rem 0;
        margin: 1.25rem 0 1.4rem;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.73rem;
        color: var(--muted);
      }

      .meta-bar strong {
        color: var(--ink);
        font-weight: 700;
      }

      /* Daftar hasil bergaya index list */
      .entry {
        display: grid;
        grid-template-columns: 58px 1fr 122px;
        gap: 1.2rem;
        padding: 1.25rem 0 0.9rem;
        border-bottom: 1px solid var(--rule);
        align-items: start;
      }

      .entry-rank {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-size: 2.05rem;
        font-weight: 700;
        font-style: italic;
        line-height: 0.95;
        color: var(--muted);
        padding-top: 0.08rem;
      }

      .entry.is-top .entry-rank {
        color: var(--accent);
      }

      .entry-kicker {
        font-family: 'Space Mono', monospace !important;
        font-size: 0.7rem;
        color: var(--muted);
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
      }

      .entry-title {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.18;
        color: var(--ink);
        margin: 0 0 0.45rem;
      }

      .entry-excerpt {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.93rem;
        line-height: 1.65;
        color: var(--ink-soft);
        margin: 0;
      }

      .entry-metric {
        text-align: right;
        padding-top: 0.2rem;
      }

      .metric-label {
        font-family: 'Space Mono', monospace !important;
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
      }

      .metric-val {
        font-family: 'Space Mono', monospace !important;
        font-size: 1rem;
        font-weight: 700;
        color: var(--ink);
        margin-top: 0.15rem;
      }

      .entry.is-top .metric-val {
        color: var(--accent);
      }

      .bar-track {
        width: 100%;
        height: 2px;
        background: var(--rule);
        margin-top: 0.45rem;
      }

      .bar-fill {
        height: 2px;
        background: var(--ink);
      }

      .entry.is-top .bar-fill {
        background: var(--accent);
      }

      /* Tabs minimal */
      button[data-baseweb="tab"] {
        font-family: 'Space Mono', monospace !important;
        font-size: 0.77rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
      }

      /* Expander bersih */
      div[data-testid="stExpander"] {
        border: none !important;
        background: transparent !important;
        margin-top: -0.25rem;
        margin-bottom: 0.6rem;
      }

      div[data-testid="stExpander"] summary {
        font-family: 'Space Mono', monospace !important;
        font-size: 0.73rem !important;
        color: var(--muted) !important;
      }

      .colophon {
        margin-top: 3rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--rule-strong);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.8rem;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.72rem;
        color: var(--muted);
      }

      @media (max-width: 720px) {
        .hero { grid-template-columns: 1fr; gap: 1rem; }
        .hero-desc { border-left: none; border-top: 1px solid var(--rule); padding-left: 0; padding-top: 0.75rem; }
        .entry { grid-template-columns: 44px 1fr; }
        .entry-metric { grid-column: 2; text-align: left; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# LOAD DATASET & INDEKS
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_dataset(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        st.error(
            f"File '{path.name}' tidak ditemukan. "
            "Letakkan di folder 'data/' atau sejajar dengan 'app.py'."
        )
        st.stop()

    df_raw = pd.read_csv(path)
    text_col = next(
        (c for c in ["content", "text", "deskripsi", "resep", "body", "isi"] if c in df_raw.columns),
        None,
    )
    title_col = next(
        (c for c in ["title", "judul", "nama", "name"] if c in df_raw.columns),
        None,
    )
    id_col = next(
        (c for c in ["doc_id", "id", "url"] if c in df_raw.columns),
        None,
    )

    if text_col is None:
        st.error(f"Kolom teks tidak ditemukan. Kolom tersedia: {list(df_raw.columns)}")
        st.stop()

    df = pd.DataFrame({
        "title": df_raw[title_col].fillna("").astype(str) if title_col else [f"Dokumen {i+1}" for i in range(len(df_raw))],
        "content": df_raw[text_col].fillna("").astype(str),
        "source": df_raw[id_col].fillna("").astype(str) if id_col else "",
    })
    df["content"] = df["content"].apply(lambda s: re.sub(r"\s+", " ", s).strip())
    df["title"] = df["title"].apply(lambda s: re.sub(r"\s+", " ", s).strip())
    df = df[df["content"].str.len() > 0].drop_duplicates(subset=["content"]).copy()
    df["doc_id"] = [f"D{i+1}" for i in range(len(df))]
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Menyiapkan indeks leksikal...")
def build_lexical_index(doc_texts: tuple[str, ...]):
    texts = list(doc_texts)
    tfidf_vec = TfidfVectorizer(lowercase=True)
    tfidf_mat = tfidf_vec.fit_transform(texts)

    tokenized = [t.lower().split() for t in texts]
    n_docs = len(tokenized)
    avgdl = sum(len(t) for t in tokenized) / n_docs if n_docs else 0.0
    df_counter = Counter()
    for toks in tokenized:
        for term in set(toks):
            df_counter[term] += 1

    return {
        "tfidf_vec": tfidf_vec,
        "tfidf_mat": tfidf_mat,
        "tokenized": tokenized,
        "n_docs": n_docs,
        "avgdl": avgdl,
        "df_counter": df_counter,
    }


@st.cache_resource(show_spinner="Memuat model embedding...")
def load_embed_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Menyiapkan vektor dokumen...")
def get_doc_embeddings(doc_texts: tuple[str, ...], emb_path_str: str):
    emb_path = Path(emb_path_str)
    if emb_path.exists():
        emb = np.load(emb_path)
        if emb.shape[0] == len(doc_texts):
            return emb
    model = load_embed_model()
    return model.encode(
        list(doc_texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def set_quick_query(q: str) -> None:
    st.session_state.query_text = q


df_docs = load_dataset(str(CSV_PATH))
doc_texts_tuple = tuple(df_docs["content"].tolist())
lex_data = build_lexical_index(doc_texts_tuple)

if "query_text" not in st.session_state:
    st.session_state.query_text = QUICK_QUERIES[0]


# ==============================================================================
# FUNGSI PENCARIAN
# ==============================================================================
def search_tfidf(query: str, top_k: int = 5):
    q_vec = lex_data["tfidf_vec"].transform([query])
    scores = cosine_similarity(q_vec, lex_data["tfidf_mat"]).flatten()
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]


def search_bm25(query: str, top_k: int = 5):
    q_tokens = query.lower().split()
    n_docs = lex_data["n_docs"]
    avgdl = lex_data["avgdl"]
    df_c = lex_data["df_counter"]
    scored = []
    for i, doc_tokens in enumerate(lex_data["tokenized"]):
        score = 0.0
        doc_len = len(doc_tokens)
        tf = Counter(doc_tokens)
        for term in q_tokens:
            term_df = df_c.get(term, 0)
            if term_df == 0:
                continue
            idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
            norm = 1.0 - BM25_B + BM25_B * (doc_len / avgdl) if avgdl > 0 else 1.0
            score += idf * ((tf[term] * (BM25_K1 + 1.0)) / (tf[term] + BM25_K1 * norm))
        scored.append((i, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def search_semantic(query: str, top_k: int = 5):
    model = load_embed_model()
    doc_emb = get_doc_embeddings(doc_texts_tuple, str(EMB_PATH))
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores = np.dot(doc_emb, q_emb[0])
    order = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in order]


def search_hybrid_rrf(query: str, top_k: int = 5):
    all_n = len(df_docs)
    bm25_all = search_bm25(query, all_n)
    sem_all = search_semantic(query, all_n)
    fused = {}
    for ranked in (bm25_all, sem_all):
        for rank, (i, _) in enumerate(ranked, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
    top_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [(i, float(s)) for i, s in top_items]


def render_results(items, metric_label: str):
    max_score = max((s for _, s in items), default=1.0) or 1.0
    for rank, (i, score) in enumerate(items, start=1):
        row = df_docs.iloc[i]
        title = row["title"] or row["doc_id"]
        excerpt = row["content"][:280] + ("..." if len(row["content"]) > 280 else "")
        pct = max(4, min(100, int((score / max_score) * 100))) if max_score > 0 else 4
        top_cls = " is-top" if rank == 1 else ""
        st.markdown(
            f"""
            <div class="entry{top_cls}">
              <div class="entry-rank">{rank:02d}</div>
              <div>
                <div class="entry-kicker">DOC {row["doc_id"]}</div>
                <h3 class="entry-title">{title}</h3>
                <p class="entry-excerpt">{excerpt}</p>
              </div>
              <div class="entry-metric">
                <div class="metric-label">{metric_label}</div>
                <div class="metric-val">{score:.4f}</div>
                <div class="bar-track"><div class="bar-fill" style="width:{pct}%;"></div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Buka teks lengkap · {row['doc_id']}"):
            st.write(row["content"])
            if row["source"]:
                st.caption(f"Sumber: {row['source']}")


# ==============================================================================
# ANTARMUKA PENGGUNA
# ==============================================================================
st.markdown(
    f"""
    <div class="topbar">
      <span>{len(df_docs)} Dokumen Unik</span>
    </div>
    <div class="hero">
      <h1 class="hero-title">Dapur <span>Indeks</span></h1>
      <p class="hero-desc">
        Pencarian resep Nusantara berbasis pencocokan leksikal (TF-IDF, BM25),
        vektor semantik, dan fusi peringkat RRF.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_q, col_m, col_k, col_btn = st.columns([4.4, 2.0, 0.9, 1.3], vertical_alignment="bottom")
with col_q:
    query = st.text_input(
        "Query",
        key="query_text",
        placeholder="Ketik bahan, teknik masak, atau nama hidangan...",
        label_visibility="collapsed",
    )
with col_m:
    method = st.selectbox(
        "Metode",
        ["Semantic Search", "BM25", "Hybrid (RRF)", "TF-IDF/VSM", "Bandingkan Semua"],
        label_visibility="collapsed",
    )
with col_k:
    top_k = st.selectbox("Top-K", [5, 8, 10], index=0, label_visibility="collapsed")
with col_btn:
    submitted = st.button("Cari", type="primary", use_container_width=True)

q_cols = st.columns(len(QUICK_QUERIES))
for idx, (col, sample_q) in enumerate(zip(q_cols, QUICK_QUERIES)):
    short_label = " ".join(sample_q.split()[:2]) + "…"
    col.button(
        short_label,
        key=f"qq_{idx}",
        type="secondary",
        use_container_width=True,
        on_click=set_quick_query,
        args=(sample_q,),
    )

st.markdown(
    f"""
    <div class="meta-bar">
      <span>Model <strong>{MODEL_NAME.split("/")[-1]}</strong></span>
      <span>BM25 <strong>k₁={BM25_K1}, b={BM25_B}</strong></span>
      <span>RRF <strong>k={RRF_K}</strong></span>
      <span>Mode <strong>{method}</strong></span>
    </div>
    """,
    unsafe_allow_html=True,
)

q_clean = query.strip()
if q_clean or submitted:
    if not q_clean:
        st.warning("Masukkan kata kunci atau kalimat pencarian terlebih dahulu.")
    elif method == "Bandingkan Semua":
        t_sem, t_bm25, t_hyb, t_tfidf = st.tabs(["Semantic", "BM25", "Hybrid RRF", "TF-IDF/VSM"])
        with t_sem:
            render_results(search_semantic(q_clean, top_k), "cosine")
        with t_bm25:
            render_results(search_bm25(q_clean, top_k), "bm25")
        with t_hyb:
            render_results(search_hybrid_rrf(q_clean, top_k), "rrf")
        with t_tfidf:
            render_results(search_tfidf(q_clean, top_k), "cosine")
    else:
        cfg = {
            "Semantic Search": (search_semantic, "cosine"),
            "BM25": (search_bm25, "bm25"),
            "Hybrid (RRF)": (search_hybrid_rrf, "rrf"),
            "TF-IDF/VSM": (search_tfidf, "cosine"),
        }
        fn, label = cfg[method]
        render_results(fn(q_clean, top_k), label)

if EVAL_SUMMARY_PATH.exists():
    with st.expander("Ringkasan Evaluasi Offline (10 Query, K = 5)"):
        st.dataframe(pd.read_csv(EVAL_SUMMARY_PATH), hide_index=True, use_container_width=True)

st.markdown(
    """
    <div class="colophon">
      <span>Dapur Indeks — Modern IR Kuliner Indonesia</span>
      <span>Skor dihitung dari statistik istilah &amp; kedekatan vektor, bukan pemahaman manusia.</span>
    </div>
    """,
    unsafe_allow_html=True,
)