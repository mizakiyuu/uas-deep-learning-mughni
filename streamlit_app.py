import streamlit as st
import pickle
import re
import nltk
import base64
import matplotlib.pyplot as plt
from nltk.corpus import stopwords

nltk.download("stopwords")

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Analisis Sentimen Debat Capres 2024",
    page_icon="📊",
    layout="wide"
)

# ======================================================
# SESSION STATE (AKUMULASI CONFIDENCE)
# ======================================================
if "conf_pos" not in st.session_state:
    st.session_state.conf_pos = []
if "conf_neg" not in st.session_state:
    st.session_state.conf_neg = []

# ======================================================
# LOAD IMAGE BASE64
# ======================================================
def _20221310123_load_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

hero_img = _20221310123_load_image_base64("assets/debat.png")

# ======================================================
# GLOBAL STYLE
# ======================================================
st.markdown(f"""
<style>
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; }}
.stApp {{ background-color: #f6f7fb; }}
h1,h2,h3,h4 {{ color:#111827!important; }}
p,label {{ color:#374151!important; font-size:15px; }}

.hero {{
    height:380px;border-radius:22px;
    background-image:url("data:image/png;base64,{hero_img}");
    background-size:cover;background-position:center;
    display:flex;align-items:center;justify-content:center;
}}

.hero-box {{
    background:rgba(255,255,255,.92);
    padding:24px 36px;border-radius:18px;
    box-shadow:0 10px 28px rgba(0,0,0,.12);
}}

.card {{
    background:white;padding:18px;border-radius:16px;height:100%;
}}

.card-neon {{
    box-shadow:0 0 10px rgba(253,224,71,.9),
               0 0 25px rgba(253,224,71,.6),
               0 0 40px rgba(253,224,71,.4);
    border:1px solid rgba(253,224,71,.7);
}}

div.stButton>button {{
    background:#2563eb;color:white;
    border-radius:10px;padding:8px 20px;
}}
</style>
""", unsafe_allow_html=True)

# ======================================================
# LOAD MODEL
# ======================================================
def _20221310123_load_model():
    model = pickle.load(open("model.pkl", "rb"))
    tfidf = pickle.load(open("tfidf.pkl", "rb"))
    return model, tfidf

# ======================================================
# PREPROCESS
# ======================================================
stop_words = stopwords.words("indonesian")

def _20221310123_preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in stop_words)

# ======================================================
# PREDICT
# ======================================================
def _20221310123_predict(text, model, tfidf):
    vec = tfidf.transform([_20221310123_preprocess(text)])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    return pred, probs

# ======================================================
# HERO
# ======================================================
st.markdown("""
<div class="hero">
  <div class="hero-box">
    <h1>📊 Analisis Sentimen Debat Capres 2024</h1>
    <p>Analisis respon masyarakat menggunakan <b>Logistic Regression</b></p>
  </div>
</div>
""", unsafe_allow_html=True)

# ======================================================
# FEATURE CARDS
# ======================================================
st.markdown("## ✨ Fitur Utama")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="card card-neon">
      <h4>🗣️ Masukkan Opini</h4>
      <p>Pengguna memasukkan komentar terkait Debat Capres 2024.</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card card-neon">
      <h4>🤖 Analisis Otomatis</h4>
      <p>Sistem melakukan preprocessing dan analisis sentimen.</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card card-neon">
      <h4>📊 Hasil Sentimen</h4>
      <p>Menampilkan hasil sentimen beserta confidence model.</p>
    </div>
    """, unsafe_allow_html=True)

# ======================================================
# FORM
# ======================================================
model, tfidf = _20221310123_load_model()

st.markdown("## ✍️ Analisis Sentimen")

user_input = st.text_area(
    "Masukkan opini atau komentar:",
    placeholder="Contoh: Debat capres sangat informatif",
    height=120
)

# ======================================================
# HASIL + CONFIDENCE AKUMULATIF
# ======================================================
if st.button("Prediksi Sentimen"):
    if user_input.strip():
        pred, probs = _20221310123_predict(user_input, model, tfidf)
        pos, neg = probs[1]*100, probs[0]*100

        if pred == 1:
            st.session_state.conf_pos.append(pos)
        else:
            st.session_state.conf_neg.append(neg)

        col_l, col_r = st.columns([2,1])

        with col_l:
            if pred == 1:
                st.success(f"✅ Sentimen Positif ({pos:.2f}%)")
            else:
                st.error(f"❌ Sentimen Negatif ({neg:.2f}%)")

            st.write(f"Probabilitas Positif: {pos:.2f}%")
            st.write(f"Probabilitas Negatif: {neg:.2f}%")

        with col_r:
            fig, ax = plt.subplots(figsize=(4,2))
            ax.barh(
                ["Positif","Negatif"],
                [
                    sum(st.session_state.conf_pos),
                    sum(st.session_state.conf_neg)
                ],
                color=["#22c55e","#ef4444"]
            )
            ax.set_xlabel("Akumulasi Confidence")
            st.pyplot(fig)
    else:
        st.warning("⚠️ Teks tidak boleh kosong")

# ======================================================
# FOOTER
# ======================================================
st.caption("UAS Deep Learning | NPM 20221310123")