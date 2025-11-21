import streamlit as st
import joblib
import json
import pandas as pd
import re

# -------------------------------------------------------
# Load model + metadata
# -------------------------------------------------------
@st.cache_resource
def load_all():
    model = joblib.load("disease_prediction_model.pkl")
    label_encoder = joblib.load("label_encoder.pkl")

    with open("model_metadata.json", "r") as f:
        metadata = json.load(f)

    # Feature names are already clean (no spaces)
    metadata["feature_names"] = [f.strip() for f in metadata["feature_names"]]

    return model, label_encoder, metadata


model, le, meta = load_all()
symptom_list = meta["feature_names"]


# -------------------------------------------------------
# Utility functions
# -------------------------------------------------------
def normalize(text):
    text = text.lower()
    text = text.replace("_", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Lightweight Levenshtein (no external libraries)
def levenshtein(a, b):
    if a == b: 
        return 0
    if len(a) == 0: 
        return len(b)
    if len(b) == 0: 
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            insert = prev[j] + 1
            delete = curr[j - 1] + 1
            subst = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(insert, delete, subst))
        prev = curr
    return prev[-1]


def similarity(a, b):
    if not a or not b:
        return 0
    dist = levenshtein(a, b)
    return 1 - dist / max(len(a), len(b))


# -------------------------------------------------------
# Build automatic variants & synonyms for symptom matching
# -------------------------------------------------------
variant_map = {}

for sym in symptom_list:
    base = normalize(sym)
    parts = base.split()

    variants = set()
    variants.add(base)
    variants.add(base.replace(" ", ""))

    # sub-phrases
    for i in range(len(parts)):
        for j in range(i + 1, len(parts) + 1):
            variants.add(" ".join(parts[i:j]))

    variant_map[sym] = variants


# Manual synonyms for important symptoms
manual_synonyms = {
    "yellowing_of_eyes": ["yellow eyes", "eyes are yellow", "yellow sclera", "jaundice"],
    "yellowish_skin": ["yellow skin", "skin looks yellow"],
    "yellow_urine": ["dark urine", "yellow urine"],
    "vomiting": ["throwing up", "puking", "vomit"],
    "nausea": ["nauseous", "feeling sick", "sick to stomach"],
    "stomach_pain": ["stomach ache", "tummy ache", "abdominal pain"],
    "abdominal_pain": ["stomach ache", "belly pain", "tummy pain"],
    "diarrhoea": ["loose motions", "watery stool", "diarrhea"],
    "headache": ["head hurts", "migraine", "head pain"],
    "fever": ["high temperature", "hot body", "temperature"],
    "cough": ["coughing"],
    "dizziness": ["lightheaded", "feeling dizzy"],
}

# Merge synonyms
for key, syns in manual_synonyms.items():
    for sym in symptom_list:
        if normalize(sym) == normalize(key):
            for s in syns:
                variant_map[sym].add(normalize(s))


# -------------------------------------------------------
# Symptom Extraction Function
# -------------------------------------------------------
def extract_symptoms(message):
    text = normalize(message)
    detected = {sym: 0 for sym in symptom_list}
    words = text.split()

    for sym, variants in variant_map.items():

        # 1. Exact phrase match
        for v in variants:
            if re.search(r"\b" + re.escape(v) + r"\b", text):
                detected[sym] = 1
                break

        if detected[sym] == 1:
            continue

        # 2. Fuzzy single/multi-word matching
        for v in variants:
            v_words = v.split()

            # single word
            if len(v_words) == 1:
                for w in words:
                    if similarity(w, v) > 0.8:
                        detected[sym] = 1
                        break

            # multi-word
            else:
                for i in range(len(words) - len(v_words) + 1):
                    window = " ".join(words[i:i+len(v_words)])
                    if similarity(window, v) > 0.75:
                        detected[sym] = 1
                        break

            if detected[sym] == 1:
                break

    # Heuristic: Jaundice detection
    if ("yellow" in text) and ("eye" in text or "eyes" in text):
        for sym in symptom_list:
            if "yellow" in normalize(sym) or "jaundice" in normalize(sym):
                detected[sym] = 1

    return detected


# -------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------
st.set_page_config(page_title="Disease Prediction Chatbot")

st.title("💬 Disease Prediction Chatbot")
st.write("Tell your symptoms in simple English and get a predicted disease.")

if "chat" not in st.session_state:
    st.session_state.chat = []


user_msg = st.text_input("You:", placeholder="Example: I have yellow eyes and vomiting")

if user_msg:
    st.session_state.chat.append(("user", user_msg))

    feats = extract_symptoms(user_msg)

    # IMPORTANT: match exact feature order
    df_input = pd.DataFrame([[feats[s] for s in symptom_list]], columns=symptom_list)

    try:
        pred = model.predict(df_input)[0]
        disease = le.inverse_transform([pred])[0]
        reply = f"🤖 Based on your symptoms, you may have *{disease}*."
    except Exception as e:
        reply = f"❌ Error: {e}"

    st.session_state.chat.append(("bot", reply))


# Render chat
for sender, msg in st.session_state.chat:
    if sender == "user":
        st.markdown(f"🧍 *You:* {msg}")
    else:
        st.markdown(f"🤖 *Bot:* {msg}")


# Debug detected symptoms (optional)
with st.expander("🔍 Debug: Detected Symptoms"):
    if user_msg:
        st.write(extract_symptoms(user_msg))
