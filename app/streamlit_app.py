"""chat page: paste a complaint, get the product queue with confidence"""

import os
from pathlib import Path

import streamlit as st

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.predict import route

MODEL_PATH = Path(os.environ.get("COMPLAINT_SORTER_MODEL", "artifacts/baseline.joblib"))  # tests point this at a tiny model

st.set_page_config(page_title="complaint-sorter", layout="centered")
st.title("complaint-sorter")
st.caption("Paste a consumer finance complaint. The TF-IDF baseline, trained on CFPB complaints from 2020 to mid 2023, "
           "suggests the product queue. It is a study tool, not a routing system.")


@st.cache_resource
def load_model(path: str) -> TfidfBaseline:
    return TfidfBaseline.load(path)


if not MODEL_PATH.exists():
    st.error(f"No model at {MODEL_PATH}. Run `python -m complaint_sorter.run` first.")
    st.stop()

model = load_model(str(MODEL_PATH))

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text or result)


def show_result(res: dict) -> None:
    st.markdown(f"**{res['product_name']}** at {res['confidence']:.2f}")
    st.table([{"product": r["product_name"], "confidence": round(r["confidence"], 3)} for r in res["top"]])
    if res["terms"]:
        st.caption("TF-IDF terms that pushed it there: " + ", ".join(res["terms"]))


for role, item in st.session_state.history:
    with st.chat_message(role):
        show_result(item) if role == "assistant" else st.write(item)

text = st.chat_input("Paste a complaint")
if text:
    st.session_state.history.append(("user", text))
    with st.chat_message("user"):
        st.write(text)
    with st.chat_message("assistant"):
        try:
            res = route(model, text)
        except ValueError:
            st.write("There are no words left once the XXXX placeholders are removed.")
        else:
            st.session_state.history.append(("assistant", res))
            show_result(res)
