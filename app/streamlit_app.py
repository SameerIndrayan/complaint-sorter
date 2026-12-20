"""chat page: paste a complaint, pick tf-idf or the small bert, get the product and issue queue with confidence"""

import os
from pathlib import Path

import streamlit as st

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.issue_model import IssueRouter
from complaint_sorter.predict import route

MODEL_PATH = Path(os.environ.get("COMPLAINT_SORTER_MODEL", "artifacts/baseline.joblib"))  # tests point this at a tiny model
BERT_PATH = Path(os.environ.get("COMPLAINT_SORTER_BERT_MODEL", "artifacts/bert_product"))  # folder written by complaint_sorter.transformer
ISSUE_PATH = Path(os.environ.get("COMPLAINT_SORTER_ISSUE_MODEL", "artifacts/issue_models.joblib"))  # optional, product only without it

TFIDF, BERT = "TF-IDF (linear SVM)", "Small BERT (4 layers)"
MODELS = {
    TFIDF: (MODEL_PATH, "python -m complaint_sorter.run"),
    BERT: (BERT_PATH, "python -m complaint_sorter.transformer"),
}

st.set_page_config(page_title="complaint-sorter", layout="centered")
st.title("complaint-sorter")
st.caption("Paste a consumer finance complaint. The chosen model, trained on CFPB complaints from 2020 to mid 2023, "
           "suggests the product queue and the issue inside it. It is a study tool, not a routing system.")


@st.cache_resource
def load_model(path: str) -> TfidfBaseline:
    return TfidfBaseline.load(path)


@st.cache_resource
def load_bert(path: str):
    from complaint_sorter.transformer import BertClassifier  # torch import is slow, only pay it when bert is picked
    return BertClassifier.load(path)


@st.cache_resource
def load_issue_model(path: str) -> IssueRouter:
    return IssueRouter.load(path)


choice = st.radio("Model", list(MODELS), horizontal=True, key="model_choice")  # tf-idf first so it is the default
path, command = MODELS[choice]
if not path.exists():
    st.error(f"No model at {path}. Run `{command}` first.")
    st.stop()

model = load_model(str(path)) if choice == TFIDF else load_bert(str(path))
issue_model = load_issue_model(str(ISSUE_PATH)) if ISSUE_PATH.exists() else None

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text or result)


def show_result(res: dict) -> None:
    st.markdown(f"**{res['product_name']}** at {res['confidence']:.2f}")
    st.caption(f"Product from {res['model']}")  # history can mix both models so every answer says which one
    st.table([{"product": r["product_name"], "confidence": round(r["confidence"], 3)} for r in res["top"]])
    if res.get("issue"):
        st.markdown(f"Issue: **{res['issue_name']}** at {res['issue_confidence']:.2f} within {res['product_name']}")
        st.table([{"issue": r["issue_name"], "confidence": round(r["confidence"], 3)} for r in res["issue_top"]])
        if res["model"] == BERT:
            st.caption("The issue comes from the TF-IDF issue model of the product BERT picked.")  # there is no bert issue model
    if res["terms"]:
        st.caption("TF-IDF terms that pushed it there: " + ", ".join(res["terms"]))
    elif res["model"] == BERT:
        st.caption("BERT has no per word weights like TF-IDF, so no terms are shown.")


for role, item in st.session_state.history:
    with st.chat_message(role):
        if role == "assistant":  # a plain if, a one line x if y else z is a bare expression and streamlit magic prints its None
            show_result(item)
        else:
            st.write(item)

text = st.chat_input("Paste a complaint")
if text:
    st.session_state.history.append(("user", text))
    with st.chat_message("user"):
        st.write(text)
    with st.chat_message("assistant"):
        try:
            res = route(model, text, issue_model=issue_model)
        except ValueError:
            st.write("There are no words left once the XXXX placeholders and punctuation are left out.")
        else:
            res["model"] = choice  # kept with the answer for the history
            st.session_state.history.append(("assistant", res))
            show_result(res)
