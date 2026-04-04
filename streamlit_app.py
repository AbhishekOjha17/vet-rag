"""
Streamlit UI for diagnostic assistant with follow-up question tree.
"""

import streamlit as st
from orchestrator import DiagnosticOrchestrator

st.set_page_config(page_title="Vetifi - Veterinary Diagnostic Assistant", layout="wide")
st.title("🐾 Vetifi Diagnostic Assistant")
st.markdown("Powered by Merck Manual (Circulatory System) + Graph RAG")

# Initialize orchestrator (cached)
@st.cache_resource
def get_orchestrator():
    return DiagnosticOrchestrator("config.yaml")

orchestrator = get_orchestrator()

# Session state to track conversation
if "stage" not in st.session_state:
    st.session_state.stage = "query"  # query, followup, diagnosis
    st.session_state.query = ""
    st.session_state.followup_questions = None
    st.session_state.answers = {}

# Input query
if st.session_state.stage == "query":
    query = st.text_area("Describe the symptoms or condition:", height=150)
    if st.button("Start Diagnosis"):
        if query.strip():
            st.session_state.query = query
            with st.spinner("Searching medical knowledge..."):
                result = orchestrator.process_query(query)
                if "followup" in result:
                    st.session_state.followup_questions = result["followup"]["questions"]
                    st.session_state.stage = "followup"
                    st.rerun()
                else:
                    st.error(result.get("error", "No response from system"))
        else:
            st.warning("Please enter a query.")

# Follow-up questions
elif st.session_state.stage == "followup":
    st.subheader("Additional Information Needed")
    st.write("Please answer the following questions to help narrow down the diagnosis.")
    answers = {}
    for q in st.session_state.followup_questions:
        qid = q["id"]
        qtype = q["type"]
        qtext = q["text"]
        if qtype == "mcq":
            answers[qid] = st.radio(qtext, q["options"], key=qid)
        elif qtype == "range":
            val = st.slider(qtext, min_value=q.get("min", 0), max_value=q.get("max", 100), key=qid)
            answers[qid] = val
        elif qtype == "boolean":
            answers[qid] = st.radio(qtext, ["Yes", "No"], key=qid) == "Yes"
        else:  # text
            answers[qid] = st.text_input(qtext, key=qid)
    if st.button("Submit & Get Diagnosis"):
        st.session_state.answers = answers
        with st.spinner("Analyzing with AI..."):
            result = orchestrator.process_query(st.session_state.query, answers)
            if "diagnosis" in result:
                st.session_state.diagnosis = result["diagnosis"]
                st.session_state.used_chunks = result["used_chunks"]
                st.session_state.stage = "diagnosis"
                st.rerun()
            else:
                st.error("Diagnosis failed.")

# Show diagnosis
elif st.session_state.stage == "diagnosis":
    st.subheader("🩺 Diagnosis & Recommendations")
    st.markdown(st.session_state.diagnosis)
    with st.expander("View supporting evidence (retrieved chunks)"):
        for i, chunk in enumerate(st.session_state.used_chunks[:10]):
            st.markdown(f"**{i+1}. {chunk['source']} (score: {chunk['score']:.3f})**")
            st.write(chunk['text'][:500])
            st.divider()
    if st.button("New Query"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()