import streamlit as st

st.title("📜 History")

if "history" not in st.session_state:
    st.session_state.history = []

if len(st.session_state.history) == 0:
    st.info("No history yet.")
else:
    for item in st.session_state.history:
        st.write(item)