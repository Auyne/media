import importlib.util
import sys
import streamlit as st

st.title("環境切り分け")
st.write("Python:", sys.version)
st.write("torch installed:", importlib.util.find_spec("torch") is not None)
