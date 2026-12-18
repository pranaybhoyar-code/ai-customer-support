import pandas as pd
import streamlit as st
from predict import analyze

st.set_page_config(page_title="AI Customer Support", page_icon="🎧")
st.title("🎧 AI-Powered Customer Support")

COLORS = {"High": "red", "Medium": "orange", "Low": "green"}

tab1, tab2 = st.tabs(["Single complaint", "Batch upload"])

with tab1:
    text = st.text_area("Describe your complaint", height=150)
    if st.button("Analyze") and text.strip():
        r = analyze(text)
        c1, c2 = st.columns(2)
        c1.metric("Category", r["category"], f"{r['category_confidence']:.0%} confidence")
        c2.metric("Priority", r["priority"], f"{r['priority_confidence']:.0%} confidence")
        st.markdown(f":{COLORS[r['priority']]}[**{r['priority']} priority ticket**]")
        st.subheader("Recommended solutions")
        for s in r["recommended_solutions"]:
            st.success(s)

with tab2:
    file = st.file_uploader("Upload a CSV with a 'text' column", type="csv")
    if file:
        df = pd.read_csv(file)
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            results = df["text"].astype(str).apply(analyze)
            df["category"] = results.apply(lambda x: x["category"])
            df["priority"] = results.apply(lambda x: x["priority"])
            df["top_solution"] = results.apply(lambda x: x["recommended_solutions"][0])
            order = {"High": 0, "Medium": 1, "Low": 2}
            df = df.sort_values("priority", key=lambda s: s.map(order))
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False),
                               "results.csv", "text/csv")