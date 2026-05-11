# app.py

from dotenv import load_dotenv
import streamlit as st

from langchain_tavily import TavilySearch
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load env variables
load_dotenv()

# Streamlit Config
st.set_page_config(
    page_title="AI News Summarizer",
    page_icon="📰",
    layout="centered"
)

# Title
st.title("📰 AI News Summarizer")
st.markdown("Search any topic and get an AI-generated summary.")

# User Input
user_input = st.text_input(
    "Enter a news topic:",
    placeholder="Example: IPL 2026 latest updates"
)

# Search Button
if st.button("Generate Summary"):

    # Validation
    if not user_input.strip():
        st.warning("Please enter a news topic.")
        st.stop()

    # Loader
    with st.spinner("🔍 Fetching news and generating summary..."):

        try:
            # Search Tool
            search_tool = TavilySearch(max_results=5)

            # Mistral Model
            model = ChatMistralAI(
                model="mistral-small-2506"
            )

            # Output Parser
            parser = StrOutputParser()

            # Prompt
            prompt = ChatPromptTemplate.from_template(
                """
                Summarize the following news into short, clear bullet points.

                News:
                {news}
                """
            )

            # LangChain Pipeline
            chain = prompt | model | parser

            # Fetch News
            news = search_tool.invoke(user_input)

            # Generate Summary
            result = chain.invoke({"news": news})

            # Output
            st.success("✅ Summary Generated!")

            st.subheader("📌 Summary")
            st.markdown(result)

            # Optional raw data
            with st.expander("View Raw News"):
                st.write(news)

        except Exception as e:
            st.error(f"Error: {e}")