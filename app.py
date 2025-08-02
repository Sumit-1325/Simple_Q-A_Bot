import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load environment variables (optional, good for local development)
load_dotenv()

# Set up LangChain tracing (optional)
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot"

## Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Respond to the user's query."),
        ("user", "Question: {question}"), # Use 'question' to match the invoke key
    ]
)

# Function to generate the response
def generate_response(question, api_key, model_name, temperature):
    """Generates a response using the selected Gemini model."""
    # Initialize the specific model the user selected
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key, # Use google_api_key parameter
        temperature=temperature
    )
    
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    
    # Invoke the chain
    response = chain.invoke({"question": question})
    return response

# --- Streamlit App ---

st.set_page_config(page_title="Q&A Chatbot", layout="wide")
st.title("🤖 Gemini Q&A Chatbot")

# Sidebar for API Key and Model Selection
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("Enter your Gemini API Key", type="password", key="api_key_input")
    
    # Model selection with user-friendly names
    selected_model = st.selectbox(
        "Select LLM Model",
        [
            "gemini-2.5-flash", # Fast and cost-effective
            "gemini-2.5-pro",  # Advanced multimodal model
            "gemini-pro"              # Classic Pro model
        ],
        key="model_selector"
    )
    
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.1, key="temp_slider")

# Main app interface
user_question = st.text_input("Ask me anything:", key="user_question_input")

if st.button("Get Answer", key="get_answer_button"):
    if not api_key:
        st.warning("Please enter your Gemini API Key in the sidebar.")
    elif not user_question:
        st.warning("Please enter a question.")
    else:
        with st.spinner(f"Asking {selected_model}..."):
            try:
                response = generate_response(user_question, api_key, selected_model, temperature)
                st.success("Answer:")
                st.write(response)
            except Exception as e:
                st.error(f"An error occurred: {e}")