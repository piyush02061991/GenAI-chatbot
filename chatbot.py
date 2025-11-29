import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.community.chat_models import ChatOpenAI

#openAI API key setup
OPENAI_API_KEY="your_openai_api_key_here"

st.header("My First Chatbot")

with st.sidebar:
    st.title("Your Document")
    file = st.file_uploader("Upload a PDF file", type="pdf")

# Extract text
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n"]
    )
    chunks = text_splitter.split_text(text)
    st.write(chunks)
    # Create embeddings
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    # st.write(vector_store)

    #Get user query
    user_question = st.text_input("Ask a question about your document:")
    #Do a similarity search
    if user_question:
        match = vector_store.similarity_search(user_question)
        # st.write(match)

        #Define llm
        llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, temperature=0.2,
                         max_tokens=500,model_name="gpt-3.5-turbo")
        #output result
        chain = load_qa_chain(llm, chain_type="stuff")
        response = chain.run(input_documents=match, question=user_question)
        st.write(response)