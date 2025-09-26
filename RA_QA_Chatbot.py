import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI

st.header("RAG based Question Answering Chatbot")
with st.sidebar:
    st.title("Documents")
    file=st.file_uploader("Upload your pdf file here...")

if file is not None:
    #Extracting the text
    text=""
    pdfReader=PdfReader(file)
    for page in pdfReader.pages:
        text+=page.extract_text()
    #st.write(text)

    #Breaking the text into chunks
    text_splitter=RecursiveCharacterTextSplitter(separators=["\n"],chunk_size=1000,chunk_overlap=150,length_function=len)
    chunks=text_splitter.split_text(text)
    #st.write(chunks)

    #Fetching embeddings
    OPENAPI_API_KEY = st.secrets["openai_api_key"]
    embeddings=OpenAIEmbeddings(openai_api_key=OPENAPI_API_KEY)

    #Creating a vector store
    vector_store=FAISS.from_texts(chunks,embeddings)

    #Get user query input
    user_question=st.text_input("Enter your query here")

    #Perform the similarity search on the query
    if user_question:
        match=vector_store.similarity_search(user_question)
        #st.write(match)

        #Fetch the LLM
        llm=ChatOpenAI(openai_api_key=OPENAPI_API_KEY, temperature=0.3, max_tokens=150, model="gpt-3.5-turbo")


        #Output the results
        chain=load_qa_chain(llm,chain_type="stuff")
        response=chain.run(input_documents=match,question=user_question)
        st.write(response)
