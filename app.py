"""Module reaposible for chatbot layout"""

import os
import tempfile

import streamlit as st
from decouple import config
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ["OPENAI_API_KEY"] = config("API_KEY")
PERSIST_DIRECTORY = "db"


def process_pdf(file):
    """
    Process a PDF file into chunks of text.

    :param file: The PDF file to be processed
    :return: A list of strings, where each string is a chunk of text from the PDF file
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file.read())
        temp_file_path = temp_file.name

    loader = PyPDFLoader(temp_file_path)
    docs = loader.load()

    os.remove(temp_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400,
    )
    docs_chunks = text_splitter.split_documents(documents=docs)

    return docs_chunks


def load_existing_vector_store():
    """
    Load an existing vector store from a persisted directory.

    The vector store is loaded from the directory specified by PERSIST_DIRECTORY.
    If the directory does not exist, None is returned.

    :return: A Chroma vector store loaded from the persisted directory,
    or None if the directory does not exist.
    """
    if os.path.exists(os.path.join(PERSIST_DIRECTORY)):
        existing_vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=OpenAIEmbeddings(),
        )
        return existing_vector_store

    return None


def add_to_vector_store(
    chunks_to_add,
    current_vector_store=None,
):
    """
    Add the given chunks to a Chroma vector store.

    If a vector store is not provided,
    a new one is created using the default persist directory
    and the OpenAIEmbeddings embedding function.

    :param chunks: The chunks to add to the vector store
    :param vector_store: The vector store to add the chunks to, or None to create a new one
    """
    if current_vector_store:
        current_vector_store.add_documents(chunks_to_add)
        return current_vector_store

    current_vector_store = Chroma.from_documents(
        documents=chunks_to_add,
        embedding=OpenAIEmbeddings(),
        persist_directory=PERSIST_DIRECTORY,
    )

    return current_vector_store


def ask_question(
    model,
    query,
    inner_vector_store,
):
    """
    Ask a question to the model using the given context.

    :param model: The model to use for asking the question
    :param query: The question to ask
    :param inner_vector_store: The vector store to use for retrieving context
    :return: The response to the question
    """

    llm = ChatOpenAI(model=model)
    retriever = inner_vector_store.as_retriever()

    system_prompt = """'
    Use o contexto para responder as perguntas.
    Se não encontrar uma resposta no contexto,
    explique que não há informações disponíveis.
    Responda em formato de markdown e com visualizações
    elaboradas e interativas.
    Contexto: {context}
    """
    messages = [("system", system_prompt)]
    for session_message in st.session_state.messages:
        messages.append((session_message.get("role"), session_message.get("content")))
    messages.append(("human", "{input}"))

    prompt = ChatPromptTemplate.from_messages(messages)

    question_answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt,
    )
    chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=question_answer_chain,
    )

    answer = chain.invoke({"input": query})

    return answer.get("answer")


vector_store = load_existing_vector_store()


st.set_page_config(page_title="Chat bot", page_icon="📄")
st.header("⚙️ Chat with your docs (RAG)")

with st.sidebar:
    st.header("Upload Files")
    uploded_files = st.file_uploader(
        label="upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploded_files:
        with st.spinner("Processing files..."):
            all_chunks = []
            for uploded_file in uploded_files:
                chunks = process_pdf(file=uploded_file)
                all_chunks.extend(chunks)

            vector_store = add_to_vector_store(
                chunks_to_add=all_chunks,
                current_vector_store=vector_store,
            )

    model_options = [
        "gpt-3.5-turbo",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-4o-mini",
        "gpt-4o",
    ]
    selected_model = st.sidebar.selectbox(
        label="Select the LLm model",
        options=model_options,
    )

if "messages" not in st.session_state:
    st.session_state["messages"] = []

question = st.chat_input("How can I help you?")

if vector_store and question:
    for message in st.session_state.messages:
        st.chat_message(message.get("role")).write(message.get("content"))

    st.chat_message("user").write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Searching answer..."):
        response = ask_question(
            model=selected_model,
            query=question,
            inner_vector_store=vector_store,
        )

        st.chat_message("ai").write(response)
        st.session_state.messages.append({"role": "ai", "content": response})
