import json
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate,HumanMessagePromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain_community.retrievers import BM25Retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.retrievers import EnsembleRetriever
import logging



load_dotenv()
logging.basicConfig(level=logging.INFO)

class RAGPipeline:
    def __init__(self,index_path="index",persist=True):
        self.index_path = index_path
        self.persist = persist
        self.embeddings = HuggingFaceEmbeddings(
            model_name = "BAAI/bge-m3"
        )
        self.llm = self._init_llm()
        self.qa_chain = None
        self.vectorstore = None

    def _init_llm(self):
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        model_id = "microsoft/DialoGPT-medium"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=256)
        return HuggingFacePipeline(pipeline=pipe)

    def load_documents(self, pdf_paths):
        docs = []
        for pdf_path in pdf_paths:
            loader = PyPDFLoader(pdf_path)
            docs.extend(loader.load())

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 500,
            chunk_overlap = 50,
            length_function = len,
            separators=["\n\n", "\n", " ", ""]
        )  
        return text_splitter.split_documents(docs)

    def create_index(self, documents):
        self.vectorstore = FAISS.from_documents(
            documents, self.embeddings  
        ) 
        if self.persist:
            self.vectorstore.save_local(self.index_path)
        logging.info(f"Index created with {len(documents)} chunks")

    def load_index(self):
        self.vectorstore = FAISS.load_local(
            self.index_path, self.embeddings, allow_dangerous_deserialization=True
        )        

    def build_qa_chain(self):
        prompt_template_text =  """Use the following context to answer the question. 
                              If you don't know the answer, say so. Keep answer concise.
                              Context: {context}
                              Question: {question}
                              Answer:"""
  
        PROMPT = ChatPromptTemplate.from_messages([
            HumanMessagePromptTemplate.from_template(prompt_template_text)
            ]
       )
        
        # BM25 keyword retriever
        bm25_retriever = BM25Retriever.from_documents(
            list(self.vectorstore.docstore._dict.values())
        )
        bm25_retriever.k = 5

         # FAISS semantic retriever
        faiss_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})

         # Hybrid: 30% BM25 + 70% FAISS (tune weights)
        self.hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.3, 0.7]
       )
        

        self.qa_chain = (
            {"context":self.hybrid_retriever, "question":RunnablePassthrough()} 
            | PROMPT.to_runnable()
            | self.llm
            | StrOutputParser()
        ) 

    def  query(self, question):
        if not self.qa_chain:
            raise ValueError("Build QA chain first")
        answer = self.qa_chain.invoke(question)
        try:
            sources = self.hybrid_retriever._get_relevant_documents(question)
        except  AttributeError:
            try:
                sources = self.hybrid_retriever._get_relevant_documents(question)
            except  AttributeError:    
                sources = self.hybrid_retriever.invoke(question)

        return {
            "answer": answer,
            "sources": [doc.metadata for doc in sources]
        } 
    
