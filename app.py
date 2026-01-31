import streamlit as st
import os
from rag_pipeline import RAGPipeline
import time

st.set_page_config(page_title="RAG Document QA", layout="wide")

@st.cache_resource
def load_rag_pipeline():
    pipeline = RAGPipeline()

    if os.path.exists("index/index.faiss"):
        pipeline.load_index()
        st.success("✅ Loaded existing index")
        pipeline.build_qa_chain()
    else: 
        st.warning("⚠️ No index found. Upload PDFs to create one.") 

    return pipeline

def main():
   st.title("🔍 RAG-Powered Document QA Chatbot")
   st.markdown("Upload PDFs and ask questions about their content!")

   st.sidebar.header("📁 Document Management")
   uploaded_files = st.sidebar.file_uploader(
       "Choose PDF files", type="pdf", accept_multiple_files=True
   )

   pipeline = load_rag_pipeline()

   tab1, tab2 = st.tabs(["💬 Chat", "📊 Index Management"])

   with tab1:
       if "messages" not in st.session_state:
           st.session_state.messages = []

       for message in st.session_state.messages:
           with st.chat_message(message["role"]):
              st.markdown(message["content"])

       if prompt := st.chat_input("Ask a question about your documents..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)      

            with st.chat_message("assistant"):
              with st.spinner("Searching documents..."):   
                start_time = time.time()
                result = pipeline.query(prompt)
                response_time =  time.time() - start_time     
     
              st.markdown(result["answer"])
              st.caption(f"⏱️ Response time: {response_time:.2f}s")

              if result["Sources"]:
                  with st.expander("📚 Sources"):
                      for i, source in enumerate(result["sources"], 1):
                          st.write(f"**Doc {i}:** {source.get('source', 'Unknown')}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"]
            })  

   with tab2:
       if uploaded_files:
           if st.button("🔄 Create New Index"):
               with st.spinner("Processing PDFs..."):
                   os.makedirs("data", exist_ok=True)
                   pdf_paths = []
                   for i, uploaded_file in enumerate(uploaded_files):
                       path =  f"data/doc_{i}.pdf"
                       with open(path, "wb") as f:
                           f.write(uploaded_file.getvalue())
                       pdf_paths.append(path)

                   docs = pipeline.load_documents(pdf_paths)
                   pipeline.create_index(docs)
                   pipeline.build_qa_chain()
                   st.success("✅ New index created!")      
                   st.rerun()             


if __name__ == "__main__":
   main()