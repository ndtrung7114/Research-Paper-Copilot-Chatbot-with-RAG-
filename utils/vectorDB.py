from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from utils.chunking import split_text_by_markdown
import os
from utils.uploadFilePDFtoMD import convert_pdf_to_md

def create_retriever(chunks, embeddings):
    db_dir = "db"
    os.makedirs(db_dir, exist_ok=True)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(os.path.join(db_dir, "faiss_index"))
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    return retriever

def load_retriever(embeddings):
    db_index_path = os.path.join("db", "faiss_index")
    if not os.path.exists(db_index_path):
        raise ValueError("No index found. Upload a PDF first.")
    vector_store = FAISS.load_local(db_index_path, embeddings, allow_dangerous_deserialization=True)
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

if __name__ == "__main__":
    md = convert_pdf_to_md()
    chunks = split_text_by_markdown(md)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    retriever = create_retriever(chunks, embeddings)

    retrieved_dos = retriever.invoke("What is TDA Adapter?")
    print("Retrieved document:")
    for doc in retrieved_dos:

        print(doc.page_content)
        print("="*50)

# vector_store = FAISS.load_local(
#     "db/faiss_index",
#     embeddings,
#     allow_dangerous_deserialization=True
# )
#
# # Inspect text data
# for k, v in list(vector_store.docstore._dict.items())[:3]:
#     print("ID:", k)
#     print("Text:", v.page_content[:1000])
#     print("Metadata:", v.metadata)
#     print("=" * 50)
#
# # Inspect embeddings
# import numpy as np
#
# faiss_index = vector_store.index
# vec = np.zeros((faiss_index.d,), dtype="float32")
# faiss_index.reconstruct(0, vec)
# print("First embedding (15 dims):", vec[:15])
