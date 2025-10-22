# --- Imports ---
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# --- Load Environment Variables ---
load_dotenv()

# --- Define File Path ---
STORE_PATH = "faiss_long_term_memory.index"

# --- Initialize Embeddings Model ---
embeddings = OpenAIEmbeddings(
    api_key=os.getenv("OPENAI_API_KEY")
)

# --- Loading or Creating the Memory Store ---
def create_memory_store():
    """
    Loads the existing FAISS vector store from disk if it exists,
    or creates a new one if it doesn't.
    """
    print("\n--- Loading memory store... ---")

    # Check if the vector store file already exists
    if os.path.exists(STORE_PATH):
        print(f"--- Found existing store at: {STORE_PATH} ---\n")
        # Load existing FAISS store from disk
        store = FAISS.load_local(
            STORE_PATH, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        print("--- Store loaded successfully ---")

    else:
        print("--- No store found. Creating new one... ---\n")
        # FAISS requires at least one document to initialize
        dummy_text = "This is the first entry in our memory diary."

        # Create new FAISS store from dummy text
        store = FAISS.from_texts([dummy_text], embeddings)

        # Save the new store to disk for persistence
        store.save_local(STORE_PATH)
        print(f"--- New store created at: {STORE_PATH} ---\n")

    # Create retriever for searching memories
    # I'm setting k=3 here. This tells the retriever to only find the 'top 3' closest memories, which stops the prompt from getting overloaded with old info.
    retriever = store.as_retriever(search_kwargs={"k": 3})

    # Return both store (for adding) and retriever (for searching)
    return store, retriever

# --- Test Block ---
# Only run test code when executing this file directly
if __name__ == "__main__":

    print("\n--- Testing Memory Store ---\n")

    # Test the memory store creation
    store, retriever = create_memory_store()

    # Print objects to verify they were created properly
    print("--- Test Results ---\n")
    print(f"Store object: {store}")
    print(f"Retriever object: {retriever}\n")

    # Verify the file was actually created on disk
    file_exists = os.path.exists(STORE_PATH)
    print(f"Store file exists at '{STORE_PATH}': {file_exists}\n")

    print("--- Test Complete ---\n")
    if file_exists:
        print("--- Success: Store file created/loaded ---\n")
    else:
        print("--- Failure: Store file not created ---\n")