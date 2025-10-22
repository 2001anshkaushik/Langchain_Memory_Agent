# --- Imports ---
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# --- Import Custom Modules ---
from memory_store import create_memory_store, STORE_PATH

# --- Load Environment Variables ---
load_dotenv()

# --- Initialize LLM ---
llm = ChatOpenAI(
    model_name="mistralai/mistral-nemo",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7
)

# --- Define the Agent Blueprint ---
class Agent:
    def __init__(self, llm):
        """
        Initialize the agent with LLM and memory systems.
        """
        print("\n--- Building new agent... ---")
        
        # Store the LLM for generating responses
        self.llm = llm
        
        # Load the long-term memory store from disk
        self.long_term_store, self.retriever = create_memory_store()
        print("--- Long-term memory loaded ---")

        # I'm using a simple Python list for the short-term 'sticky note' memory. It's simple, effective, and correctly gets wiped on restart, which is the behavior I wanted.
        self.short_term_memory = []
        print("--- Short-term memory initialized ---")

        # This is my master prompt. I'm specifically engineering it to sound like a natural partner by telling the AI *not* to mention its 'memory' or 'database', which sounds robotic.
        self.prompt_template = PromptTemplate(
            input_variables=["history", "retrieved_memories", "user_input"],
            template="""
You are a friendly and natural conversational partner.
You have a perfect memory of past conversations.

**YOUR GOAL:**
- Use the "RELEVANT MEMORIES" and "CURRENT CHAT HISTORY" to provide a context-aware and natural-sounding response.
- **IMPORTANT:** Do NOT explicitly mention your "memory," "database," or "long-term storage." Just use the information naturally, as if you're a friend who just happens to remember things.
- If the "RELEVANT MEMORIES" are empty or do not contain the answer to the user's question, you MUST say "I don't remember" or "You haven't told me that yet." Do not make up information.

**EXAMPLE:**
- Human asks: "What is my access code?"
- BAD (what you *won't* do): "I have retrieved 'Eagle-7-Alpha' from my long-term memory. The code is 'Eagle-7-Alpha'."
- GOOD (what you *will* do): "It's 'Eagle-7-Alpha'."

Here is the information you need:
---
RELEVANT MEMORIES (from the past):
{retrieved_memories}
---
CURRENT CHAT HISTORY (this session):
{history}
---
Human's new message:
{user_input}

Your friendly and natural response:"""
        )
        print("--- Prompt template created ---")

    def run(self, user_input):
        """
        Process user input and generate a response using memory and LLM.
        """
        
        # Search the vector store for the 3 most semantically similar memories
        retrieved_docs = self.retriever.invoke(user_input)
        retrieved_memories = "\n".join([doc.page_content for doc in retrieved_docs])
        
        # Get current conversation history from this session
        history_string = "\n".join(self.short_term_memory)

        # Combine all context into the prompt template
        formatted_prompt = self.prompt_template.format(
            history=history_string,
            retrieved_memories=retrieved_memories,
            user_input=user_input
        )
        
        # Generate response using the LLM
        response = self.llm.invoke(formatted_prompt)
        agent_response = response.content
        
        # Save this conversation to both short-term and long-term memory
        
        # Create formatted string to store this exchange
        memory_to_save = f"Human: {user_input}\nAgent: {agent_response}"
        
        # Add to current session's memory
        self.short_term_memory.append(memory_to_save)
        
        # Add to long-term memory store
        self.long_term_store.add_texts([memory_to_save])
        
        # I learnt this is the most critical step! I have to *explicitly* save the diary back to disk every time a new memory is added. 
        # If I don't, the new memory is only in RAM and is permanently lost when the program quits.
        self.long_term_store.save_local(STORE_PATH)
        
        return agent_response
    
    def inspect_memory(self):
        """
        Helper function for the /mem command.
        Shows current session's short-term memory.
        """
        # Join all conversation strings from this session
        history_string = "\n".join(self.short_term_memory)
 
        if not history_string:
            return "No short-term memory for this session yet."
        
        return f"--- SHORT-TERM MEMORY ---\n{history_string}"
    
# --- Test Block ---
# Only run test code when executing this file directly
if __name__ == "__main__":
    
    print("\n--- Testing Agent ---\n")

    # Create an instance of the Agent with the LLM
    try:
        my_agent = Agent(llm=llm)
        print("--- Agent built successfully ---\n")
        
        # Test basic conversation
        print("--- Testing with 'Hello!' ---\n")
        response_1 = my_agent.run("Hello!")
        print(f"Agent Response 1: {response_1}\n")

        # Test memory storage
        print("--- Testing memory with 'My name is Bob.' ---\n")
        response_2 = my_agent.run("My name is Bob.")
        print(f"Agent Response 2: {response_2}\n")
        
        # Test memory retrieval
        print("--- Testing memory retrieval with 'What is my name?' ---\n")
        response_3 = my_agent.run("What is my name?")
        print(f"Agent Response 3: {response_3}\n")
        
        # Test the memory inspection function
        print("--- Inspecting short-term memory ---\n")
        short_mem = my_agent.inspect_memory()
        print(short_mem)

        print("\n--- Test Complete ---\n")
        
    except Exception as e:
        print(f"\n--- Test Failed ---\n")
        print(f"Error: {e}\n")
        import traceback
        traceback.print_exc()