# LangChain Long-Term Memory Agent

A terminal-based AI agent that demonstrates persistent long-term memory using LangChain and FAISS vector storage. The agent remembers conversations across sessions and maintains context using semantic similarity search.

## Core Features

- **Persistent Long-Term Memory**: Uses FAISS vector database to store and retrieve conversations across sessions
- **Context-Aware Conversations**: Combines current session history with relevant past memories
- **Simple Terminal Interface**: Clean, user-friendly command-line interface with Rich formatting
- **Memory Inspection**: Built-in `/mem` command to view current session memory
- **Semantic Search**: Finds the most relevant past conversations using vector similarity

## Quick Start

1. **Setup:**

   _Clone the repository:_

   ```bash
   git clone <repository-url>
   cd langchain_memory_agent
   ```

   _Create a virtual environment:_

   ```bash
   python3 -m venv venv
   ```

   _Create a virtual environment:_

   ```bash
   source venv/bin/activate  # or .\venv\Scripts\Activate.ps1 on Windows
   ```

   _Install dependencies:_

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure:**

   _Create `.env` file:_

   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

3. **Run:**
   ```bash
   python main.py
   ```

## Key Learnings

**Critical Bug Fix**: I learned that explicitly saving the vector store to disk after every memory addition is absolutely critical. Without this, new memories only exist in RAM and are lost on quit.

**Design Decisions**:

- k=3 retriever prevents prompt overload while providing enough context
- Simple list for short-term memory gets wiped on restart (intended behavior)
- Prompt engineering makes the agent sound like a natural partner, not a database

## Commands

- Chat normally, or use `/mem` to view session memory
- Type `quit` to exit
