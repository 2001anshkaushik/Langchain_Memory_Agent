# --- Imports ---
from agent import Agent
from rich.console import Console
from agent import Agent, llm

# --- Main Chat Loop ---
if __name__ == "__main__":

    # Initialize console for pretty terminal output
    console = Console()

    console.print("\n--- Starting a new Chat Session ---")

    # Create agent instance, which loads all memory systems
    my_agent = Agent(llm=llm)

    console.print("\nAgent is ready for interaction. Type 'quit' to exit.\n")

    # Start the main conversation loop
    while True:
        # Get input from the user
        user_input = console.input("[bold]You: [/bold]")

        # Check for exit commands
        if user_input.lower() in ["exit", "quit"]:
            console.print("--- Exiting chat. Goodbye! ---\n")
            break

        # Handle the memory inspection command
        if user_input.startswith("/mem"): 
            console.print(my_agent.inspect_memory()) 
            continue

        # Get the agent's response using the run method
        response = my_agent.run(user_input) 

        # Display the agent's response
        console.print(f"[cyan]Agent: [/cyan]{response}\n") 