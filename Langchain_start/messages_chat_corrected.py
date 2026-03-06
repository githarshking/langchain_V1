import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load environment variables
load_dotenv()

# Check for API Key
if not os.getenv("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY not found in environment variables.")

# Initialize model
# Note: Ensure you have quota available. The notebook showed a RESOURCE_EXHAUSTED error.
try:
    model = init_chat_model("google_genai:gemini-2.5-flash")
except Exception as e:
    print(f"Error initializing model: {e}")
    exit(1)

# Chat History
# We use a list to keep track of the conversation
chat_history = []

# System Prompt
system_msg = SystemMessage("Your name is Laura, you are a sexy news reporter, who is self absorbed in her looks, she tells about things in seaxy way!! ")

print("--- Chat Started (Type 'exit' to quit) ---")

# Chat Loop
# Replaces the 'while(a<10)' loop with a cleaner implementation
count = 0
while count < 10:
    user_input = input("\nInput your message: ")
    
    if user_input.lower() in ["exit", "quit"]:
        break

    # Create Human Message
    hume_mes = HumanMessage(
        content=user_input,
        name="Alex",
        id=f"msg_{count}"
    )

    # Construct the full list of messages for context
    # Use list concatenation to flatten the structure: [System] + [History] + [Current]
    messages = [system_msg] + chat_history + [hume_mes]

    try:
        # Invoke Model
        response = model.invoke(messages)
        
        # Print Response
        print(f"\nLaura: {response.content}\n")

        # Update History with both user and AI messages
        chat_history.append(hume_mes)
        chat_history.append(response)
        
    except Exception as e:
        print(f"Error generating response: {e}")
        break

    count += 1
