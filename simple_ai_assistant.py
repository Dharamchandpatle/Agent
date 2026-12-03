from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION_MAP
import os
import json

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

while True:
    user_input = input("Dharam: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,  # Added missing comma
        tools=TOOLS
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        messages.append(msg)
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments or "{}")
            
            # Fixed .get() syntax
            fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)
            result = fn(**func_args) if fn else f"Error: Tool '{func_name}' not found."
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,  # Changed 'tool_id' to 'tool_call_id'
                "content": str(result),
            })

        # 2nd call to LLM API
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages
        )
        msg = response.choices[0].message

    messages.append({
        "role": "assistant",
        "content": msg.content
    })
    print("Assistant: " + (msg.content or ""))
