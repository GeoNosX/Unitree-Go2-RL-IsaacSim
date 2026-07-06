import os
import time
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

CMD_FILE = "/workspace/IsaacLab/cmd_vel.txt"

with open(CMD_FILE, "w") as f:
    f.write("0.0,0.0,0.0")

# THE FIX: Single-String Bypass. No JSON, no Pydantic. Just raw, comma-separated text.
@tool
def command_velocity(command_string: str) -> str:
    """
    Commands the robot to move. 
    You MUST provide exactly ONE string containing FOUR comma-separated numbers.
    Format: "forward_speed, side_speed, turn_speed, duration"
    Example: "0.5, 0.0, 0.0, 5.0"
    """
    try:
        # Slice the string up into 4 float variables manually
        parts = [float(x.strip()) for x in command_string.split(',')]
        if len(parts) != 4:
            return "Error: You must provide exactly 4 numbers."
        vx, vy, yaw, duration = parts[0], parts[1], parts[2], parts[3]
    except Exception as e:
        return "Error: Invalid format. You must use 'vx, vy, yaw, duration'."
    
    print(f"\n🚀 [TRANSMITTING] Speed: {vx} m/s | Turn: {yaw} rad/s | Time: {duration}s")
    
    with open(CMD_FILE, "w") as f:
        f.write(f"{vx},{vy},{yaw}")
        
    time.sleep(duration)
    
    print("🛑 [STOPPING] Sending stop command.")
    with open(CMD_FILE, "w") as f:
        f.write("0.0,0.0,0.0")
        
    return f"Successfully moved at {vx}m/s for {duration} seconds."

def main():
    print("🧠 Booting up the 'Single-String Bypass' Llama-3.1-70B Cortex...")
    
    llm = ChatOpenAI(
        model="meta/llama-3.1-70b-instruct", 
        api_key=os.getenv("NVIDIA_API_KEY"),
        base_url="https://integrate.api.nvidia.com/v1",
        temperature=0
    )
    
    tools = [command_velocity]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are the commander of a Unitree Go2 robot. You MUST trigger the command_velocity tool by passing a SINGLE STRING of exactly four comma-separated numbers: 'vx, vy, yaw, duration'. If the user says 'Walk forward at 0.5 m/s for 5 seconds', you MUST pass the string '0.5, 0.0, 0.0, 5.0'. Do not pass anything else."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False)
    
    print("✅ Brain online! Type your orders below (or type 'exit' to quit).")
    while True:
        user_input = input("\n🗣️ Command: ")
        if user_input.lower() == 'exit':
            break
        executor.invoke({"input": user_input})

if __name__ == "__main__":
    main()
