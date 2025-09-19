from typing import Dict, Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
# from langchain_tavily import TavilySearch
# from langchain.tools import Tool
from custom_tools import get_all_tools2
from utils import load_config


from llm import get_llm


# Set up your LLM - the brain of your agent

config = load_config()
llm = get_llm(config["llm"])


# Define your agent's state - this is your agent's memory

class State(TypedDict):
    messages: Annotated[list, add_messages]

# utility

def create_tool_registry() -> Dict[str, Any]:
    """Create a registry mapping tool names to their functions."""
    tools = get_all_tools2()
    return {tool.name: tool for tool in tools}


def execute_tool_call(tool_call: Dict[str, Any], tool_registry: Dict[str, Any]) -> Any:
    """Execute a single tool call and return the result."""
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    if tool_name in tool_registry:
        tool_function = tool_registry[tool_name]
        result = tool_function.invoke(tool_args)
        print(f"🔧 Tool used: {tool_name} with args {tool_args} → Result: {result}")
        return result
    else:
        print(f"Unknown tool: {tool_name}")
        return f"Error: Tool '{tool_name}' not found"
    


# The LLM node - where your agent thinks and decides
def llm_node(state: State):

    """Node that handles LLM invocation"""
    # Get tools and create LLM with tools
    tools = get_all_tools2()
    llm_with_tools = llm.bind_tools(tools)
   
    # Invoke the LLM
    response = llm_with_tools.invoke(state['messages'])
    # print(f"LLM Response: {response}\n")
    # exit()
    return {'messages': [response]}

# The tools node - where your agent takes action
def tools_node(state: State):
    """Node that handles tool execution."""
    tool_registry = create_tool_registry()

    # Get the last message (should be from LLM with tool calls)
    last_message = state["messages"][-1]

    tool_messages = []
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        # Execute all tool calls
        for tool_call in last_message.tool_calls:
            result = execute_tool_call(tool_call, tool_registry)
            # Create tool message
            tool_message = ToolMessage(
                content=str(result), tool_call_id=tool_call["id"]
            )
            tool_messages.append(tool_message)

    return {"messages": tool_messages}

# Decision function - should we use tools or finish?
def should_continue(state: State):
    """Decides whether to use tools or provide final answer."""
    last_message = state["messages"][-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"  # Agent wants to use tools
    return END  # Agent is ready to respond

# Build the complete workflow
def create_agent():
    graph = StateGraph(State)

    # Add the nodes
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tools_node)

    # Set the starting point
    graph.set_entry_point("llm")

    # Add the flow logic
    graph.add_conditional_edges("llm", 
                                should_continue, 
                                {
                                    "tools": "tools", 
                                    END: END
                                })
    
    graph.add_edge("tools", "llm") # After using tools, go back to thinking

    return graph.compile()

# Create and use your enhanced agent
def main():

    print("LangGraph Chatbot with Custom Tools for web Searching using serper API")
    print("Type 'exit' or 'quit' to end the session.")

    # Create the graph
    app = create_agent()

    # Display available tools
    tool_registry = create_tool_registry()
    print(f"Available tools: {', '.join(tool_registry.keys())}\n")

    # System message with dynamic tool information
    tool_descriptions = "\n".join(
        [f"- {name}: {tool.description}" for name, tool in tool_registry.items()]
    )

    system_content = f"""You are a helpful assistant with access to web search. Use the search tool when you need current information. 

            You have access to the following tools:
            {tool_descriptions}

           

STRICT RULES:
1. You may ONLY call the tools that are explicitly listed in request.tools.
2. If the user asks for something that requires a tool you don’t have,
   politely explain that you cannot perform that action.
3. Do NOT invent or mention any tools that are not provided.
4. When a tool is needed, call it using the exact name and schema provided.

If no tool fits the request, simply respond with natural language.

SYSTEM:
You may use the serper_search tool to gather information,
but **do not** output the raw results or full URLs.
Provide only a concise, natural-language summary.
           
           """

    # Initialize conversation state
    initial_state = {"messages": [SystemMessage(content=system_content)]}

    try:
        while True:
            user_input = input("You: ")
            if user_input.strip().lower() in {"exit", "quit"}:
                print("👋 Goodbye!")
                break

            # Add user message to state
            initial_state["messages"].append(HumanMessage(content=user_input))

            # Run the graph
            result = app.invoke(initial_state)

            # Update state with results
            initial_state["messages"] = result["messages"]

            # Display the final response
            last_message = result["messages"][-1]
            if hasattr(last_message, "content") and last_message.content:
                print(f"Bot: {last_message.content}\n")

    except KeyboardInterrupt:
        print("\n👋 Session terminated.")


if __name__ == "__main__":
    main()

