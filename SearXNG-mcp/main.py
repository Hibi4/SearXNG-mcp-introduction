import asyncio
import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

# Load environment variables
load_dotenv()

# Verify API key is set
api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("DEEPSEEK_API_KEY environment variable is not set")

async def build_searxng_agent():
    """
    Build a LangGraph agent with SearXNG search capability using DeepSeek.
    """
    
    # Initialize DeepSeek chat model
    # DeepSeek supports tool calling, making it ideal for agent workflows[citation:1]
    model = ChatDeepSeek(
        model="deepseek-chat",  # or "deepseek-reasoner" for reasoning tasks
        api_key=api_key,
        temperature=0.7,
        max_tokens=4096,
    )
    
    # Configure MultiServerMCPClient with SearXNG MCP server
    # The client can manage multiple MCP servers simultaneously[citation:3]
    client = MultiServerMCPClient(
        {
            "searxng": {
                "command": "npx",
                "args": ["-y", "searxng-mcp"],  # SearXNG MCP server package
                "transport": "stdio",
                "env": {
                    "SEARXNG_URL": os.environ.get("SEARXNG_URL", "https://searx.info")
                }
            }
        }
    )
    
    # Get tools from the MCP server
    # This automatically loads all available tools from the SearXNG server[citation:3][citation:7]
    tools = await client.get_tools()
    
    print(f"Loaded {len(tools)} tool(s): {[tool.name for tool in tools]}")
    
    # Bind tools to the DeepSeek model
    # DeepSeek's tool calling capability allows it to decide when to search[citation:1][citation:4]
    model_with_tools = model.bind_tools(tools)
    
    # Define the agent node - processes messages and decides if tools are needed
    def call_model(state: MessagesState):
        """Invoke the LLM with the current conversation state."""
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    # Build the LangGraph workflow
    # Graph structure: START → call_model ⇄ tools (conditional)[citation:8]
    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    
    # Add conditional routing: go to tools if model requested them, otherwise end[citation:8]
    builder.add_conditional_edges(
        "call_model",
        tools_condition,  # Returns "tools" if tool calls present, else END
    )
    builder.add_edge("tools", "call_model")  # After tools, return to model
    
    # Compile the graph
    graph = builder.compile()
    
    return graph, client

async def run_agent():
    """
    Run the agent with an example query.
    """
    print("🤖 Initializing DeepSeek + SearXNG Agent...")
    
    # Build the agent
    graph, client = await build_searxng_agent()
    
    # Example queries to test the agent
    queries = [
        "What is the latest news about artificial intelligence?",
        "Search for recent developments in quantum computing",
    ]
    
    for query in queries:
        print(f"\n📝 Query: {query}")
        print("-" * 50)
        
        # Invoke the agent
        response = await graph.ainvoke({
            "messages": [("user", query)]
        })
        
        # Extract and print the final response
        final_message = response["messages"][-1]
        print(f"🤖 Agent response:\n{final_message.content}\n")
    
    # Clean up: close the MCP client connection
    await client.close()

# Main execution
if __name__ == "__main__":
    asyncio.run(run_agent())