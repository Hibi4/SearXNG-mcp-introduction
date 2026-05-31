import asyncio
import os
import sys
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"


def create_chat_model():
    """Crée le modèle LLM (OpenRouter / Llama ou DeepSeek direct)."""
    provider = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    api_key = (
        os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or ""
    ).strip()

    if not api_key:
        raise ValueError(
            "Définissez OPENROUTER_API_KEY (https://openrouter.ai) "
            "ou DEEPSEEK_API_KEY (https://platform.deepseek.com)."
        )

    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.7"))
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "4096"))

    if provider == "openrouter" or api_key.startswith("sk-or-"):
        model = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=os.environ.get(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            temperature=temperature,
            max_tokens=max_tokens,
            default_headers={
                "HTTP-Referer": os.environ.get(
                    "OPENROUTER_REFERER", "http://localhost"
                ),
                "X-Title": os.environ.get("OPENROUTER_APP_NAME", "SearXNG-mcp"),
            },
        )

    return ChatDeepSeek(
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


async def build_searxng_agent():
    """Agent LangGraph avec recherche SearXNG via MCP."""
    model = create_chat_model()
    model_name = getattr(model, "model_name", None) or getattr(model, "model", "?")
    print(f"Modele LLM : {model_name}")

    server_url = (
        os.environ.get("SEARXNG_SERVER_URL")
        or os.environ.get("SEARXNG_URL")
        or "https://searxng.website/"
    ).rstrip("/")

    client = MultiServerMCPClient(
        {
            "searxng": {
                "command": "npx",
                "args": ["-y", "searxng-mcp"],
                "transport": "stdio",
                "env": {"SEARXNG_SERVER_URL": server_url},
            }
        }
    )

    tools = await client.get_tools()
    print(f"Outils MCP : {[tool.name for tool in tools]}")

    model_with_tools = model.bind_tools(tools)

    def call_model(state: MessagesState):
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")

    return builder.compile(), client


async def run_agent():
    print("Initialisation de l'agent Llama 3.3 + SearXNG...")

    graph, client = await build_searxng_agent()

    queries = [
        "What is the capital of Belgium?",
        "What is the latest news about artificial intelligence?",
    ]

    for query in queries:
        print(f"\nRequete : {query}")
        print("-" * 50)

        try:
            response = await graph.ainvoke({"messages": [("user", query)]})
        except Exception as e:
            err = str(e).lower()
            if "authentication" in err or "401" in err or "api key" in err:
                print(
                    "Erreur d'authentification API (verifiez OPENROUTER_API_KEY).\n"
                    f"Detail : {e}",
                    file=sys.stderr,
                )
            elif "402" in err or "insufficient credits" in err:
                print(
                    "Credits OpenRouter insuffisants.\n"
                    "- Utilisez OPENROUTER_MODEL=...:free pour le gratuit\n"
                    "- Ou achetez des credits sur https://openrouter.ai/settings/credits\n"
                    f"Detail : {e}",
                    file=sys.stderr,
                )
            elif "connection" in err or "connect" in err:
                print(
                    "Impossible de joindre l'API LLM (reseau/firewall/proxy).\n"
                    f"Detail : {e}",
                    file=sys.stderr,
                )
            raise

        final_message = response["messages"][-1]
        print(f"Reponse :\n{final_message.content}\n")

    await client.close()


if __name__ == "__main__":
    asyncio.run(run_agent())
