import asyncio
import os
import re
import sys
import time
from typing import Any

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
import httpx
from openai import RateLimitError

load_dotenv()

DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
DEFAULT_OPENROUTER_FALLBACKS = "openrouter/free,deepseek/deepseek-v4-flash:free"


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
        primary = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
        fallbacks = [
            m.strip()
            for m in os.environ.get(
                "OPENROUTER_FALLBACK_MODELS", DEFAULT_OPENROUTER_FALLBACKS
            ).split(",")
            if m.strip()
        ]
        models = [primary] + [m for m in fallbacks if m != primary]

        return ChatOpenAI(
            model=primary,
            api_key=api_key,
            base_url=os.environ.get(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=0,
            default_headers={
                "HTTP-Referer": os.environ.get(
                    "OPENROUTER_REFERER", "http://localhost"
                ),
                "X-Title": os.environ.get("OPENROUTER_APP_NAME", "SearXNG-mcp"),
            },
            # OpenRouter essaie les modeles suivants si le premier est indisponible
            extra_body={"models": models},
        )

    return ChatDeepSeek(
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _retry_after_seconds(error: RateLimitError) -> int:
    response = getattr(error, "response", None)
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            return max(1, int(float(retry_after)))

    match = re.search(r"retry_after_seconds['\"]?\s*:\s*(\d+)", str(error))
    if match:
        return max(1, int(match.group(1)))

    return int(os.environ.get("OPENROUTER_RETRY_WAIT", "30"))


async def validate_searxng_url(url: str) -> bool:
    """Vérifie que l'instance SearXNG répond en JSON (format requis par searxng-mcp)."""
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            response = await client.get(
                f"{url}/search",
                params={"q": "test", "format": "json"},
                headers={"User-Agent": "SearXNG-mcp/1.0"},
            )
            content_type = response.headers.get("content-type", "")
            return (
                response.status_code == 200
                and "json" in content_type
                and response.text.strip().startswith("{")
            )
    except httpx.HTTPError:
        return False


def invoke_with_rate_limit_retry(model_with_tools: Any, messages: list) -> Any:
    max_retries = int(os.environ.get("OPENROUTER_MAX_RETRIES", "5"))

    for attempt in range(1, max_retries + 1):
        try:
            return model_with_tools.invoke(messages)
        except RateLimitError as error:
            if attempt == max_retries:
                raise

            wait = _retry_after_seconds(error)
            print(
                f"Rate limit OpenRouter (tentative {attempt}/{max_retries}), "
                f"attente {wait}s..."
            )
            time.sleep(wait)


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

    if not await validate_searxng_url(server_url):
        print(
            f"ATTENTION : {server_url} ne renvoie pas de JSON pour /search?format=json.\n"
            "Choisissez une autre instance sur https://searx.info (colonne URL).\n"
            "L'agent demarrera quand meme ; les recherches web echoueront sans instance valide.",
            file=sys.stderr,
        )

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
        response = invoke_with_rate_limit_retry(
            model_with_tools, state["messages"]
        )
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    # Ne pas planter si SearXNG renvoie du HTML/403 : le LLM peut repondre sans recherche
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")

    return builder.compile()


async def run_agent():
    print("Initialisation de l'agent Llama 3.3 + SearXNG...")

    graph = await build_searxng_agent()

    queries = [
        "What is the Apple stock price today?"
        # "What is the capital of Belgium?",
        # "What is the latest news about artificial intelligence?",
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
            elif "429" in err or "rate" in err or "rate_limit" in err:
                print(
                    "Quota OpenRouter depasse (modele gratuit souvent limite).\n"
                    "- Reessayez dans ~30s\n"
                    "- Ou changez OPENROUTER_MODEL / OPENROUTER_FALLBACK_MODELS\n"
                    "- Ou ajoutez des credits : https://openrouter.ai/settings/credits\n"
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

if __name__ == "__main__":
    asyncio.run(run_agent())
