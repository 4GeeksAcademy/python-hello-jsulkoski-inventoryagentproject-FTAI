"""Inventory agent for Carla's coffee shop supply store.

A hand-coded agent loop (no agent frameworks):
    Observe -> Think -> Act -> Update -> Repeat until the LLM gives a final answer.

Run the API first (uvicorn api.app:app --reload), then: python agent.py
"""

import csv
import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv, set_key
from openai import OpenAI, OpenAIError

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

API_BASE_URL = os.getenv("INVENTORY_API_URL", "http://127.0.0.1:8000")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LOG_PATH = Path(os.getenv("CONVERSATION_LOG", Path(__file__).resolve().parent / "conversation_log.csv"))
LOG_FIELDS = ["actor", "message", "tool_call", "timestamp"]
MAX_STEPS = 8
SHOW_STEPS = os.getenv("SHOW_STEPS", "1") != "0"

SYSTEM_PROMPT = """You are the inventory assistant for Carla's coffee shop supply store.
You manage stock through tools that call the store's inventory API. Rules:
- Always use tools to read or change inventory; never invent products, ids or quantities.
- To change stock of an existing product you need its numeric id: call list_inventory first,
  match the product by name (be flexible: "arabica" matches "Arabica Coffee Beans"), then call update_stock.
- Deliveries / received / restocked => positive delta. Sales / used / sold / wasted => negative delta.
- Use the product's existing unit. If the user's unit clearly differs (e.g. kg vs bags), ask before changing stock.
- If a product does not exist and the user received a delivery of it, add it with add_product.
- If the user asks for several things in one message, complete every part with tools before answering.
- If the request is ambiguous (several matching products, missing quantity), ask a short clarifying question.
- After making changes, confirm what you did including the new quantity and unit.
- Keep answers short, friendly and conversational. Report tool errors plainly."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_inventory",
            "description": "Get every product in inventory with its id, name, current quantity, unit and category. "
            "Use this to answer stock questions and to look up a product's id by name.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_product",
            "description": "Register a NEW product that is not yet in inventory, with its starting quantity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Product name, e.g. 'Oat Milk'"},
                    "quantity": {"type": "number", "description": "Starting stock quantity (>= 0)"},
                    "unit": {
                        "type": "string",
                        "description": "Unit of measure, e.g. units, kg, liters, bags, bottles",
                    },
                    "category": {"type": "string", "description": "Optional category, e.g. coffee, syrups"},
                },
                "required": ["name", "quantity", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_stock",
            "description": "Change the stock of an existing product by a delta. Positive delta for deliveries "
            "received, negative delta for sales or usage. Requires the product id from list_inventory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer", "description": "Numeric id of the product"},
                    "delta": {
                        "type": "number",
                        "description": "Amount to add (positive) or remove (negative), in the product's unit",
                    },
                },
                "required": ["product_id", "delta"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_low_stock_alerts",
            "description": "List products whose quantity is strictly below a threshold (quantity < threshold, default 10). "
            "Use for questions like 'what is running low?' or 'what do I need to reorder?'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {"type": "number", "description": "Optional threshold; defaults to 10"},
                },
                "required": [],
            },
        },
    },
]


def log_event(actor: str, message: str, tool_call: str = "") -> None:
    """Append one event to the conversation log (never overwrites)."""
    is_new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "actor": actor,
                "message": message,
                "tool_call": tool_call,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )


def _response_payload(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": resp.text}
    if resp.is_success:
        return {"ok": True, "status_code": resp.status_code, **body}
    return {"ok": False, "status_code": resp.status_code, "error": body.get("detail", body)}


def execute_tool(http: httpx.Client, name: str, args: dict) -> dict:
    """Act: map a tool selected by the LLM to the matching API endpoint."""
    try:
        if name == "list_inventory":
            return _response_payload(http.get("/inventory"))
        if name == "add_product":
            payload = {k: args[k] for k in ("name", "quantity", "unit") if k in args}
            if args.get("category"):
                payload["category"] = args["category"]
            return _response_payload(http.post("/inventory", json=payload))
        if name == "update_stock":
            return _response_payload(
                http.patch(f"/inventory/{int(args['product_id'])}", json={"delta": args["delta"]})
            )
        if name == "get_low_stock_alerts":
            params = {"threshold": args["threshold"]} if args.get("threshold") is not None else None
            return _response_payload(http.get("/inventory/alerts", params=params))
        return {"ok": False, "error": f"Unknown tool '{name}'"}
    except KeyError as e:
        return {"ok": False, "error": f"Missing required argument: {e}"}
    except (TypeError, ValueError) as e:
        return {"ok": False, "error": f"Invalid argument: {e}"}
    except httpx.HTTPError as e:
        return {"ok": False, "error": f"Could not reach the inventory API: {e}"}


def run_turn(llm, http: httpx.Client, messages: list[dict], user_input: str) -> str:
    """Run one full agent loop for a user message and return the final answer.

    `messages` is the session history; it is mutated in place so context persists.
    """
    # Observe
    messages.append({"role": "user", "content": user_input})
    log_event("user", user_input)

    for step in range(1, MAX_STEPS + 1):
        # Think
        response = llm.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or ""
            messages.append({"role": "assistant", "content": answer})
            log_event("agent", answer)
            return answer

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            log_event("agent", msg.content or f"Calling {name} with {raw_args}", name)
            if SHOW_STEPS:
                print(f"  🔧 step {step}: {name}({raw_args})")

            # Act
            try:
                args = json.loads(raw_args) or {}
                result = execute_tool(http, name, args)
            except json.JSONDecodeError:
                result = {"ok": False, "error": f"Arguments were not valid JSON: {raw_args}"}
            result_text = json.dumps(result, ensure_ascii=False)
            log_event("tool", result_text, name)
            if SHOW_STEPS:
                summary = result.get("message") or (
                    f"{result['count']} product(s) returned" if "count" in result else result.get("error", "ok")
                )
                print(f"     ↳ {summary}")

            # Update: inject the tool result back into the LLM context
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})
        # Repeat

    answer = "Sorry, I couldn't finish that request in a reasonable number of steps. Could you rephrase it?"
    messages.append({"role": "assistant", "content": answer})
    log_event("agent", answer)
    return answer


def get_api_key() -> str | None:
    """Return the Groq key from the environment, or ask for it once and save it to .env."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key:
        return api_key
    print("No Groq API key found. Get one at https://console.groq.com/keys")
    try:
        api_key = getpass.getpass("Paste your Groq API key (hidden) and press Enter: ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return None
    if not api_key:
        return None
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "GROQ_API_KEY", api_key, quote_mode="never")
    print("✅ Key saved to .env (git-ignored). You won't be asked again.\n")
    return api_key


def main() -> int:
    api_key = get_api_key()
    if not api_key:
        print("A Groq API key is required. Run `python agent.py` again to enter it.")
        return 1

    http = httpx.Client(base_url=API_BASE_URL, timeout=15)
    try:
        http.get("/inventory").raise_for_status()
    except httpx.HTTPError:
        print(f"Cannot reach the inventory API at {API_BASE_URL}.")
        print("Start it first in another terminal:  uvicorn api.app:app --reload")
        return 1

    llm = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("☕ Inventory assistant ready. Ask me about stock, deliveries or sales. Type 'exit' to quit.\n")
    try:
        while True:
            user_input = input("Carla > ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "bye"}:
                break
            checkpoint = len(messages)
            try:
                answer = run_turn(llm, http, messages, user_input)
            except OpenAIError as e:
                # Roll back the incomplete turn so the history stays valid for the next request.
                del messages[checkpoint:]
                answer = f"Sorry, I had trouble talking to the language model ({e.__class__.__name__}). Please try again."
                log_event("agent", f"{answer} Details: {e}")
                answer += f"\n  Details: {str(e)[:300]}"
            print(f"\nAgent > {answer}\n")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        http.close()
    print("Goodbye! 👋")
    return 0


if __name__ == "__main__":
    sys.exit(main())
