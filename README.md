# ☕ Coffee Supply Inventory Agent

A conversational inventory system for Carla's coffee shop supply store. Carla talks to it in plain language ("we just received 30 liters of oat milk", "we sold 12 bags of arabica today", "what's running low?") and the agent reads and updates stock through a REST API.

It has two parts that work together:

1. **REST API** (`api/app.py`, FastAPI). Manages products stored in `products.csv`, so data persists between restarts.
2. **AI agent** (`agent.py`). A hand-written agent loop (no LangChain, LlamaIndex, AutoGen or similar) that sends Carla's messages to an LLM on Groq, lets the model choose API endpoints as tools, and logs every step to `conversation_log.csv`.

## Setup

Requires Python 3.15+ and [uv](https://docs.astral.sh/uv/). Both are preinstalled in the Codespace/Dev Container.

```bash
uv sync
```

The first time you run the agent, it asks you to paste your [Groq API key](https://console.groq.com/keys). The key is hidden as you paste, then saved to a `.env` file that Git ignores, so you're only asked once. You can also create `.env` yourself with the line `GROQ_API_KEY=your_key_here`.

Optional settings for `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model used by the agent |
| `INVENTORY_API_URL` | `http://127.0.0.1:8000` | Where the agent finds the API |
| `LOW_STOCK_THRESHOLD` | `10` | Default threshold for `/inventory/alerts` |
| `PRODUCTS_CSV` | `products.csv` | Path of the product data file |

## Running the system

You need **two terminals**. The API must be running before the agent starts.

```bash
# Terminal 1: start the API
uv run uvicorn api.app:app --reload

# Terminal 2: start the agent
uv run python agent.py
```

(Inside the activated `.venv`, plain `uvicorn api.app:app --reload` and `python agent.py` work too.)

- **Stop:** press `Ctrl + C` in each terminal, the agent first, then the API. You can also type `exit` in the agent.
- **Relaunch the agent:** run `uv run python agent.py` again. You don't need to restart the API. Each run is a new session, and new rows are appended to `conversation_log.csv`, never overwritten.

On first start the API creates `products.csv` with a starter coffee-shop catalog (beans, milks, syrups, cups, and so on).

### Example conversation

```
Carla > we just received 30 liters of oat milk
Agent > Done! Oat Milk went from 12 to 42 liters.

Carla > we sold 12 bags of arabica today
Agent > Updated Arabica Coffee Beans: 25 → 13 bags.

Carla > add 3 bottles of hazelnut syrup and tell me what's running low
Agent > Added Hazelnut Syrup (3 bottles). Running low (below 10): Hazelnut Syrup 3 bottles, Cocoa Powder 3 kg, ...
```

## API reference

Interactive docs are available at http://127.0.0.1:8000/docs while the API is running.

| Method | Path | Body / query | Success | Errors |
|---|---|---|---|---|
| `GET` | `/inventory` | – | `200` full product list | – |
| `POST` | `/inventory` | `{"name", "quantity" (≥0), "unit", "category"?}` | `201` created product | `409` name already exists, `422` invalid data |
| `PATCH` | `/inventory/{product_id}` | `{"delta"}` (positive = incoming, negative = outgoing) | `200` updated product | `404` unknown id, `400` stock would go negative, `422` invalid/zero delta |
| `GET` | `/inventory/alerts` | `?threshold=10` (optional) | `200` products below threshold | `422` negative threshold |

Errors are returned as `{"detail": "<descriptive message>"}`.

`products.csv` columns: `id, name, quantity, unit, category`. Units can be anything (`units`, `kg`, `liters`, `bags`, `bottles`, ...).

## How the agent works

`agent.py` implements this cycle for every message:

```
Observe (read Carla's input)
  → Think  (send the full history + tool definitions to the LLM)
    → Act    (call the API endpoint for the tool the LLM selected)
      → Update (append the tool result to the history as a "tool" message)
        → Repeat until the LLM answers with no tool calls
```

- **Tools:** `list_inventory`, `add_product(name, quantity, unit, category?)`, `update_stock(product_id, delta)` and `get_low_stock_alerts(threshold?)`. Each has a name, a description and typed JSON-schema parameters.
- **Multi-step reasoning:** Carla refers to products by name, so to record a sale the model first calls `list_inventory` to find the product id, then calls `update_stock`.
- **Memory:** the full message history is kept in memory for the whole session.
- **Robustness:** API errors (404, 400, ...) and unreachable-API errors are passed back to the model so it can explain them. A step limit prevents runaway loops. LLM errors roll back the failed turn, so the session can continue.

## Conversation log

Every event is appended to `conversation_log.csv` as soon as it happens:

| Field | Description |
|---|---|
| `actor` | `user`, `agent`, or `tool` |
| `message` | The text, tool arguments, or tool result (JSON) |
| `tool_call` | Name of the tool involved (empty if not applicable) |
| `timestamp` | ISO 8601 datetime (UTC) |

The file is append-only: the header is written once, and each session adds rows.

## Tests

```bash
uv run pytest
```

The tests cover all endpoints, the error codes, persistence across a restart, and a multi-step agent loop (add a product, then fetch alerts) driven by a scripted fake LLM, including append-only logging. No API key is needed.
