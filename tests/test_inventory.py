import csv
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent
from api.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PRODUCTS_CSV", str(tmp_path / "products.csv"))
    monkeypatch.setattr(agent, "LOG_PATH", tmp_path / "conversation_log.csv")
    with TestClient(app) as c:
        yield c


def test_list_seeds_catalog_and_persists_csv(client, tmp_path):
    r = client.get("/inventory")
    assert r.status_code == 200
    assert r.json()["count"] > 0
    assert (tmp_path / "products.csv").exists()


def test_add_product_and_conflict(client):
    r = client.post("/inventory", json={"name": "Matcha Powder", "quantity": 2.5, "unit": "kg"})
    assert r.status_code == 201
    assert r.json()["product"]["quantity"] == 2.5
    dup = client.post("/inventory", json={"name": "matcha powder", "quantity": 1, "unit": "kg"})
    assert dup.status_code == 409
    bad = client.post("/inventory", json={"name": "  ", "quantity": -1, "unit": "kg"})
    assert bad.status_code == 422


def test_update_stock_deltas_and_errors(client):
    oat = next(p for p in client.get("/inventory").json()["products"] if p["name"] == "Oat Milk")
    r = client.patch(f"/inventory/{oat['id']}", json={"delta": 30})
    assert r.status_code == 200
    assert r.json()["product"]["quantity"] == oat["quantity"] + 30
    assert client.patch(f"/inventory/{oat['id']}", json={"delta": -1000}).status_code == 400
    assert client.patch("/inventory/9999", json={"delta": 5}).status_code == 404
    assert client.patch(f"/inventory/{oat['id']}", json={"delta": 0}).status_code == 422


def test_alerts_threshold(client):
    default = client.get("/inventory/alerts").json()
    assert default["threshold"] == 10
    assert all(p["quantity"] < 10 for p in default["products"])
    assert client.get("/inventory/alerts", params={"threshold": 1000}).json()["count"] == client.get(
        "/inventory"
    ).json()["count"]
    assert client.get("/inventory/alerts", params={"threshold": -1}).status_code == 422


def test_data_survives_restart(client):
    client.post("/inventory", json={"name": "Chai Concentrate", "quantity": 4, "unit": "liters"})
    with TestClient(app) as fresh:
        names = [p["name"] for p in fresh.get("/inventory").json()["products"]]
    assert "Chai Concentrate" in names


class FakeLLM:
    """Replays scripted responses and records the messages it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append([dict(m) for m in kwargs["messages"]])
        return SimpleNamespace(choices=[SimpleNamespace(message=self.script.pop(0))])


def _tool_msg(call_id, name, args):
    fn = SimpleNamespace(name=name, arguments=json.dumps(args))
    return SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id=call_id, function=fn)])


def test_agent_multi_step_loop_and_log(client):
    llm = FakeLLM(
        [
            _tool_msg("c1", "add_product", {"name": "Hazelnut Syrup", "quantity": 3, "unit": "bottles"}),
            _tool_msg("c2", "get_low_stock_alerts", {}),
            SimpleNamespace(content="Added Hazelnut Syrup; it is low.", tool_calls=None),
        ]
    )
    messages = [{"role": "system", "content": "sys"}]
    answer = agent.run_turn(llm, client, messages, "Add 3 bottles of hazelnut syrup, then what's low?")

    assert answer == "Added Hazelnut Syrup; it is low."
    # The add_product result was injected before the next LLM call.
    second_call = llm.calls[1]
    assert second_call[-1]["role"] == "tool" and '"status_code": 201' in second_call[-1]["content"]
    alerts = json.loads(messages[-2]["content"])
    assert "Hazelnut Syrup" in [p["name"] for p in alerts["products"]]

    rows = list(csv.DictReader(agent.LOG_PATH.open(encoding="utf-8")))
    assert [r["actor"] for r in rows] == ["user", "agent", "tool", "agent", "tool", "agent"]
    assert [r["tool_call"] for r in rows] == [
        "", "add_product", "add_product", "get_low_stock_alerts", "get_low_stock_alerts", ""
    ]
    assert all(r["timestamp"] for r in rows)

    # A second session appends rather than overwriting.
    llm2 = FakeLLM([SimpleNamespace(content="Hi Carla!", tool_calls=None)])
    agent.run_turn(llm2, client, [{"role": "system", "content": "sys"}], "hello")
    assert len(list(csv.DictReader(agent.LOG_PATH.open(encoding="utf-8")))) == len(rows) + 2
