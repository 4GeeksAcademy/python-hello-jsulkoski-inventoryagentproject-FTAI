"""Inventory REST API for Carla's coffee shop supply store.

Products are persisted in a CSV file (default: products.csv at the repo root,
override with the PRODUCTS_CSV environment variable).
"""

import csv
import os
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator

FIELDS = ["id", "name", "quantity", "unit", "category"]
DEFAULT_THRESHOLD = float(os.getenv("LOW_STOCK_THRESHOLD", "10"))

SEED_PRODUCTS = [
    ("Arabica Coffee Beans", 25, "bags", "coffee"),
    ("Robusta Coffee Beans", 8, "bags", "coffee"),
    ("Decaf Coffee Beans", 6, "bags", "coffee"),
    ("Oat Milk", 12, "liters", "dairy & alternatives"),
    ("Whole Milk", 40, "liters", "dairy & alternatives"),
    ("Almond Milk", 5, "liters", "dairy & alternatives"),
    ("Vanilla Syrup", 9, "bottles", "syrups"),
    ("Caramel Syrup", 14, "bottles", "syrups"),
    ("Paper Cups 12oz", 500, "units", "disposables"),
    ("Cup Lids", 450, "units", "disposables"),
    ("Cane Sugar", 18, "kg", "pantry"),
    ("Cocoa Powder", 3, "kg", "pantry"),
]

_lock = threading.Lock()


def csv_path() -> Path:
    default = Path(__file__).resolve().parent.parent / "products.csv"
    return Path(os.getenv("PRODUCTS_CSV", default))


def _clean_number(x: float) -> int | float:
    return int(x) if float(x).is_integer() else round(float(x), 3)


def _write_products(products: list[dict]) -> None:
    path = csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file then atomically replace, so a crash never corrupts the CSV.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for p in products:
            writer.writerow({k: p[k] for k in FIELDS})
    os.replace(tmp, path)


def _read_products() -> list[dict]:
    path = csv_path()
    if not path.exists():
        _write_products(
            [
                {"id": i, "name": n, "quantity": q, "unit": u, "category": c}
                for i, (n, q, u, c) in enumerate(SEED_PRODUCTS, start=1)
            ]
        )
    with path.open(newline="", encoding="utf-8") as f:
        return [
            {
                "id": int(row["id"]),
                "name": row["name"],
                "quantity": _clean_number(float(row["quantity"])),
                "unit": row["unit"],
                "category": row.get("category") or "",
            }
            for row in csv.DictReader(f)
        ]


class ProductIn(BaseModel):
    name: str = Field(..., description="Product name, e.g. 'Oat Milk'")
    quantity: float = Field(..., ge=0, description="Initial stock quantity")
    unit: str = Field(..., description="Unit of measure, e.g. units, kg, liters, bags")
    category: str = Field("", description="Optional category")

    @field_validator("name", "unit")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @field_validator("category")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class StockUpdate(BaseModel):
    delta: float = Field(..., description="Positive for incoming stock, negative for outgoing (sales)")

    @field_validator("delta")
    @classmethod
    def non_zero(cls, v: float) -> float:
        if v == 0:
            raise ValueError("delta must be non-zero")
        return v


app = FastAPI(title="Coffee Supply Inventory API", version="1.0.0")


@app.get("/inventory")
def list_inventory():
    with _lock:
        products = _read_products()
    return {"count": len(products), "products": products}


@app.post("/inventory", status_code=status.HTTP_201_CREATED)
def add_product(product: ProductIn):
    with _lock:
        products = _read_products()
        if any(p["name"].lower() == product.name.lower() for p in products):
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"Product '{product.name}' already exists. "
                "Use PATCH /inventory/{product_id} to update its stock.",
            )
        new = {
            "id": max((p["id"] for p in products), default=0) + 1,
            "name": product.name,
            "quantity": _clean_number(product.quantity),
            "unit": product.unit,
            "category": product.category,
        }
        products.append(new)
        _write_products(products)
    return {"message": f"Product '{new['name']}' created.", "product": new}


@app.get("/inventory/alerts")
def low_stock_alerts(
    threshold: float = Query(DEFAULT_THRESHOLD, ge=0, description="Report products below this quantity"),
):
    with _lock:
        products = _read_products()
    low = sorted((p for p in products if p["quantity"] < threshold), key=lambda p: p["quantity"])
    return {"threshold": _clean_number(threshold), "count": len(low), "products": low}


@app.patch("/inventory/{product_id}")
def update_stock(product_id: int, update: StockUpdate):
    with _lock:
        products = _read_products()
        product = next((p for p in products if p["id"] == product_id), None)
        if product is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Product with id {product_id} not found.")
        new_qty = product["quantity"] + update.delta
        if new_qty < 0:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Insufficient stock: '{product['name']}' has {product['quantity']} {product['unit']}, "
                f"cannot remove {_clean_number(abs(update.delta))}.",
            )
        previous = product["quantity"]
        product["quantity"] = _clean_number(new_qty)
        _write_products(products)
    return {
        "message": f"Stock for '{product['name']}' updated from {previous} to "
        f"{product['quantity']} {product['unit']}.",
        "previous_quantity": previous,
        "product": product,
    }
