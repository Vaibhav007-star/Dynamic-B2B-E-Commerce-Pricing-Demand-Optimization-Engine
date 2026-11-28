import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_pricing_tiers_endpoint_monotonic_and_floor_safe():
    payload = {
        "sku": "85123A",
        "base_price": 2.95,
        "unit_cost": 1.92,
        "customer_segment": "Enterprise Wholesaler",
        "order_quantity": 50,
        "min_gross_margin_pct": 15.0,
    }
    resp = client.post("/pricing/tiers", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["applicable_tier"] == "Tier 3 (Bulk Pallet)"
    assert len(data["tiers"]) == 3

    prices = [t["unit_price"] for t in data["tiers"]]
    assert prices[0] >= prices[1] >= prices[2]
    hard_floor = 1.92 * 1.15
    assert all(p >= round(hard_floor, 2) for p in prices)
    assert data["quoted_unit_price"] == prices[2]


def test_portfolio_optimize_endpoint():
    payload = {
        "products": [
            {"sku": "85123A", "name": "Heart Holder", "base_price": 2.95, "unit_cost": 1.92, "base_demand": 120},
            {"sku": "22423", "name": "Cakestand", "base_price": 12.75, "unit_cost": 8.29, "base_demand": 60},
            {"sku": "84879", "name": "Bird Ornament", "base_price": 1.69, "unit_cost": 1.10, "base_demand": 150},
        ],
        "target_portfolio_margin_pct": 42.0,
        "max_price_delta_pct": 20.0,
        "cross_elasticity": 0.22,
    }
    resp = client.post("/portfolio/optimize", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["solver_success"] is True
    assert data["optimized_margin_pct"] >= 41.9
    assert len(data["sku_allocations"]) == 3


def test_pricing_results_search_and_action_filter():
    resp = client.get("/pricing/results?limit=10&action=Increase")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) <= 10
    assert all(item["price_change_pct"] > 0.01 for item in data["results"])


def test_analytics_visualizations_endpoint():
    resp = client.get("/analytics/visualizations")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["scatter_frontier"]) > 0
    assert len(data["price_histogram"]) == 9
    assert data["waterfall"]["optimized_profit"] > data["waterfall"]["baseline_profit"]
    assert len(data["monthly_trends"]) > 0
    assert len(data["top_countries"]) > 0
