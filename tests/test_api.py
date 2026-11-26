"""API 端到端测试：建单、查单、422 拒绝、改锁成功、改锁被拒且原数据保留。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app
from app.models import EXAMPLE_CREATE_PAYLOAD


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "test_orders.db"
    monkeypatch.setattr(storage, "DB_PATH", db)
    # 直接初始化，避免依赖 startup 事件在 monkeypatch 之前捕获默认路径。
    storage.init_db(db)
    with TestClient(app) as c:
        yield c


def _payload(**overrides):
    p = {
        "vocabulary": EXAMPLE_CREATE_PAYLOAD["vocabulary"],
        "new_topics": [dict(x) for x in EXAMPLE_CREATE_PAYLOAD["new_topics"]],
        "old_topics": [dict(x) for x in EXAMPLE_CREATE_PAYLOAD["old_topics"]],
        "new_article_counts": dict(EXAMPLE_CREATE_PAYLOAD["new_article_counts"]),
        "old_topic_ids_to_sum": list(EXAMPLE_CREATE_PAYLOAD["old_topic_ids_to_sum"]),
        "similarity_threshold": EXAMPLE_CREATE_PAYLOAD["similarity_threshold"],
        "locks": [dict(x) for x in EXAMPLE_CREATE_PAYLOAD["locks"]],
    }
    p.update(overrides)
    return p


def test_docs_and_examples_available(client):
    assert client.get("/docs").status_code == 200
    examples = client.get("/examples").json()
    assert "create_order_example" in examples


def test_create_order_happy_path_and_query(client):
    resp = client.post("/orders", json=_payload())
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["feasible"] is True
    sol = body["solution"]["optimal_solution"]
    # 手工核算：示例最优配对为 N1-O1, N2-O2, N3-O3, N4-O4，且为唯一最优
    assert sol["total_similarity"] == 950 + 950 + 970 + 950
    # 合计 O1、O2 的篇数 = N1(120)+N2(80) = 200，唯一最优 => 上下界相同
    bounds = sol["article_count_bounds"]
    assert bounds["lower_bound"] == bounds["upper_bound"] == 200
    assert bounds["old_calibration_reusable"] is True
    assert bounds["reusable_article_count"] == 200
    # 锁定边被包含
    assert ["N3", "O3"] in sol["locks_included"]
    for assignment in (bounds["lower_bound_assignment"], bounds["upper_bound_assignment"]):
        pairs = {(p["new_topic_id"], p["old_topic_id"]) for p in assignment}
        assert ("N3", "O3") in pairs
        assert all(p["similarity"] >= 600 for p in assignment)

    order_id = body["id"]
    assert client.get(f"/orders/{order_id}").json()["id"] == order_id
    assert any(o["id"] == order_id for o in client.get("/orders").json())
    locks = client.get(f"/orders/{order_id}/locks").json()
    assert locks["locks"] == [{"new_topic_id": "N3", "old_topic_id": "O3"}]


def test_create_rejected_when_no_feasible_matching(client):
    resp = client.post("/orders", json=_payload(similarity_threshold=980))
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "rejection_reason" in detail and detail["similarity_matrix"] is not None
    # 拒绝的建单不落库
    assert client.get("/orders").json() == []


def test_validation_errors_weight_sum_and_counts(client):
    bad = _payload()
    bad["new_topics"][0]["weights"] = [750, 200, 49]  # 和 999
    r = client.post("/orders", json=bad)
    assert r.status_code == 422 and "1000" in r.text

    bad = _payload()
    bad["new_article_counts"]["N1"] = 2_000_000
    r = client.post("/orders", json=bad)
    assert r.status_code == 422 and "1000000" in r.text

    bad = _payload()
    bad["old_topics"] = bad["old_topics"][:3]  # 数量不一致
    assert client.post("/orders", json=bad).status_code == 422


def test_replace_locks_success_and_conflict_keeps_original(client):
    order_id = client.post("/orders", json=_payload()).json()["id"]

    # 整批替换为空（清空锁定），重算成功
    r = client.put(f"/orders/{order_id}/locks", json={"locks": []})
    assert r.status_code == 200, r.text
    assert r.json()["locks"] == []
    assert r.json()["solution"]["feasible"] is True

    # 改锁为低于阈值的边（N1-O3 相似度 100 < 600），409 拒绝
    r = client.put(
        f"/orders/{order_id}/locks",
        json={"locks": [{"new_topic_id": "N1", "old_topic_id": "O3"}]},
    )
    assert r.status_code == 409
    assert "锁定边" in r.json()["detail"]["rejection_reason"]
    # 原锁定与统计仍可查、未被破坏
    current = client.get(f"/orders/{order_id}").json()
    assert current["locks"] == []
    assert current["solution"]["feasible"] is True

    # 重复锁定（同一新主题锁两条）应 422
    r = client.put(
        f"/orders/{order_id}/locks",
        json={
            "locks": [
                {"new_topic_id": "N1", "old_topic_id": "O1"},
                {"new_topic_id": "N1", "old_topic_id": "O2"},
            ]
        },
    )
    assert r.status_code == 422


def test_tie_scenario_bounds_differ_and_not_reusable(client):
    # 两个主题权重完全相同，两种配对全部同分；只合计 O1 时上下界随配对变化。
    payload = {
        "vocabulary": ["时政", "经济"],
        "new_topics": [
            {"id": "N1", "weights": [500, 500]},
            {"id": "N2", "weights": [500, 500]},
        ],
        "old_topics": [
            {"id": "O1", "weights": [500, 500]},
            {"id": "O2", "weights": [500, 500]},
        ],
        "new_article_counts": {"N1": 10, "N2": 90},
        "old_topic_ids_to_sum": ["O1"],
        "similarity_threshold": 0,
        "locks": [],
    }
    r = client.post("/orders", json=payload)
    assert r.status_code == 201, r.text
    bounds = r.json()["solution"]["optimal_solution"]["article_count_bounds"]
    assert bounds["lower_bound"] == 10 and bounds["upper_bound"] == 90
    assert bounds["bounds_equal"] is False
    assert bounds["reusable_article_count"] is None
    assert bounds["old_calibration_reusable"] is False
    # 两端各附一套完整配对，且都是 2 对、相似度同为最优 2000
    for key in ("lower_bound_assignment", "upper_bound_assignment"):
        pairs = bounds[key]
        assert len(pairs) == 2
        assert len({p["new_topic_id"] for p in pairs}) == 2
        assert len({p["old_topic_id"] for p in pairs}) == 2
        assert sum(p["similarity"] for p in pairs) == 2000
    # 两套配对确实不同
    low = {(p["new_topic_id"], p["old_topic_id"]) for p in bounds["lower_bound_assignment"]}
    high = {(p["new_topic_id"], p["old_topic_id"]) for p in bounds["upper_bound_assignment"]}
    assert low != high


def test_get_unknown_order_404(client):
    assert client.get("/orders/ord_missing").status_code == 404
    assert client.put("/orders/ord_missing/locks", json={"locks": []}).status_code == 404
