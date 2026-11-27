"""停用词试算 API 端到端测试：换批、试算、采用、未就绪、换批失效、无解。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app
from app.models import (
    EXAMPLE_TRIAL_ORDER_PAYLOAD,
    EXAMPLE_TRIAL_SAMPLES,
)

# 20 词场景：需要屏蔽 19 个词，超过单次 18 词上限 -> 无解。
CAP_ORDER = {
    "vocabulary": [f"w{i}" for i in range(20)],
    "new_topics": [
        {"id": "N1", "weights": [49] * 19 + [69]},
        {"id": "N2", "weights": [50] * 18 + [51] + [49]},
    ],
    "old_topics": [
        {"id": "O1", "weights": [49] * 19 + [69]},
        {"id": "O2", "weights": [50] * 18 + [51] + [49]},
    ],
    "new_article_counts": {"N1": 10, "N2": 20},
    "old_topic_ids_to_sum": ["O1"],
    "similarity_threshold": 0,
    "locks": [],
}
CAP_SAMPLES = [
    {
        "id": "C1",
        "weights": [50] * 20,
        "verified_new_topic_id": "N1",
        "must_correct": True,
    }
]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "test_trial.db"
    monkeypatch.setattr(storage, "DB_PATH", db)
    storage.init_db(db)
    with TestClient(app) as c:
        yield c


def _new_order(client, payload=EXAMPLE_TRIAL_ORDER_PAYLOAD):
    r = client.post("/orders", json=payload)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _put_samples(client, order_id, samples=EXAMPLE_TRIAL_SAMPLES):
    r = client.put(f"/orders/{order_id}/samples", json={"samples": samples})
    assert r.status_code == 200, r.text
    return r.json()["batch"]


def test_trial_flow_before_and_after(client):
    order_id = _new_order(client)
    _put_samples(client, order_id)
    r = client.post(f"/orders/{order_id}/stopword-trials")
    assert r.status_code == 201, r.text
    body = r.json()
    result = body["result"]
    assert result["feasible"] is True
    # 两个词都能单独纠偏，按词表序取靠前的“赛事”。
    assert result["blocked_terms"] == ["赛事"]
    assert result["min_required_terms"] == 1
    assert result["blocked_count"] <= 18

    by_id = {s["id"]: s for s in result["samples"]}
    # S1 原判定在 N1/N4 同分 -> 交人工；屏蔽后唯一归 N1。
    assert by_id["S1"]["before"]["manual_review"] is True
    assert by_id["S1"]["before"]["assigned_topic_id"] is None
    assert by_id["S1"]["after"]["assigned_topic_id"] == "N1"
    assert by_id["S1"]["after"]["correct"] is True
    # 原先分对的 S2/S4 仍分对。
    for sid in ("S2", "S4"):
        assert by_id[sid]["before"]["correct"] is True
        assert by_id[sid]["after"]["correct"] is True
    # 全部指定稿（must_correct 与原先分对者）最终都归对。
    assert result["after_summary"]["manual_review"] == 0
    assert result["after_summary"]["correct"] == len(EXAMPLE_TRIAL_SAMPLES)


def test_wordlist_not_ready_then_adopt(client):
    order_id = _new_order(client)
    _put_samples(client, order_id)

    # 未采用前分栏程序查到“未就绪”。
    r = client.get(f"/orders/{order_id}/adopted-wordlist")
    assert r.status_code == 409
    assert r.json()["detail"]["ready"] is False

    trial_id = client.post(f"/orders/{order_id}/stopword-trials").json()["trial_id"]
    r = client.post(f"/orders/{order_id}/stopword-trials/{trial_id}/adopt")
    assert r.status_code == 200, r.text
    assert r.json()["blocked_terms"] == ["赛事"]

    r = client.get(f"/orders/{order_id}/adopted-wordlist")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["blocked_terms"] == ["赛事"]
    assert body["trial_id"] == trial_id


def test_new_batch_invalidates_trial_even_when_samples_identical(client):
    order_id = _new_order(client)
    old_batch = _put_samples(client, order_id)
    trial_id = client.post(f"/orders/{order_id}/stopword-trials").json()["trial_id"]
    assert client.post(
        f"/orders/{order_id}/stopword-trials/{trial_id}/adopt"
    ).status_code == 200

    # 换批：内容完全相同，仍是新批次。
    new_batch = _put_samples(client, order_id)
    assert new_batch["id"] != old_batch["id"]

    # 已采用词表被清空，分栏程序回到未就绪。
    r = client.get(f"/orders/{order_id}/adopted-wordlist")
    assert r.status_code == 409 and r.json()["detail"]["ready"] is False

    # 旧试算失去采用资格。
    r = client.post(f"/orders/{order_id}/stopword-trials/{trial_id}/adopt")
    assert r.status_code == 409
    assert "换批" in r.json()["detail"]

    listed = client.get(f"/orders/{order_id}/stopword-trials").json()
    assert listed[0]["trial_id"] == trial_id
    assert listed[0]["batch_is_current"] is False
    assert listed[0]["adoptable"] is False

    # 重新试算后新的试算可以正常采用。
    fresh = client.post(f"/orders/{order_id}/stopword-trials").json()
    assert fresh["batch_id"] == new_batch["id"]
    assert client.post(
        f"/orders/{order_id}/stopword-trials/{fresh['trial_id']}/adopt"
    ).status_code == 200


def test_switching_back_to_old_samples_still_needs_new_trial(client):
    order_id = _new_order(client)
    _put_samples(client, order_id)
    trial_id = client.post(f"/orders/{order_id}/stopword-trials").json()["trial_id"]
    _put_samples(client, order_id)  # 另一批
    _put_samples(client, order_id)  # 换回同样的样稿
    assert client.get(f"/orders/{order_id}/adopted-wordlist").status_code == 409
    r = client.post(f"/orders/{order_id}/stopword-trials/{trial_id}/adopt")
    assert r.status_code == 409


def test_infeasible_trial_cannot_be_adopted(client):
    order_id = _new_order(client, CAP_ORDER)
    _put_samples(client, order_id, CAP_SAMPLES)
    r = client.post(f"/orders/{order_id}/stopword-trials")
    assert r.status_code == 201
    result = r.json()["result"]
    assert result["feasible"] is False
    assert result["reason_code"] == "term_limit_exceeded"
    assert result["min_required_terms"] == 19
    assert result["blocked_terms"] == []
    assert result["reason"]

    trial_id = r.json()["trial_id"]
    r = client.post(f"/orders/{order_id}/stopword-trials/{trial_id}/adopt")
    assert r.status_code == 409
    assert client.get(f"/orders/{order_id}/adopted-wordlist").status_code == 409


def test_trial_requires_samples(client):
    order_id = _new_order(client)
    r = client.post(f"/orders/{order_id}/stopword-trials")
    assert r.status_code == 409
    assert "样稿" in r.json()["detail"]
    assert client.get(f"/orders/{order_id}/samples").status_code == 404


def test_batch_validation(client):
    order_id = _new_order(client)
    # 超过 60 篇
    too_many = [
        {
            "id": f"X{i}",
            "weights": EXAMPLE_TRIAL_SAMPLES[0]["weights"],
            "verified_new_topic_id": "N1",
            "must_correct": False,
        }
        for i in range(61)
    ]
    r = client.put(f"/orders/{order_id}/samples", json={"samples": too_many})
    assert r.status_code == 422

    # 权重合计不是 1000
    bad = [dict(EXAMPLE_TRIAL_SAMPLES[0], weights=[1, 2, 3, 4, 5])]
    r = client.put(f"/orders/{order_id}/samples", json={"samples": bad})
    assert r.status_code == 422 and "1000" in r.text

    # 核实主题不是本单新版主题
    bad2 = [dict(EXAMPLE_TRIAL_SAMPLES[0], verified_new_topic_id="N9")]
    r = client.put(f"/orders/{order_id}/samples", json={"samples": bad2})
    assert r.status_code == 422 and "N9" in r.text

    # 权重数与词表长度不一致
    bad3 = [dict(EXAMPLE_TRIAL_SAMPLES[0], weights=[1000])]
    r = client.put(f"/orders/{order_id}/samples", json={"samples": bad3})
    assert r.status_code == 422


def test_post_trial_with_inline_samples(client):
    order_id = _new_order(client)
    r = client.post(
        f"/orders/{order_id}/stopword-trials",
        json={"samples": EXAMPLE_TRIAL_SAMPLES},
    )
    assert r.status_code == 201, r.text
    assert r.json()["result"]["blocked_terms"] == ["赛事"]
    # 内联样稿已作为当前批次写入。
    assert client.get(f"/orders/{order_id}/samples").json()["samples"] == [
        {k: s[k] for k in ("id", "weights", "verified_new_topic_id", "must_correct")}
        for s in EXAMPLE_TRIAL_SAMPLES
    ]


def test_unknown_order_and_trial_404(client):
    assert client.post("/orders/ord_missing/stopword-trials").status_code == 404
    order_id = _new_order(client)
    assert client.get(f"/orders/{order_id}/stopword-trials/tri_missing").status_code == 404
    assert (
        client.post(
            f"/orders/{order_id}/stopword-trials/tri_missing/adopt"
        ).status_code
        == 404
    )


def test_sample_correction_needs_no_blocked_terms(client):
    """编辑更正样稿后，全词表即可判定正确，试算给出 0 个屏蔽词。"""
    order_id = _new_order(client)
    corrected = [
        {"id": "S1", "weights": [0, 0, 400, 400, 200],
         "verified_new_topic_id": "N1", "must_correct": True},
        {"id": "S2", "weights": [0, 0, 100, 800, 100],
         "verified_new_topic_id": "N2", "must_correct": False},
        {"id": "S3", "weights": [200, 150, 250, 250, 150],
         "verified_new_topic_id": "N3", "must_correct": True},
        {"id": "S4", "weights": [0, 0, 150, 700, 150],
         "verified_new_topic_id": "N2", "must_correct": False},
        {"id": "S5", "weights": [400, 250, 100, 200, 50],
         "verified_new_topic_id": "N4", "must_correct": False},
    ]
    body = client.post(
        f"/orders/{order_id}/stopword-trials", json={"samples": corrected}
    ).json()
    result = body["result"]
    assert result["feasible"] is True
    assert result["blocked_terms"] == []
    assert result["min_required_terms"] == 0
    assert result["before_summary"] == {
        "correct": len(corrected), "incorrect": 0, "manual_review": 0
    }
    # 仍可正常采用（空词表也是一份“有解”词表）。
    r = client.post(f"/orders/{order_id}/stopword-trials/{body['trial_id']}/adopt")
    assert r.status_code == 200
    wl = client.get(f"/orders/{order_id}/adopted-wordlist").json()
    assert wl["ready"] is True and wl["blocked_terms"] == []
