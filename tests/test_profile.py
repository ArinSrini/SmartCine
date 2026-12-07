"""The browser-held profile survives a server restart with an empty disk (free hosts)."""
import importlib
import json


def _client(tmp_path, monkeypatch, name):
    monkeypatch.setenv("SMARTCINE_DATA_DIR", str(tmp_path / name))
    monkeypatch.setenv("TMDB_READ_TOKEN", "")
    monkeypatch.setenv("TMDB_API_KEY", "")
    import smartcine.config as C
    importlib.reload(C)
    import smartcine
    importlib.reload(smartcine)
    return smartcine.create_app(C.Config, warm=False)


def test_export_restore_roundtrip(tmp_path, monkeypatch):
    H = {"X-User": "u1"}
    a = _client(tmp_path, monkeypatch, "a")
    st = a.extensions["smartcine"]["store"]
    st.add_feedback("u1", 101, 1.0, "like")
    st.add_feedback("u1", 202, 1.0, "list")
    st.bandit_update("u1", "plot", 1.0, 0.0)
    st.log_impressions("u1", [(101, {"plot": 0.6, "ease": 0.4})])
    snap = a.test_client().get("/api/profile/export", headers=H).get_json()
    assert len(snap["feedback"]) == 2 and snap["bandit"]["plot"] == [2.0, 1.0]

    b = _client(tmp_path, monkeypatch, "b")          # "restarted" server, empty disk
    c = b.test_client()
    r = c.post("/api/profile/restore", data=json.dumps(snap), headers=H, content_type="application/json")
    assert r.get_json()["restored"] is True
    st2 = b.extensions["smartcine"]["store"]
    assert {f["kind"] for f in st2.feedback("u1")} == {"like", "list"}
    assert st2.bandit_state("u1")["plot"] == (2.0, 1.0)
    assert st2.impression("u1", 101) == {"plot": 0.6, "ease": 0.4}
    # a second restore never overwrites what the server already has
    assert c.post("/api/profile/restore", data=json.dumps(snap), headers=H,
                  content_type="application/json").get_json()["restored"] is False


def test_restore_rejects_bad_input(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, "c").test_client()
    bad = {"feedback": [{"kind": "like"}]}
    r = c.post("/api/profile/restore", data=json.dumps(bad), headers={"X-User": "u2"}, content_type="application/json")
    assert r.status_code == 400
    odd = {"feedback": [{"movie_id": 5, "kind": "drop table", "ts": 1}], "bandit": {"not-an-arm": [1, 1]}}
    r = c.post("/api/profile/restore", data=json.dumps(odd), headers={"X-User": "u3"}, content_type="application/json")
    assert r.get_json() == {"restored": True, "feedback": 0, "arms": 0, "impressions": 0}
