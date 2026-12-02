import logging
import time

from fastapi.testclient import TestClient

from app import main
from app.vision.base import estimate_cost
from app.vision.gemini import GeminiVisionClient
from app.schemas import Usage, Candidate
from app.vision.base import EvidencePacket

client = TestClient(main.app)


def _upload(path, key="AIzaSyFAKEKEYFAKEKEYFAKEKEYFAKEKEY12345"):
    with open(path, "rb") as f:
        return client.post("/api/reviews", files={"file": ("ep.mp4", f, "video/mp4")}, headers={"X-Api-Key": key})


def _wait(job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/reviews/{job_id}")
        if r.status_code == 200:
            return r.json()
        time.sleep(0.3)
    raise AssertionError("timeout")


def test_health_and_limits():
    assert client.get("/healthz").json()["ok"] is True
    assert client.get("/api/limits").json()["max_duration_s"] > 0


def test_estimate():
    r = client.post("/api/estimate", json={"duration_s": 90})
    assert r.status_code == 200 and 0 < r.json()["cost_usd"] < r.json()["cost_cap_usd"]
    assert client.post("/api/estimate", json={"duration_s": -1}).status_code == 400
    assert estimate_cost(120)["cost_usd"] > estimate_cost(30)["cost_usd"]


def test_full_flow_with_sse_and_video(sample_video):
    r = _upload(sample_video)
    assert r.status_code == 200
    jid = r.json()["job_id"]
    with client.stream("GET", f"/api/reviews/{jid}/events") as s:
        body = "".join(s.iter_text())
    assert "event: end" in body and '"stage": "verify"' in body
    res = _wait(jid)
    assert res["status"] == "done" and len(res["issues"]) >= 4
    assert client.get(f"/api/reviews/{jid}/video").status_code == 200
    assert client.delete(f"/api/reviews/{jid}").json()["deleted"]
    assert client.get(f"/api/reviews/{jid}").status_code == 404


def test_rejects_non_video(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video at all" * 100)
    jid = _upload(bad).json()["job_id"]
    res = _wait(jid)
    assert res["status"] == "error" and "AIza" not in res["error"]


def test_key_never_leaks(sample_video, caplog):
    key = "AIzaSyLEAKCHECKLEAKCHECKLEAKCHECK123456"
    caplog.set_level(logging.DEBUG)
    r = _upload(sample_video, key)
    jid = r.json()["job_id"]
    with client.stream("GET", f"/api/reviews/{jid}/events") as stream:
        body = "".join(stream.iter_text())
    res = _wait(jid)
    assert key not in r.text and key not in body and key not in str(res)
    assert key not in caplog.text
    job = main.store.get(jid)
    assert key not in repr(job.__dict__)
    for p in job.workdir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".txt", ".log"):
            assert key.encode() not in p.read_bytes()


def test_log_filter_redacts_new_style_keys():
    f = main.RedactKeys()
    rec = logging.LogRecord("x", logging.INFO, "", 0, "k=%s", ("AQ.TestFAKEFAKEFAKEFAKEFAKEFAKE12345",), None)
    f.filter(rec)
    assert "AQ." not in rec.getMessage()


def test_log_filter_keeps_non_string_args():
    f = main.RedactKeys()
    rec = logging.LogRecord("x", logging.INFO, "", 0, 'GET %s %d', ("/p", 200), None)
    f.filter(rec)
    assert rec.getMessage() == "GET /p 200"


def test_log_filter_redacts_keys(caplog):
    caplog.set_level(logging.INFO)
    lg = logging.getLogger("uvicorn.error")
    lg.info("header was %s", "AIzaSyREDACTMEREDACTMEREDACTME12345")
    f = main.RedactKeys()
    rec = logging.LogRecord("x", logging.INFO, "", 0, "k=%s", ("AIzaSyREDACTMEREDACTMEREDACTME12345",), None)
    f.filter(rec)
    assert "AIza" not in rec.getMessage()


# --- Gemini client with a fake SDK: no network, no real key -------------------------------------------
class _Resp:
    def __init__(self, text, tin=1000, tout=50):
        self.text = text
        self.usage_metadata = type("U", (), {"prompt_token_count": tin, "candidates_token_count": tout})()


class _FakeModels:
    def __init__(self, text):
        self.text, self.calls = text, []

    def generate_content(self, model, contents, config=None):
        self.calls.append((model, contents))
        return _Resp(self.text)

    def get(self, model):
        return {"name": model}


class _FakeSDK:
    def __init__(self, text):
        self.models = _FakeModels(text)


def test_gemini_verify_parses_batches_and_counts_cost():
    sdk = _FakeSDK('```json\n[{"i":0,"confirmed":true,"confidence":0.9,"description":"Hair changes. More.","severity":"critical"},'
                   '{"i":1,"confirmed":false,"confidence":0.2,"description":"fine","severity":"minor"}]\n```')
    g = GeminiVisionClient("AIzaFAKEFAKEFAKEFAKEFAKEFAKE1234", sdk=sdk)
    mk = lambda: EvidencePacket(Candidate(t=1, category="continuity", detector="d", hint="h"), [], "ctx")
    usage = Usage()
    out = g.verify([mk(), mk()], usage)
    assert [v.confirmed for v in out] == [True, False] and out[0].severity == "critical"
    assert usage.calls == 1 and usage.tokens_in == 1000 and usage.cost_usd > 0


def test_gemini_bad_json_degrades_to_unconfirmed():
    g = GeminiVisionClient("AIzaFAKEFAKEFAKEFAKEFAKEFAKE1234", sdk=_FakeSDK("sorry, I cannot"))
    mk = lambda: EvidencePacket(Candidate(t=1, category="continuity", detector="d", hint="h"), [], "")
    assert [v.confirmed for v in g.verify([mk()], Usage())] == [False]
