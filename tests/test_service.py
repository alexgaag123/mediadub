from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from media_dub.common import database as db
from media_dub.service import health, router
from media_dub.service.dependencies import get_db
from media_dub.service.main import app

LOGIN = {"username": "team", "password": "test-password"}
SECRET = "test-only-signing-key-not-for-production"


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    db.Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


@pytest.fixture
def client(session, monkeypatch):
    monkeypatch.setenv("API_USERNAME", LOGIN["username"])
    monkeypatch.setenv("API_PASSWORD", LOGIN["password"])
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: session)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def auth(client):
    token = client.post("/token", json=LOGIN).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_login_issues_one_hour_token(client):
    response = client.post("/token", json=LOGIN)
    assert response.status_code == 200
    token = response.json()
    assert token["token_type"] == "bearer"
    claims = jwt.decode(token["access_token"], SECRET, algorithms=["HS256"])
    assert claims["sub"] == LOGIN["username"]
    assert claims["exp"] - claims["iat"] == token["expires_in"] == 3600


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert "Cohere" in response.json()["description"]


@pytest.mark.parametrize("field", ["username", "password"])
def test_login_rejects_bad_credentials(client, field):
    response = client.post("/token", json={**LOGIN, field: "wrong"})
    assert response.status_code == 401


def test_login_requires_credentials(client):
    assert client.post("/token", json={}).status_code == 422


def test_login_requires_signing_key(client, monkeypatch):
    monkeypatch.delenv("JWT_SECRET")
    assert client.post("/token", json=LOGIN).status_code == 503


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/history"),
        ("DELETE", "/history"),
        ("POST", "/forward"),
        ("GET", "/jobs/1/result"),
    ],
)
def test_auth_required(client, method, path):
    response = client.request(method, path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "subject, lifetime, key",
    [
        pytest.param("team", -60, SECRET, id="expired"),
        pytest.param("team", None, SECRET, id="missing-expiry"),
        pytest.param("other", 60, SECRET, id="wrong-user"),
        pytest.param("team", 60, "wrong-signing-key-for-tests-only", id="wrong-signature"),
    ],
)
def test_invalid_token(client, subject, lifetime, key):
    claims = {"sub": subject}
    if lifetime is not None:
        claims["exp"] = datetime.now(UTC) + timedelta(seconds=lifetime)
    token = jwt.encode(claims, key, algorithm="HS256")
    response = client.get("/history", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


@pytest.fixture
def submit(monkeypatch):
    submit = Mock(return_value=42)
    monkeypatch.setattr(router.workflow, "submit_file_for_dub", submit)
    return submit


def test_forward_requires_file(client, auth, submit):
    assert client.post("/forward", headers=auth).status_code == 422
    submit.assert_not_called()


@pytest.mark.parametrize(
    "filename, mime", [("sample.mp3", "audio/wav"), ("sample.wav", "audio/mpeg")]
)
def test_forward_rejects_non_wav(client, auth, submit, filename, mime):
    files = {"file": (filename, b"audio", mime)}
    assert client.post("/forward", headers=auth, files=files).status_code == 400
    submit.assert_not_called()


def test_forward_submits_audio(client, auth, submit, session):
    files = {"file": ("sample.wav", b"audio", "audio/wav")}
    response = client.post("/forward", headers=auth, files=files)
    assert response.status_code == 200
    assert response.json() == {"status": "success", "job_id": 42}
    submit.assert_called_once_with(session, b"audio")


def test_pending_job_has_no_result(client, auth, session):
    job_id = db.insert_job(session)
    assert client.get(f"/jobs/{job_id}/result", headers=auth).status_code == 409


def test_unknown_job_returns_not_found(client, auth):
    assert client.get("/jobs/1/result", headers=auth).status_code == 404


def test_history_filters_and_paginates_newest_first(client, auth, session):
    submitted = datetime(2026, 1, 1, tzinfo=UTC)
    first = db.Job(status=db.WorkStatus.FINISHED, submited_at=submitted)
    last = db.Job(status=db.WorkStatus.FINISHED, submited_at=submitted)
    session.add_all([first, db.Job(status=db.WorkStatus.FAILED), last])
    session.flush()

    assert client.get("/history", headers=auth).json()["total"] == 3
    for offset, expected in enumerate([[last.id], [first.id], []]):
        params = {"status": "finished", "limit": 1, "offset": offset}
        page = client.get("/history", headers=auth, params=params).json()
        assert page["total"] == 2
        assert [item["job_id"] for item in page["items"]] == expected


def test_history_reports_duration_and_segment_count(client, auth, session):
    start = datetime.now(UTC)
    job = db.Job(
        status=db.WorkStatus.FINISHED, submited_at=start, finished_at=start + timedelta(seconds=5)
    )
    session.add(job)
    session.flush()
    db.insert_segment(session, job.id, 0, 1000)
    (item,) = client.get("/history", headers=auth).json()["items"]
    assert item["status"] == "finished"
    assert item["segments_count"] == 1
    assert item["processing_time"] == 5


@pytest.mark.parametrize("query", ["status=bad", "limit=0", "limit=101", "offset=-1"])
def test_history_rejects_invalid_query(client, auth, query):
    assert client.get(f"/history?{query}", headers=auth).status_code == 422


def test_delete_history(client, auth, session):
    db.insert_job(session)
    assert client.delete("/history", headers=auth).status_code == 200
    assert client.get("/history", headers=auth).json() == {"total": 0, "items": []}


@pytest.mark.parametrize("down", [None, "postgres", "rabbitmq", "minio"])
def test_health(client, monkeypatch, down):
    def fail():
        raise ConnectionError("private connection details")

    def ok():
        pass

    monkeypatch.setattr(health, "check_database", fail if down == "postgres" else ok)
    monkeypatch.setattr(health, "check_broker", fail if down == "rabbitmq" else ok)
    monkeypatch.setattr(health, "check_storage", fail if down == "minio" else ok)
    response = client.get("/health")
    assert response.status_code == (503 if down else 200)
    assert response.json() == {
        "postgres": down != "postgres",
        "rabbitmq": down != "rabbitmq",
        "minio": down != "minio",
    }


def test_job_counts_and_http_latency(client, session, monkeypatch):
    for status in db.WorkStatus:
        db.insert_job(session, status)

    monkeypatch.setattr(router.metrics, "REQUEST_LATENCIES_MS", [10.0, 20.0])
    monkeypatch.setattr(router.reports, "stage_stats", lambda session: {})
    result = client.get("/stats").json()
    assert result["total_jobs"] == 4
    assert result["finished_jobs"] == result["failed_jobs"] == 1
    assert result["p95_latency_ms"] == 19.5
