import json
import pytest
from fastapi.testclient import TestClient

from reference_agent.service.protected import create_app


@pytest.mark.parametrize("config", [None, "", " , \t, "])
def test_refuses_to_start_without_a_key(monkeypatch, config):
    if config is None:
        monkeypatch.delenv("VALID_API_KEYS", raising=False)
    else:
        monkeypatch.setenv("VALID_API_KEYS", config)
    with pytest.raises(RuntimeError, match="VALID_API_KEYS"):
        create_app()


@pytest.mark.parametrize("path", ["/chat", "/stream"])
def test_only_configured_keys_reach_agent(monkeypatch, path):
    monkeypatch.delenv("AGENT_REAL", raising=False)
    monkeypatch.setenv("VALID_API_KEYS", " , sample-one, sample-two , ")
    with TestClient(create_app()) as client:
        for headers in ({}, {"X-API-Key": ""}, {"X-API-Key": "incorrect"}):
            assert client.post(path, json={"message": "12*8"}, headers=headers).status_code == 401
        response = client.post(path, json={"message": "12*8"}, headers={"X-API-Key": "sample-two"})

    assert response.status_code == 200
    if path == "/chat":
        answer = response.json()["answer"]
    else:
        answer = "".join(
            json.loads(line.removeprefix("data: "))["token"]
            for line in response.text.splitlines()
            if line.startswith("data: ")
        )
    assert answer == "计算结果是 96。"
