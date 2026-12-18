# 22.2 API Service Wrapping: FastAPI / Flask

> **Section Goal**: Learn how to wrap an Agent as a usable API service using FastAPI.

---

## Why Choose FastAPI?

| Feature | FastAPI | Flask |
|---------|---------|-------|
| Async support | ✅ Native async | ⚠️ Requires extension |
| Type validation | ✅ Pydantic auto-validation | ❌ Manual required |
| API documentation | ✅ Auto-generated Swagger | ❌ Requires extension |
| Performance | ⚡ High performance | 🏃 Moderate |
| Streaming responses | ✅ Native SSE support | ⚠️ More complex |

For Agent services, FastAPI's async support and streaming responses are key advantages.

![Agent API Service Layered Architecture](../svg/chapter_22_deployment_02_api_arch.svg)

---

## Run a protected API locally

From the repository root, install the shared reference service, choose a temporary local teaching key, and bind the server to the loopback interface:

```bash
python -m pip install ./reference-agent
export VALID_API_KEYS='local-lesson-key'
uvicorn reference_agent.service.protected:create_app --factory --host 127.0.0.1 --port 8000
```

In a second terminal, send a request:

```bash
curl --fail-with-body http://127.0.0.1:8000/chat \
  -H 'X-API-Key: local-lesson-key' \
  -H 'Content-Type: application/json' \
  -d '{"message":"12*8"}'
# {"answer":"计算结果是 96。"}
```

The reply comes from the offline provider and calculator, not a placeholder. No model API key is needed. The [protected application factory](https://github.com/Haozhe-Xing/agent_learning/blob/main/reference-agent/src/reference_agent/service/protected.py) refuses to start when `VALID_API_KEYS` contains no nonblank value. Both routes require a configured key; missing or unknown keys receive HTTP 401 before the Agent runs. Use the factory shown here, not the separate no-auth service used in the other offline demos.

## What FastAPI does

1. The application factory installs the authentication dependency on both routes.
2. FastAPI validates the request body. The endpoint passes the message to the reference Agent and returns the result.
3. The offline provider makes this trace repeatable. Change the message to `7*8` and the calculated answer should change to 56.

## Streaming Responses (SSE)

Call `/stream` using the same credentials:

```bash
curl --fail-with-body -N http://127.0.0.1:8000/stream \
  -H 'X-API-Key: local-lesson-key' \
  -H 'Content-Type: application/json' \
  -d '{"message":"12*8"}'
```

The service first computes the complete answer, then replays it as SSE events of up to 32 characters. Concatenate the JSON `token` fields, preserving whitespace. This is not incremental generation; see [Streaming and Concurrency](./04_streaming_concurrency.md) for that distinction. To consume this POST endpoint in a browser, use a streaming `fetch` client. Do not embed a shared service key in frontend code.

## What changes for a real deployment?

The key above is disposable, and this example is for loopback use only. For deployment, put authentication and rate limits at an appropriate trust boundary, use HTTPS, manage and rotate secrets, scope CORS to the clients you actually serve, and log request IDs and durations without recording credentials. Set connection and execution deadlines, and give clients structured errors instead of returning internal exceptions.

## Summary

Keep request validation, authentication, Agent execution and streaming separate. Start with the offline response, then verify the same protections when you integrate a real provider.
