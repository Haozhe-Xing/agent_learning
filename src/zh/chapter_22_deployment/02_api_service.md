# 22.2 API 服务化：FastAPI / Flask 封装

> **本节目标**：用 FastAPI 把 Agent 封装成一个**真实返回结果**的 API 服务，而不是"看起来像服务的桩代码"。

---

## 为什么选 FastAPI？

| 特性 | FastAPI | Flask |
|------|---------|-------|
| 异步支持 | ✅ 原生 async | ⚠️ 需要扩展 |
| 类型验证 | ✅ Pydantic 自动验证 | ❌ 需手动 |
| API 文档 | ✅ 自动生成 Swagger | ❌ 需要扩展 |
| 性能 | ⚡ 高性能 | 🏃 中等 |
| 流式响应 | ✅ SSE 原生支持 | ⚠️ 较复杂 |

对于 Agent 服务，FastAPI 的异步支持和流式响应是关键优势。

![Agent API服务分层架构](../svg/chapter_22_deployment_02_api_arch.svg)

---

## 在本地运行带鉴权的 API

在仓库根目录安装共用的参考服务，设置一个仅用于本地练习的临时密钥，并让服务只监听回环地址：

```bash
python -m pip install ./reference-agent
export VALID_API_KEYS='local-lesson-key'
uvicorn reference_agent.service.protected:create_app --factory --host 127.0.0.1 --port 8000
```

另开一个终端发送请求：

```bash
curl --fail-with-body http://127.0.0.1:8000/chat \
  -H 'X-API-Key: local-lesson-key' \
  -H 'Content-Type: application/json' \
  -d '{"message":"12*8"}'
# {"answer":"计算结果是 96。"}
```

答复来自离线模型替身和实际计算器，不是固定占位文字，也无需模型 API Key。[带鉴权的应用工厂](https://github.com/Haozhe-Xing/agent_learning/blob/main/reference-agent/src/reference_agent/service/protected.py)在 `VALID_API_KEYS` 没有任何非空值时拒绝启动。两个接口都需要已配置的密钥；缺少密钥或提供未知密钥时，在运行 Agent 前返回 HTTP 401。请使用这里的工厂入口，而不是其他离线练习用的无鉴权服务。

## FastAPI 在这一过程中做了什么？

1. 应用工厂为两个接口安装同一个鉴权依赖。
2. FastAPI 验证请求体。接口将消息传给参考 Agent 并返回结果。
3. 离线模型替身使这一步可重复。把消息改为 `7*8`，计算结果应随之变为 56。

## SSE 分段返回

使用相同密钥调用 `/stream`：

```bash
curl --fail-with-body -N http://127.0.0.1:8000/stream \
  -H 'X-API-Key: local-lesson-key' \
  -H 'Content-Type: application/json' \
  -d '{"message":"12*8"}'
```

服务先得到完整答案，再以不超过 32 个字符的 SSE 事件回放。按顺序拼接 JSON 的 `token` 字段，保留其中的空白。这里不是模型边生成边输出；两者的区别见[流式响应与并发](./04_streaming_concurrency.md)。浏览器可用支持流式读取的 `fetch` 调用这个 POST 接口，不要把共用服务密钥写进前端代码。

## 部署到真实环境还需要什么？

示例密钥仅供本机练习。正式部署时，在合适的边界做鉴权和限流，启用 HTTPS，妥善管理并轮换密钥，按实际客户端配置 CORS。日志记录请求 ID 与耗时，不记录密钥；设置连接与执行超时，向客户端返回结构化错误，而不是内部异常。

## 小结

把请求验证、鉴权、Agent 执行和分段返回各自分清。先用离线结果验证流程，再接入真实模型并验证同样的访问约束。
