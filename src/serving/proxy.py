"""Inline reverse proxy: nginx (+ModSecurity) -> this proxy -> app.

Unlike nginx auth_request it sees the request BODY (POST/JSON payloads) and the app's RESPONSE
(login success/failure for brute-force), and every request it inspects is captured by the ML service.

    WAF_UPSTREAM=http://127.0.0.1:8080 python -m uvicorn src.serving.proxy:app --host 127.0.0.1 --port 5001
    env WAF_URL (default http://127.0.0.1:5000) = the ML service (src.serving.app)
"""
import os

import httpx
from fastapi import FastAPI, Request, Response

from src.config import load_config

LOGIN_PATHS = set(load_config("model_config")["serving"]["login_paths"])
MAX_FIELD = 60_000  # within InspectRequest limits; the model itself reads only the first 4096 chars
HOP_REQ = {"connection", "keep-alive", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
           "content-length", "accept-encoding"}
HOP_RESP = {"connection", "keep-alive", "proxy-authenticate", "te", "trailer", "transfer-encoding", "upgrade",
            "content-length", "content-encoding"}  # httpx already decoded the body
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

client = httpx.AsyncClient(timeout=30, follow_redirects=False)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)  # every path belongs to the app behind us


def login_succeeded(resp: httpx.Response) -> bool:
    # shortcut: DVWA answers 302 -> index.php (ok) / login.php (fail); Juice Shop 200 / 401. Adjust for other apps.
    if resp.status_code in (401, 403):
        return False
    if resp.is_redirect:
        return "login" not in resp.headers.get("location", "").lower()
    return resp.is_success


@app.api_route("/{_:path}", methods=METHODS)
async def proxy(request: Request, _: str):
    waf = os.environ.get("WAF_URL", "http://127.0.0.1:5000")
    upstream = os.environ["WAF_UPSTREAM"]
    raw_path = request.scope["raw_path"].decode("latin-1")  # keep %-encoding: the model was trained on raw URIs
    query = request.url.query
    body = await request.body()
    # X-Real-IP is trusted only because this proxy listens on localhost behind nginx
    ip = request.headers.get("x-real-ip") or request.client.host
    try:
        r = await client.post(f"{waf}/v1/inspect", json={
            "ip": ip, "method": request.method, "path": raw_path, "query": query[:MAX_FIELD],
            "body": body[:MAX_FIELD].decode("utf-8", "replace"),
            "headers": dict(request.headers), "cookies": dict(request.cookies)})
        r.raise_for_status()
        v = r.json()
    except (httpx.HTTPError, ValueError):
        return Response("WAF unavailable\n", 503, media_type="text/plain")  # fail closed
    if v["action"] == "block":
        return Response(f"Request blocked by ML-WAF ({v['reason']})\n", 403, media_type="text/plain",
                        headers={"X-WAF-Action": "block", "X-WAF-Reason": v["reason"]})

    headers = [(k, val) for k, val in request.headers.items() if k.lower() not in HOP_REQ]
    try:
        up = await client.request(request.method, upstream + raw_path + (f"?{query}" if query else ""),
                                  headers=headers, content=body)
    except httpx.HTTPError:
        return Response("Upstream unavailable\n", 502, media_type="text/plain")

    if request.method == "POST" and raw_path in LOGIN_PATHS:
        try:
            await client.post(f"{waf}/v1/login-result", json={"ip": ip, "success": login_succeeded(up)})
        except httpx.HTTPError:
            pass  # only sharpens brute-force stats; never fail the user's request over it

    resp = Response(up.content, up.status_code)
    resp.raw_headers = [(k.encode("latin-1"), val.encode("latin-1"))  # multi_items keeps every Set-Cookie
                        for k, val in up.headers.multi_items() if k.lower() not in HOP_RESP]
    resp.raw_headers += [(b"content-length", str(len(up.content)).encode()), (b"x-waf-action", b"allow")]
    return resp
