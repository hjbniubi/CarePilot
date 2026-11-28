"""API 安全组件：管理接口鉴权、Redis 按用户/IP 限流。"""
import hmac
import os
from typing import Any, Callable, Optional

from fastapi import Header, HTTPException, Request


async def verify_admin_key(x_api_key: str = Header(default="")) -> None:
    """
    校验管理接口的 X-API-Key。
    未配置 CAREPILOT_ADMIN_API_KEY 时放行（方便本地开发与无鉴权单测）；
    配置后强制校验，防止知识库投毒与评测接口被恶意刷爆。
    """
    expected = os.getenv("CAREPILOT_ADMIN_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")


def make_rate_limiter(
    redis_client_getter: Callable[[], Optional[Any]],
    limit: int = 20,
    window_s: int = 60,
):
    """
    构建基于 Redis 固定窗口计数的 FastAPI 限流依赖。
    - 优先按请求头 X-User-Id 限流，其次按客户端 IP
    - Redis 不可用或异常时降级放行（fail-open），避免阻塞主链路
    """

    async def rate_limit(request: Request) -> None:
        redis_client = redis_client_getter()
        if redis_client is None:
            return

        client_id = (
            request.headers.get("X-User-Id")
            or (request.client.host if request.client else "unknown")
        )
        key = f"rl:{request.url.path}:{client_id}"
        try:
            count = await redis_client.incr(key)
            if count == 1:
                await redis_client.expire(key, window_s)
            if count > limit:
                raise HTTPException(
                    status_code=429,
                    detail=f"请求过于频繁，请 {window_s} 秒后再试",
                )
        except HTTPException:
            raise
        except Exception:
            return

    return rate_limit
