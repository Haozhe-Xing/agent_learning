"""A small teaching ledger. One shared instance for local threads or one Redis key."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from threading import Lock


@dataclass
class BudgetConfig:
    per_request_limit: int = 8192
    per_session_limit: int = 32768
    per_user_daily_limit: int = 100000
    global_daily_limit: int = 10000000
    warn_threshold: float = 0.8


class TokenBudgetManager:
    key = "classroom:token-ledger"

    def __init__(self, redis_client=None, config=None, clock=None):
        self.redis = redis_client
        self.config = config or BudgetConfig()
        self.clock = clock or (lambda: datetime.now(timezone.utc).date().isoformat())
        self.lock = Lock()
        self.local = {"used": {}, "reservations": {}}

    def _atomic(self, update):
        if self.redis is None:
            with self.lock:
                return update(self.local)
        from redis.exceptions import WatchError
        for _ in range(8):
            with self.redis.pipeline() as pipe:
                try:
                    pipe.watch(self.key)
                    data = json.loads(pipe.get(self.key) or '{"used":{},"reservations":{}}')
                    result = update(data)
                    pipe.multi()
                    pipe.set(self.key, json.dumps(data))
                    pipe.execute()
                    return result
                except WatchError:
                    continue  # read again and recompute all limits
        raise RuntimeError("Busy ledger, no authorization")

    def check_and_reserve(self, user_id, session_id, estimated_tokens, request_id):
        if type(estimated_tokens) is not int or estimated_tokens <= 0:
            raise ValueError("Invalid estimate")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Expected a stable request ID")
        day = self.clock()
        c = self.config
        caps = {json.dumps(["session", user_id, session_id]): c.per_session_limit,
                json.dumps(["user", user_id, day]): c.per_user_daily_limit,
                json.dumps(["global", day]): c.global_daily_limit}

        def reserve(data):
            used, records = data["used"], data["reservations"]
            if request_id in records:
                return False, "Duplicate request"
            if estimated_tokens > c.per_request_limit:
                return False, "Request too large"
            if any(used.get(k, 0) + estimated_tokens > cap for k, cap in caps.items()):
                return False, "Insufficient balance"
            for k in caps:
                used[k] = used.get(k, 0) + estimated_tokens
            records[request_id] = dict(keys=list(caps), day=day, estimate=estimated_tokens,
                                       actual=None)
            return True, request_id

        return self._atomic(reserve)

    def record_actual_usage(self, request_id, actual_tokens):
        if type(actual_tokens) is not int or actual_tokens < 0:
            raise ValueError("Invalid usage")

        def settle(data):
            r = data["reservations"][request_id]
            if r["actual"] is not None:
                if r["actual"] != actual_tokens:
                    raise ValueError("Conflicting settlement")
                return r["day"]
            for key in r["keys"]:
                data["used"][key] += actual_tokens - r["estimate"]
            r["actual"] = actual_tokens
            return r["day"]

        return self._atomic(settle)

    def get_usage_report(self, user_id):
        key = json.dumps(["user", user_id, self.clock()])
        used = self._atomic(lambda data: data["used"].get(key, 0))
        limit = self.config.per_user_daily_limit
        return dict(user_id=user_id, daily_used=used, daily_limit=limit,
                    remaining=limit-used, warning=used >= limit*self.config.warn_threshold,
                    usage_percent=round(used/limit*100, 1) if limit else None)
