"""Per-IP behaviour features for brute-force detection (shared by synthetic data, training, serving)."""
import statistics

BF_FEATURES = ["n_req", "n_login", "fail_ratio", "n_users", "mean_gap", "std_gap"]


def bf_features(events, window_sec: float = 60) -> list[float]:
    """events: iterable of [ts, is_login, failed, username, ...] inside one window."""
    logins = [e for e in events if e[1]]
    n_login = len(logins)
    ts = sorted(e[0] for e in logins)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    return [
        len(events),
        n_login,
        sum(1 for e in logins if e[2]) / n_login if n_login else 0.0,
        len({e[3] for e in logins}),
        statistics.mean(gaps) if gaps else window_sec,
        statistics.pstdev(gaps) if len(gaps) > 1 else window_sec,
    ]
