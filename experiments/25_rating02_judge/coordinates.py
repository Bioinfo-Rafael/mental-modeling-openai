"""Match the ten archived episodes to the screen and select aircraft positions."""
import csv
import math

SCENARIOS = {
    "E01": "No07_B06", "E02": "No21_A04", "E03": "No02_B05", "E04": "No09_A06", "E05": "No04_B01",
    "E06": "No03_B07", "E07": "No06_B04", "E08": "No16_A07", "E09": "No11_A08", "E10": "No13_A12",
}
AXES = ("north_m", "east_m", "up_m")


def read_tracks(root, episode):
    path = root / SCENARIOS[episode["id"]] / "trajectory.csv"
    series = episode["series"]["aircraft"]
    n = episode["last_step"] + 1
    tracks = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            uid, step = row["uid"], int(row["step"])
            if uid not in series or not 0 <= step < n or (uid, step) in seen:
                raise ValueError(f"{path}: unexpected aircraft or step: {uid}, {step}")
            seen.add((uid, step))
            live = int(row["alive"])
            if live != series[uid]["alive"][step]:
                raise ValueError(f"{path}: alive flag differs from the screen at {uid}, {step}")
            if not live:
                continue
            if not math.isclose(float(row["alt_m"]), series[uid]["altitude"][step], abs_tol=0.1):
                raise ValueError(f"{path}: altitude differs from the screen at {uid}, {step}")
            position = [float(row[axis]) for axis in AXES]
            if not all(map(math.isfinite, position)):
                raise ValueError(f"{path}: missing position at {uid}, {step}")
            if uid not in tracks:
                tracks[uid] = [None] * n
            tracks[uid][step] = position
    if any((uid, t) not in seen for uid, data in series.items() for t, live in enumerate(data["alive"]) if live):
        raise ValueError(f"{path}: missing aircraft steps")
    return tracks


def material(ep, event, tracks):
    t = event["step"]
    first, last = max(0, t - 100), min(ep["last_step"], t + 100)
    return {
        "intent": event["output"]["intent"], "aircraft": event["target"], "step": t,
        "step_seconds": ep["step_seconds"], "axes": AXES, "first_step": first, "last_step": last,
        "positions": {uid: track[first:last + 1] for uid, track in tracks.items()},
        "followup_last_step": min(last, event["future"]["last_step"]) if event["future"] else t,
    }
