from datetime import datetime, timedelta
import json
import os
import urllib.request
from zoneinfo import ZoneInfo

SERVER_TZ = ZoneInfo("Europe/Istanbul")  # UTC+3 year-round, no DST
WEBHOOK_URL = os.environ["DISCORD_WEBHOOK_URL"].rstrip("/")
MESSAGE_ID = os.environ["DISCORD_MESSAGE_ID"].strip()

now = datetime.now(SERVER_TZ)


def next_daily(hour: int, minute: int = 0) -> int:
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return int(target.timestamp())


def next_weekly(weekday: int, hour: int, minute: int = 0) -> int:
    # weekday: Monday=0 ... Sunday=6 (on UTC+3 server clock)
    days_ahead = (weekday - now.weekday()) % 7
    target = (now + timedelta(days=days_ahead)).replace(
        hour=hour, minute=minute, second=0, microsecond=0
    )
    if target <= now:
        target += timedelta(days=7)
    return int(target.timestamp())


def fmt_daily(ts: int) -> str:
    return f"<t:{ts}:t> (<t:{ts}:R>)"


def fmt_weekly(ts: int) -> str:
    return f"<t:{ts}:F> — <t:{ts}:t> (<t:{ts}:R>)"


bdw = sorted(next_daily(h) for h in (2, 13, 19, 23))
chaos = sorted(next_daily(h) for h in (0, 12, 19))
ft_low = sorted(next_daily(h) for h in (9, 19))
ft_high = sorted(next_daily(h) for h in (3, 22))
lunar = sorted(
    next_weekly(wd, h) for wd in (0, 5) for h in (6, 14, 20)
)

description = "\n".join(
    [
        "__**Border Defense War**__",
        *[fmt_daily(ts) for ts in bdw],
        "",
        "__**Chaos**__",
        *[fmt_daily(ts) for ts in chaos],
        "",
        "__**Forgotten Temple (Lv. 46–59)**__",
        *[fmt_daily(ts) for ts in ft_low],
        "",
        "__**Forgotten Temple (Lv. 60+)**__",
        *[fmt_daily(ts) for ts in ft_high],
        "",
        "__***Lunar War (Weekly)***__",
        *[fmt_weekly(ts) for ts in lunar],
    ]
)

payload = {
    "embeds": [
        {
            "title": "Daily & Weekly Carnac Events",
            "description": description,
            "footer": {"text": "TheVeganVirgo • Carnac 1"},
        }
    ]
}

req = urllib.request.Request(
    f"{WEBHOOK_URL}/messages/{MESSAGE_ID}",
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        # Discord requires a descriptive User-Agent and may block clients without one.
        "User-Agent": "DiscordBot (https://github.com/theveganvirgo/carnac-timers, 1.0)",
    },
    method="PATCH",
)
with urllib.request.urlopen(req, timeout=15) as resp:
    assert 200 <= resp.status < 300
