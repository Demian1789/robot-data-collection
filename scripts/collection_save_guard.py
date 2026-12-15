"""Shared minimum recording duration for operator-triggered collection saves."""
# ruff: noqa: RUF001

import math

MIN_EPISODE_SAVE_S = 3.0


def can_save_episode(duration_s, *, notify=print):
    """Ignore an early save immediately; never queue it for later execution."""
    if math.isfinite(duration_s) and duration_s >= MIN_EPISODE_SAVE_S:
        return True
    notify(f"保存已忽略：本条 {duration_s:.2f} 秒，需至少 {MIN_EPISODE_SAVE_S:g} 秒；请在录满时长后重新按保存。")
    return False
