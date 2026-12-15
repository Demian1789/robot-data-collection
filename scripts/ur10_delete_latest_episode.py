"""Build and validate a replacement dataset before swapping out its last episode."""

from pathlib import Path
import shutil
import uuid


def delete_latest_episode(dataset):
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.integrity_check import run_dataset_integrity_check

    count = int(dataset.num_episodes)
    if count < 1:
        raise ValueError("dataset has no saved episodes")
    root = Path(dataset.root)
    nonce = uuid.uuid4().hex
    replacement = root.with_name(f"{root.name}.delete-staging-{nonce}")
    backup = root.with_name(f"{root.name}.before-delete-{count}-{nonce}")
    if count > 1:
        rebuilt = delete_episodes(dataset, [count - 1], output_dir=replacement, repo_id=dataset.repo_id)
        rebuilt.finalize()
        report = run_dataset_integrity_check(replacement)
        if not report.get("ok", False):
            raise RuntimeError(f"replacement dataset failed integrity check: {report}")
        if int(rebuilt.num_episodes) != count - 1:
            raise RuntimeError("replacement episode count mismatch")
    else:
        replacement.mkdir()
    # Preserve task contracts in addition to LeRobot's rebuilt metadata.
    for path in root.glob("*.txt"):
        shutil.copy2(path, replacement / path.name)
    for path in (root / "meta").glob("*manifest.json"):
        (replacement / "meta").mkdir(exist_ok=True)
        shutil.copy2(path, replacement / "meta" / path.name)
    root.rename(backup)
    try:
        replacement.rename(root)
    except BaseException:
        backup.rename(root)
        raise
    return count, backup
