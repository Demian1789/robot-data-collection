"""Load canonical, repository-local configuration for ML task entrypoints."""

from __future__ import annotations

from collections.abc import Mapping, Set
import os
from pathlib import Path
import re
import shlex
import tomllib
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1
_SHELL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConfigError(ValueError):
    """Raised when an ML task config is missing, malformed, or incompatible."""


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            result[key] = _merge(current, value)
        else:
            result[key] = value
    return result


def _require_config_path(path: Path, config_root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(config_root)
    except ValueError as error:
        raise ConfigError(f"config path escapes the project config directory: {resolved}") from error
    return resolved


def _load_with_includes(path: Path, stack: tuple[Path, ...], config_root: Path) -> dict[str, Any]:
    resolved = _require_config_path(path, config_root)
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ConfigError(f"config include cycle: {chain}")
    if not resolved.is_file():
        raise FileNotFoundError(f"config file does not exist: {resolved}")

    try:
        with resolved.open("rb") as stream:
            payload = tomllib.load(stream)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML config {resolved}: {error}") from error

    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise ConfigError(
            f"config document {resolved} uses schema_version={schema_version!r}; expected integer {SCHEMA_VERSION}"
        )
    kind = payload.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ConfigError(f"config document {resolved} must declare a non-empty kind")
    if stack and kind != "common":
        raise ConfigError(f"included config {resolved} must declare kind='common', found {kind!r}")

    includes = payload.pop("include", [])
    if not isinstance(includes, list) or any(not isinstance(item, str) or not item.strip() for item in includes):
        raise ConfigError(f"config include must be a list of non-empty paths: {resolved}")

    merged: dict[str, Any] = {}
    for include in includes:
        include_path = Path(include)
        if not include_path.is_absolute():
            include_path = resolved.parent / include_path
        merged = _merge(merged, _load_with_includes(include_path, (*stack, resolved), config_root))
    return _merge(merged, payload)


def _expand_repo_root(value: Any, repo_root: Path) -> Any:
    if isinstance(value, str):
        token = "{repo_root}"
        if value == token:
            return str(repo_root)
        if value.startswith(f"{token}/"):
            return str(repo_root / value.removeprefix(f"{token}/"))
        return value
    if isinstance(value, list):
        return [_expand_repo_root(item, repo_root) for item in value]
    if isinstance(value, dict):
        return {key: _expand_repo_root(item, repo_root) for key, item in value.items()}
    return value


def load_config(
    path: str | Path,
    *,
    expected_kind: str | None = None,
    repo_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load a config below ``config/``, merging includes before local values."""
    root = Path(repo_root).resolve()
    config_root = (root / "config").resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = root / config_path
    payload = _expand_repo_root(_load_with_includes(config_path, (), config_root), root)

    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise ConfigError(f"config {config_path.resolve()} uses invalid schema_version={schema_version!r}")
    kind = payload.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ConfigError(f"config {config_path.resolve()} must declare a non-empty kind")
    if expected_kind is not None and kind != expected_kind:
        raise ConfigError(f"config {config_path.resolve()} has kind={kind!r}; expected {expected_kind!r}")
    return payload


def load_section(
    path: str | Path,
    section: str,
    *,
    expected_kind: str | None = None,
    allowed_keys: Set[str] | None = None,
    repo_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load one mapping section and optionally reject keys unknown to its consumer."""
    payload = load_config(path, expected_kind=expected_kind, repo_root=repo_root)
    values = payload.get(section)
    if not isinstance(values, dict):
        raise ConfigError(f"config section {section!r} must be a table")
    if allowed_keys is not None:
        unknown = sorted(set(values) - set(allowed_keys))
        if unknown:
            raise ConfigError(f"config section {section!r} contains unsupported keys: {unknown}")
    return dict(values)


def _shell_scalar(value: Any) -> str:
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, str | int | float):
        raise ConfigError(f"shell config values must be scalar or a scalar list, got {type(value).__name__}")
    return shlex.quote(str(value))


def shell_assignments(
    values: Mapping[str, Any],
    *,
    uppercase: bool = False,
    preserve_environment: bool = False,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Render trusted config values as safely quoted Bash assignments."""
    environment = os.environ if environ is None else environ
    lines: list[str] = []
    for source_name, configured_value in values.items():
        name = source_name.upper() if uppercase else source_name
        if not _SHELL_NAME.fullmatch(name):
            raise ConfigError(f"invalid shell variable name derived from config: {name!r}")
        value = (
            environment.get(name, configured_value)
            if preserve_environment and not isinstance(configured_value, list)
            else configured_value
        )
        if isinstance(value, list):
            rendered = " ".join(_shell_scalar(item) for item in value)
            lines.append(f"{name}=({rendered})")
        else:
            lines.append(f"{name}={_shell_scalar(value)}")
    return "\n".join(lines)
