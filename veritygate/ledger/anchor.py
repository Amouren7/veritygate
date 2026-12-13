"""External anchor files for offline ledger verification.

An anchor makes a ledger head independently checkable: :func:`build_anchor`
exports the event log to ``ledger.jsonl`` and writes ``anchor.json`` next to it
with the chain head, the event counters and the SHA-256 of the exported bytes.
Someone who receives the two files can verify them without the original
database and without trusting the sender.

:func:`verify_anchor` recomputes every ``chain_hash``, every ``prev_hash`` link,
the genesis link, the sequence order, the counters, the final head hash and the
export digest. It never raises: missing or malformed input is reported through
the ``errors`` list of the returned dictionary.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from veritygate.errors import LedgerError
from veritygate.models import (
    EVENT_PREDICTION,
    EVENT_VERIFICATION,
    GENESIS_HASH,
    chain_hash,
    iso_now,
)

__all__ = [
    "ANCHOR_FILE",
    "ANCHOR_SCHEMA_VERSION",
    "CHAIN_ALGORITHM",
    "EXPORT_FILE",
    "build_anchor",
    "verify_anchor",
]

ANCHOR_SCHEMA_VERSION = 1
ANCHOR_FILE = "anchor.json"
EXPORT_FILE = "ledger.jsonl"
CHAIN_ALGORITHM = (
    "sha256(prev_hash + newline + event_type + newline + canonical_json(payload))"
)


def build_anchor(ledger: Any, directory: str | Path) -> dict[str, Any]:
    """Export ``ledger`` into ``directory`` and write the ``anchor.json`` sidecar.

    The export is written first and the anchor describes exactly those bytes, so
    the pair stays internally consistent even if another process appends to the
    ledger afterwards. Returns the anchor dictionary that was written.

    Raises :class:`~veritygate.errors.LedgerError` when the directory or files
    cannot be written, or when the ledger export cannot be read back.
    """
    if ledger is None or not hasattr(ledger, "export_jsonl"):
        raise TypeError("build_anchor requires a ledger exposing export_jsonl()")
    target = Path(directory).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LedgerError(f"cannot create anchor directory {target}: {exc}") from exc
    export_path = target / EXPORT_FILE
    line_count = int(ledger.export_jsonl(export_path))
    try:
        export_bytes = export_path.read_bytes()
    except OSError as exc:
        raise LedgerError(f"cannot read the ledger export {export_path}: {exc}") from exc

    try:
        text = export_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:  # pragma: no cover - export is always UTF-8
        raise LedgerError(f"the ledger export is not valid UTF-8: {exc}") from exc

    event_count = 0
    prediction_count = 0
    verification_count = 0
    head_hash = GENESIS_HASH
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:  # pragma: no cover - export is always valid JSON
            raise LedgerError(f"the ledger export is not valid JSON: {exc}") from exc
        event_count += 1
        if record.get("event_type") == EVENT_PREDICTION:
            prediction_count += 1
        elif record.get("event_type") == EVENT_VERIFICATION:
            verification_count += 1
        head_hash = str(record.get("record_hash", head_hash))
    if event_count != line_count:  # pragma: no cover - guards a concurrent write
        raise LedgerError("the ledger export changed while the anchor was being built")

    anchor = {
        "schema_version": ANCHOR_SCHEMA_VERSION,
        "created_at": iso_now(),
        "event_count": event_count,
        "prediction_count": prediction_count,
        "verification_count": verification_count,
        "head_hash": head_hash,
        "genesis_hash": GENESIS_HASH,
        "chain_algorithm": CHAIN_ALGORITHM,
        "export_file": EXPORT_FILE,
        "export_sha256": hashlib.sha256(export_bytes).hexdigest(),
        "export_bytes": len(export_bytes),
    }
    try:
        (target / ANCHOR_FILE).write_text(
            json.dumps(anchor, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    except OSError as exc:
        raise LedgerError(f"cannot write the anchor file in {target}: {exc}") from exc
    return anchor


def verify_anchor(anchor_path: str | Path, export_path: str | Path) -> dict[str, Any]:
    """Verify an anchor and its export offline; never raises.

    Returns ``{"ok", "errors", "event_count", "prediction_count",
    "verification_count", "head_hash", "export_sha256"}``. Missing files,
    malformed JSON and any chain or digest mismatch are reported as errors with
    ``ok=False`` instead of raising.
    """
    result: dict[str, Any] = {
        "ok": False,
        "errors": [],
        "event_count": 0,
        "prediction_count": 0,
        "verification_count": 0,
        "head_hash": None,
        "export_sha256": None,
    }
    try:
        _verify_anchor_into(
            result,
            Path(anchor_path).expanduser(),
            Path(export_path).expanduser(),
        )
    except Exception as exc:  # defensive: verification must never raise
        result["errors"].append(f"anchor verification failed: {exc}")
    result["ok"] = not result["errors"]
    return result


def _verify_anchor_into(
    result: dict[str, Any],
    anchor_path: Path,
    export_path: Path,
) -> None:
    """Populate ``result`` from the anchor file and the export file."""
    errors: list[str] = result["errors"]
    anchor = _read_anchor(anchor_path, errors)
    export_bytes = _read_export(export_path, errors)

    if export_bytes is not None:
        digest = hashlib.sha256(export_bytes).hexdigest()
        result["export_sha256"] = digest
        if anchor is not None:
            if anchor.get("export_sha256") != digest:
                errors.append("export sha256 does not match the anchor")
            if anchor.get("export_bytes") != len(export_bytes):
                errors.append(
                    f"export size {len(export_bytes)} does not match the anchor "
                    f"({anchor.get('export_bytes')!r})"
                )
        records = _parse_export(export_bytes, errors)
        result.update(_recompute_chain(records, errors))

    if anchor is not None:
        _check_anchor_header(anchor, errors)
        if export_bytes is not None:
            _check_anchor_against_chain(anchor, result, errors)


def _read_anchor(path: Path, errors: list[str]) -> dict[str, Any] | None:
    """Read and parse the anchor JSON, recording an error on failure."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        errors.append(f"anchor file not found: {path}")
        return None
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"cannot read anchor file {path}: {exc}")
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        errors.append(f"anchor file is not valid JSON: {exc}")
        return None
    if not isinstance(parsed, dict):
        errors.append("anchor file is not a JSON object")
        return None
    return parsed


def _read_export(path: Path, errors: list[str]) -> bytes | None:
    """Read the export bytes, recording an error on failure."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        errors.append(f"export file not found: {path}")
    except OSError as exc:
        errors.append(f"cannot read export file {path}: {exc}")
    return None


def _parse_export(export_bytes: bytes, errors: list[str]) -> list[dict[str, Any]]:
    """Split the export into JSON objects, recording malformed lines."""
    try:
        text = export_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"export file is not valid UTF-8: {exc}")
        return []
    records: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            errors.append(f"export line {number} is empty")
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            errors.append(f"export line {number} is not valid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"export line {number} is not a JSON object")
            continue
        records.append(record)
    return records


def _recompute_chain(
    records: list[dict[str, Any]], errors: list[str]
) -> dict[str, Any]:
    """Recompute the chain over exported records and return its counters."""
    expected_prev = GENESIS_HASH
    head_hash = GENESIS_HASH
    prediction_count = 0
    verification_count = 0
    seen_ids: set[str] = set()
    seen_seqs: set[int] = set()
    previous_seq: int | None = None
    for index, record in enumerate(records, start=1):
        seq = record.get("seq")
        event_type = record.get("event_type")
        event_id = record.get("event_id")
        prev_hash = record.get("prev_hash")
        record_hash = record.get("record_hash")
        payload = record.get("payload")

        if isinstance(seq, bool) or not isinstance(seq, int):
            errors.append(f"export line {index} has no integer seq")
            continue
        if seq in seen_seqs:
            errors.append(f"export line {index} duplicates seq {seq}")
        seen_seqs.add(seq)
        if previous_seq is not None and seq <= previous_seq:
            errors.append(f"export line {index} is out of sequence order")
        previous_seq = seq

        if not isinstance(event_id, str) or not event_id:
            errors.append(f"export line {index} has no event_id")
        elif event_id in seen_ids:
            errors.append(f"export line {index} duplicates event_id {event_id!r}")
        else:
            seen_ids.add(event_id)

        if not isinstance(prev_hash, str) or not isinstance(record_hash, str):
            errors.append(f"export line {index} has no hash fields")
            continue
        if not isinstance(payload, dict):
            errors.append(f"export line {index} payload is not a JSON object")
            continue

        if index == 1:
            if prev_hash != GENESIS_HASH:
                errors.append("the first event does not start at the genesis hash")
        elif prev_hash != expected_prev:
            errors.append(
                f"export line {index} prev_hash does not link to the previous event"
            )

        try:
            recomputed: str | None = chain_hash(str(prev_hash), str(event_type), payload)
        except (TypeError, ValueError) as exc:
            recomputed = None
            errors.append(f"export line {index} record_hash cannot be recomputed: {exc}")
        if recomputed is not None and recomputed != record_hash:
            errors.append(f"export line {index} record_hash does not match the payload")

        if event_type == EVENT_PREDICTION:
            prediction_count += 1
        elif event_type == EVENT_VERIFICATION:
            verification_count += 1
        else:
            errors.append(f"export line {index} has unknown event_type {event_type!r}")

        expected_prev = record_hash
        head_hash = record_hash

    return {
        "event_count": len(records),
        "prediction_count": prediction_count,
        "verification_count": verification_count,
        "head_hash": head_hash,
    }


def _check_anchor_header(anchor: dict[str, Any], errors: list[str]) -> None:
    """Validate the self-describing fields of the anchor."""
    if anchor.get("schema_version") != ANCHOR_SCHEMA_VERSION:
        errors.append(
            f"anchor schema_version {anchor.get('schema_version')!r} is not "
            f"{ANCHOR_SCHEMA_VERSION}"
        )
    if anchor.get("genesis_hash") != GENESIS_HASH:
        errors.append("anchor genesis_hash is not the expected 64-zero genesis hash")
    if not isinstance(anchor.get("chain_algorithm"), str) or not anchor.get(
        "chain_algorithm"
    ):
        errors.append("anchor chain_algorithm is missing")
    if not isinstance(anchor.get("created_at"), str) or not anchor.get("created_at"):
        errors.append("anchor created_at is missing")
    if anchor.get("export_file") != EXPORT_FILE:
        errors.append(
            f"anchor export_file {anchor.get('export_file')!r} is not {EXPORT_FILE!r}"
        )


def _check_anchor_against_chain(
    anchor: dict[str, Any], result: dict[str, Any], errors: list[str]
) -> None:
    """Compare the anchor counters and head with the recomputed chain."""
    if anchor.get("event_count") != result["event_count"]:
        errors.append(
            f"anchor event_count {anchor.get('event_count')!r} does not match the "
            f"export ({result['event_count']})"
        )
    if anchor.get("prediction_count") != result["prediction_count"]:
        errors.append(
            f"anchor prediction_count {anchor.get('prediction_count')!r} does not "
            f"match the export ({result['prediction_count']})"
        )
    if anchor.get("verification_count") != result["verification_count"]:
        errors.append(
            f"anchor verification_count {anchor.get('verification_count')!r} does not "
            f"match the export ({result['verification_count']})"
        )
    if anchor.get("head_hash") != result["head_hash"]:
        errors.append("anchor head_hash does not match the recomputed chain head")
