"""Publish whole QA reports and retire the previous verdict when a check starts."""
from contextlib import contextmanager
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import tempfile
import time


def report_path(value):
    """Paths in shared output are relative to the avatar workspace, not the host."""
    if not value:
        return value
    name = os.fsdecode(value)
    if os.name != "nt" and PureWindowsPath(name).drive:
        return PureWindowsPath(name).name
    path = Path(os.path.abspath(name))
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.name


def diagnostic(error):
    if isinstance(error, OSError) and error.filename:
        return f"{error.strerror or type(error).__name__}: {report_path(error.filename)}"
    # Pillow may embed a quoted filename in the message rather than error.filename.
    return re.sub(r"""(["'])([A-Za-z]:[\\/]|/|\\\\)([^"'\n]*)\1""",
                  lambda m: m[1] + report_path(m[2] + m[3]) + m[1], str(error))


def write_json(path, payload, *, ensure_ascii=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                      suffix=".tmp", delete=False)
    try:
        with tmp:
            json.dump(payload, tmp, indent=2, allow_nan=False, ensure_ascii=ensure_ascii)
        for attempt in range(8):
            try:
                os.replace(tmp.name, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.02 + 0.005 * attempt)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def report_outputs(*paths, inputs=(), ensure_ascii=True):
    targets = list(dict.fromkeys(Path(p) for p in paths if p))
    sources = {Path(p).resolve() for p in inputs if p}
    if any(path.resolve() in sources for path in targets):
        print("ERROR: QA report destination must be distinct from its inputs", file=sys.stderr)
        raise SystemExit(2)

    committed = False

    def publish(payload):
        nonlocal committed
        for path in targets:
            write_json(path, payload, ensure_ascii=ensure_ascii)
        committed = True

    for path in targets:
        if path.exists():
            write_json(path, {"status": "RUNNING"})
    try:
        yield publish
    except BaseException as exc:
        # A completed check can exit 1 for a genuine FAIL. Keep that verdict.
        if not committed and not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            cause = exc.__context__ if isinstance(exc, SystemExit) else exc
            message = diagnostic(cause) if cause else "Check did not complete; see the command output."
            publish({"status": "ERROR", "failures": [message], "warnings": []})
        raise
