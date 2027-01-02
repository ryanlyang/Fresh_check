"""Print a self-contained preflight for an already authenticated sporcsubmit Bash session.

From Fresh_check, pipe this script's stdout to Set-Clipboard. The output includes
the release archive. It contains no credentials and takes no submission flags.
"""

import argparse
import base64
import hashlib
import shlex
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jetclass_embedding_distillation import release  # noqa: E402
from jetclass_embedding_distillation.continuation import PARENT  # noqa: E402


def preflight_text(reuse_from=None):
    """Authenticate destination and payload before running the usual check-only command."""
    expected = release.release_id()
    data = release.archive()
    sha = hashlib.sha256(data).hexdigest()
    command = release.remote_command()
    if reuse_from is not None:
        if reuse_from != PARENT[:16]:
            raise ValueError("Unsupported qualification parent")
        command += " --reuse-from " + reuse_from
    if release.release_id() != expected or f"--expected {expected}" not in command:
        raise RuntimeError("Source changed while packaging. Run the command again.")
    # The login host needs only the standard library for the receiver. The actual
    # package checks run in the campaign interpreter inside a separate subshell.
    receiver = f"""import base64, hashlib, os, pwd, socket, subprocess, sys
if socket.gethostname().split(".")[0] != "sporcsubmit" or pwd.getpwuid(os.getuid()).pw_name != "ryreu":
    sys.exit("Use the existing ryreu@sporcsubmit login shell.")
blob = base64.b64decode(b"".join(sys.stdin.buffer.read().split()), validate=True)
if len(blob) != {len(data)} or hashlib.sha256(blob).hexdigest() != "{sha}":
    sys.exit("Incomplete paste. No files were written. Copy the whole command again.")
print("Verified {len(data)} bytes for {expected}. Starting check only.", flush=True)
sys.exit(subprocess.run(["bash", "-c", {command!r}], input=blob).returncode)
"""
    tag = "JC_PREFLIGHT_" + expected
    encoded = base64.b64encode(data).decode("ascii")
    lines = [encoded[i : i + 512] for i in range(0, len(encoded), 512)]
    return "\n".join([f"python3 -B -c {shlex.quote(receiver)} <<'{tag}'", *lines, tag])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--reuse-from", choices=(PARENT[:16],))
    print(preflight_text(parser.parse_args().reuse_from))
