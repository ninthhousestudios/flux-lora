#!/usr/bin/env python3
"""Build and run rsync commands from a RunPod SSH command.

Examples:
  ./runpod-rsync.py --ssh 'ssh root@154.54.102.48 -p 19654 -i ~/.ssh/id_ed25519' \
    --download /workspace/output/ ./output/

  ./runpod-rsync.py --ssh 'ssh root@154.54.102.48 -p 19654 -i ~/.ssh/id_ed25519' \
    --upload ./nhsvedic_style_lora.safetensors /workspace/lora/
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys


def parse_ssh_command(command: str) -> tuple[list[str], str]:
    parts = shlex.split(command)
    if not parts or parts[0] != "ssh":
        raise SystemExit("ERROR: --ssh must start with an ssh command")

    ssh_args: list[str] = []
    destination: str | None = None
    i = 1

    while i < len(parts):
        part = parts[i]

        if part in {"-p", "-i", "-o", "-F", "-J"}:
            if i + 1 >= len(parts):
                raise SystemExit(f"ERROR: {part} is missing its value")
            value = os.path.expanduser(parts[i + 1]) if part == "-i" else parts[i + 1]
            ssh_args.extend([part, value])
            i += 2
            continue

        if part.startswith("-p") and len(part) > 2:
            ssh_args.extend(["-p", part[2:]])
            i += 1
            continue

        if part.startswith("-i") and len(part) > 2:
            ssh_args.extend(["-i", os.path.expanduser(part[2:])])
            i += 1
            continue

        if part.startswith("-"):
            ssh_args.append(part)
            i += 1
            continue

        if destination is None:
            destination = part
            i += 1
            continue

        raise SystemExit(f"ERROR: unexpected extra ssh argument: {part}")

    if destination is None:
        raise SystemExit("ERROR: could not find ssh destination like root@1.2.3.4")

    return ssh_args, destination


def remote_ref(destination: str, path: str) -> str:
    return f"{destination}:{path}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rsync to or from a RunPod using the pod's ssh command."
    )
    parser.add_argument(
        "--ssh",
        required=True,
        help="The ssh command copied from RunPod, quoted as one shell argument.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the rsync command without running it.",
    )

    direction = parser.add_mutually_exclusive_group(required=True)
    direction.add_argument(
        "--download",
        nargs=2,
        metavar=("REMOTE_PATH", "LOCAL_PATH"),
        help="Download from the pod: REMOTE_PATH LOCAL_PATH",
    )
    direction.add_argument(
        "--upload",
        nargs=2,
        metavar=("LOCAL_PATH", "REMOTE_PATH"),
        help="Upload to the pod: LOCAL_PATH REMOTE_PATH",
    )

    args = parser.parse_args()
    ssh_args, destination = parse_ssh_command(args.ssh)
    ssh_transport = " ".join(shlex.quote(part) for part in ["ssh", *ssh_args])

    if args.download:
        remote_path, local_path = args.download
        source = remote_ref(destination, remote_path)
        target = local_path
        label = "download"
    else:
        local_path, remote_path = args.upload
        source = local_path
        target = remote_ref(destination, remote_path)
        label = "upload"

    command = ["rsync", "-avP", "-e", ssh_transport, source, target]

    print(f"{label}:")
    print(" ".join(shlex.quote(part) for part in command))

    if args.dry_run:
        return 0

    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
