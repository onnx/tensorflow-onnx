# SPDX-License-Identifier: Apache-2.0

"""Find the ONNX version the release candidate lane should test.

By default, print the latest usable PyPI prerelease newer than the current
stable release, or nothing. With --fallback-stable, print the latest stable
release when there is no such prerelease.
"""

import argparse
import json

from packaging.version import InvalidVersion, Version


def _usable_versions(releases):
    """Split non-yanked, non-dev releases into stable and prerelease versions."""
    stable_versions = []
    prerelease_versions = []

    for value, files in releases.items():
        try:
            version = Version(value)
        except InvalidVersion:
            continue

        if not files or all(file.get("yanked", False) for file in files):
            continue

        if version.is_prerelease and not version.is_devrelease:
            prerelease_versions.append(version)
        elif not version.is_devrelease:
            stable_versions.append(version)

    return stable_versions, prerelease_versions


def latest_prerelease(releases):
    """Return the newest non-yanked prerelease newer than the latest stable."""
    stable_versions, prerelease_versions = _usable_versions(releases)
    newest_stable = max(stable_versions, default=None)
    candidates = [
        version
        for version in prerelease_versions
        if newest_stable is None or version > newest_stable
    ]
    return str(max(candidates)) if candidates else ""


def latest_stable(releases):
    """Return the newest non-yanked stable release."""
    stable_versions, _ = _usable_versions(releases)
    return str(max(stable_versions)) if stable_versions else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=argparse.FileType(encoding="utf-8"))
    parser.add_argument(
        "--fallback-stable",
        action="store_true",
        help="print the latest stable release when there is no newer prerelease",
    )
    args = parser.parse_args()
    releases = json.load(args.metadata)["releases"]
    version = latest_prerelease(releases)
    if not version and args.fallback_stable:
        version = latest_stable(releases)
    print(version)


if __name__ == "__main__":
    main()
