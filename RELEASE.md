<!--- SPDX-License-Identifier: Apache-2.0 -->

# Release process

tf2onnx is released from `main`. A release is a `v*` tag on a commit of `main`;
no release branch is created. Pushing the tag starts
[`release.yml`](.github/workflows/release.yml), which builds the wheel and the
source distribution and publishes them to [PyPI](https://pypi.org/project/tf2onnx/).

Releases since 1.16.1, release candidates included, were tagged on `main`. The
`r*` branches in this repository come from the earlier process, in which each
minor version had its own release branch.

## Versions and tags

- [`VERSION_NUMBER`](VERSION_NUMBER) holds the version that is built, in
  normalized [PEP 440](https://peps.python.org/pep-0440/) form, for example
  `1.18.0rc1` or `1.18.0`. Between releases it keeps the last released version.
- The tag is `v` followed by `VERSION_NUMBER`, for example `v1.18.0rc1`. On a tag
  push the build job fails if the tag does not match, so nothing is published.
- Release tags are immutable once pushed, even if the build fails or the
  deployment is rejected before any files reach PyPI. Leave the tag on its
  original commit. For the next attempt, update `VERSION_NUMBER` and use a
  new tag (for example, `v1.18.0rc2` after `v1.18.0rc1`).
- Published release artifacts are immutable. Publish corrections under a new
  version (for example, `1.18.1` for a correction to `1.18.0`).

## Steps

1. Open the release tracking issue: scope, target dates, and who pushes the tags.
2. Open a pull request against `main` that sets `VERSION_NUMBER` to the first
   release candidate, for example `1.18.0rc1`. `release.yml` also runs on pull
   requests and builds and checks the distribution there, without publishing.
   Merge it once the required checks pass.
3. A maintainer tags the merge commit and pushes the tag:

   ```sh
   git fetch upstream
   git tag -a v1.18.0rc1 -m "tf2onnx 1.18.0rc1" <merge-commit>
   git push upstream v1.18.0rc1
   ```

4. On the tag push, `release.yml` builds and checks the distribution again. The
   `publish` job then waits for the `pypi` environment: one of its required
   reviewers approves the deployment, and the upload starts after the
   environment's wait timer.
5. Create the GitHub release from the tag, generate the release notes, and mark
   a release candidate as a pre-release. Distributions are not attached; PyPI
   hosts them.
6. Ask for testing in the tracking issue. Fixes go to `main` through pull
   requests; another release candidate repeats steps 2 to 5 with `rc2`.
7. For the final release, set `VERSION_NUMBER` to `1.18.0` and repeat steps 2
   to 5 with the tag `v1.18.0`, without the pre-release mark.

## Patch releases

A patch release such as `1.18.1` is also tagged on `main`, as long as `main`
has no changes that should wait for the next minor version.

Only if it has, create `r1.18` from the `v1.18.0` tag, bring the fixes in through
pull requests to that branch, set `VERSION_NUMBER`, and tag the result. Branches
matching `r*` are protected by a ruleset that requires pull requests and status
checks. The CI workflows run only for `main`, so before using such a branch add
it to their `pull_request` triggers, or the required checks never report.
