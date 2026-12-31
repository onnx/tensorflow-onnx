<!--- SPDX-License-Identifier: Apache-2.0 -->

# Release process

tf2onnx is released from `main`. A release is a `v*` tag on a commit of `main`;
no release branch is created. A human maintainer publishes the GitHub release
through the web UI to start
[`release.yml`](.github/workflows/release.yml), which builds the wheel and the
source distribution and publishes them to [PyPI](https://pypi.org/project/tf2onnx/).
This follows the `release: published` workflow used by
[sklearn-onnx](https://github.com/onnx/sklearn-onnx/blob/main/.github/workflows/release.yml)
and [onnxmltools](https://github.com/onnx/onnxmltools/blob/main/.github/workflows/release.yml).
Pull requests, pushes to `main`, and **Actions > Release > Run workflow** only
build and check distributions. Pushing a tag alone does not publish a package.

Agents may prepare release materials for review. Human maintainers create and
publish releases and tags, and independently approve the PyPI deployment.

Releases since 1.16.1, release candidates included, were tagged on `main`. The
`r*` branches in this repository come from the earlier process, in which each
minor version had its own release branch.

## Versions and tags

- [`VERSION_NUMBER`](VERSION_NUMBER) holds the version that is built, in
  normalized [PEP 440](https://peps.python.org/pep-0440/) form, for example
  `1.18.0rc1` or `1.18.0`. Between releases it keeps the last released version.
- The tag is `v` followed by `VERSION_NUMBER`, for example `v1.18.0rc1`. The
  release build fails if the tag does not match, so nothing reaches PyPI.
- Release tags must not be moved or reused once created, even if the build fails
  or the deployment is rejected before any files reach PyPI. Leave the tag on its
  original commit. For the next attempt, update `VERSION_NUMBER` and use a
  new tag (for example, `v1.18.0rc2` after `v1.18.0rc1`).
- Published release artifacts are immutable. Publish corrections under a new
  version (for example, `1.18.1` for a correction to `1.18.0`).

## Steps

1. Open the release tracking issue: scope, target dates, and the human release
   manager. Confirm that the `pypi` environment has the required human reviewers
   and that PyPI's trusted publisher is configured for `release.yml` and that
   environment.
2. Open a pull request against `main` that sets `VERSION_NUMBER` to the first
   release candidate, for example `1.18.0rc1`. `release.yml` also runs on pull
   requests and builds and checks the distribution there, without publishing.
   Merge it once the required checks pass.
3. Verify the exact merged commit on `main`, its complete CI results (including
   external status checks), and its `VERSION_NUMBER`. Confirm that the intended
   tag does not already exist. In **Releases > Draft a new release**, create the
   matching tag, for example `v1.18.0rc1`, targeting that verified commit. If
   selecting the `main` branch, verify its current head before publishing;
   validate any newer commit before using it. Generate and review the release
   notes, and select **This is a pre-release** for a release candidate.
   Distributions are not attached; PyPI hosts them. **Save draft** allows review
   without starting the publishing workflow.
4. The human release manager clicks **Publish release**. The `published` event
   starts `release.yml` for both release candidates and final releases,
   including those published from drafts. It builds and checks the distribution
   again. The `publish` job then waits for the `pypi` environment: a required
   human reviewer independently approves the deployment, and the upload starts
   after the environment's configured wait timer.
5. Check that the workflow succeeded and that PyPI has the expected version,
   wheel, and source distribution. The GitHub release is public before this
   upload completes; publishing the release does not itself confirm PyPI
   availability.
6. Ask for testing in the tracking issue. Fixes go to `main` through pull
   requests; another release candidate repeats steps 2 to 5 with `rc2`.
7. For the final release, set `VERSION_NUMBER` to `1.18.0` and repeat steps 2
   to 5 with the tag `v1.18.0`, without the pre-release mark.

## Possible follow-up: immutable GitHub releases

This flow gives maintainers a way to introduce
[immutable GitHub releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)
as a separate repository setting. Once enabled, publishing a release locks its
tag and attached GitHub assets. Prepare the draft and attach any intended assets
before publishing, because assets cannot be added or replaced afterward. The
current workflow uploads distributions only to PyPI, so it does not need to
modify the GitHub release after publication. GitHub's setting does not govern
the separately hosted PyPI distributions.

## Patch releases

A patch release such as `1.18.1` is also tagged on `main`, as long as `main`
has no changes that should wait for the next minor version.

Only if it has, create `r1.18` from the `v1.18.0` tag, bring the fixes in through
pull requests to that branch, set `VERSION_NUMBER`, and publish a GitHub release
targeting the verified result with the matching tag. Branches matching `r*`
are protected by a ruleset that requires pull requests and status
checks. The CI workflows run only for `main`, so before using such a branch add
it to their `pull_request` triggers, or the required checks never report.
