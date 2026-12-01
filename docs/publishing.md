# Publishing to PyPI

ForecastForge is distributed from two places: GitHub Releases (attached
automatically by the release workflow when a `v*` tag lands) and PyPI
(published automatically when a GitHub release is published). This page
documents how the PyPI leg works and the one-time setup it requires.

## How the chain works

1. A maintainer pushes a `v*` tag that matches `pyproject.toml`'s version.
2. `.github/workflows/release.yml` builds the sdist and wheel, verifies the
   wheel imports and reports the tagged version in a clean virtual
   environment, generates `SHA256SUMS`, and attaches everything to the
   GitHub release with notes extracted from `CHANGELOG.md`.
3. When the release workflow completes successfully, it hands off to
   `.github/workflows/pypi.yml`, which checks out the same tag, rebuilds
   the distribution, smoke-tests the wheel again, and uploads it to PyPI.

   The handoff watches the Release workflow's completion rather than the
   release event itself: the release is created with the default
   GITHUB_TOKEN, and GitHub does not fire workflow events for actions
   taken by GITHUB_TOKEN, so a `release: published` trigger would never
   run. A maintainer can also publish (or re-publish) an existing tag by
   dispatching the PyPI workflow from the Actions tab with the tag as the
   ref — useful after fixing a Trusted Publisher record that rejected the
   first attempt.

The PyPI job authenticates with OpenID Connect, not a stored secret: the
workflow mints a short-lived token, and PyPI validates it against the
**Trusted Publisher** record configured on the project page. No API token
ever exists in the repository, and the publish job is the only place with
`id-token: write`.

## One-time setup (a maintainer, on pypi.org)

Before the first release can reach PyPI, claim the project name and register
the publisher:

1. Create (or use) a PyPI account and verify the email address.
2. Go to [pypi.org](https://pypi.org) and open **Account publishing → Add a
   new pending publisher** (for a project that does not exist yet) or the
   project page's **Publishing** section (once it does).
3. Fill in the fields exactly:
   - **PyPI project name**: `forecastforge`
   - **Owner**: `Abolfazlrwm`
   - **Repository**: `forecastforge`
   - **Workflow name**: `pypi.yml`
   - **Environment**: `pypi`
4. Save. The first release that fires the workflow publishes the project
   under this identity; from then on, every published release updates it.

The environment name must match the `environment: pypi` line in
`.github/workflows/pypi.yml`. GitHub creates the environment on first use;
you can add required reviewers to it under the repository's
**Settings → Environments** to gate publishing behind an approval.

## Testing before the first real release

PyPI uploads are irreversible — a version number can never be reused — so
if you want a dry run first, publish to [TestPyPI](https://test.pypi.org):

1. Repeat the pending-publisher steps on test.pypi.org with the same
   owner/repository/workflow/environment values.
2. Temporarily add
   `repository-url: https://test.pypi.org/legacy/` to the
   `pypa/gh-action-pypi-publish` step in `pypi.yml`, publish a throwaway
   release (for example `v0.4.0a1` on a branch that has that version in
   `pyproject.toml`), and confirm the project appears on TestPyPI.
3. Remove the `repository-url` override before tagging the real release.

## Verifying a published release

After a release publishes, check that the versions agree everywhere:

```bash
pip install forecastforge==<version>
forecastforge --version
python -m pip download --no-deps --dest /tmp forecastforge==<version>
sha256sum /tmp/forecastforge-<version>*.whl   # compare with SHA256SUMS on the release
```

## Failing safely

The publish job fails loudly rather than guessing:

- If the release was published from a commit whose version does not match
  the tag, the release workflow's tag/version check stops the chain before
  anything is built.
- If PyPI rejects the OIDC token (Trusted Publisher not configured, or the
  environment name changed), the publish job fails at the OIDC step and no
  upload happens. Fix the publisher record and publish again by dispatching
  the PyPI workflow with the tag as the ref — the release does not need to
  be recreated, and PyPI treats the retried upload as the same version.
