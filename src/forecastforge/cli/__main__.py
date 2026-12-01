"""``python -m forecastforge.cli`` entry point.

Mirrors the ``forecastforge`` console script so the CLI can be invoked from
a source checkout — or any environment where the entry-point script is not
on ``PATH`` — without an editable install.
"""

from __future__ import annotations

from forecastforge.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
