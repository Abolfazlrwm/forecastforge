# forecastforge.cli

The `forecastforge` console script. `main` is the entry point declared under
`[project.scripts]` in `pyproject.toml`; `build_parser` is exposed for tests
and introspection.

::: forecastforge.cli.main
    options:
      members:
        - main
        - build_parser
