# Contributing

## Reporting a problem

Open an issue on GitHub with

- the version (*Help > About FlowFRET*) and your system,
- what you did, what you expected and what happened,
- the lines of the log, and the text of any message.

Issues are public. Do not attach unpublished data. If a file is needed, try whether the problem also shows with
*Help > Open example data*, or say so in the issue.

## Changing the program

```
pip install -e ".[dev]"
ruff check .
pytest
```

[Development](docs/development.md) explains the parts of the program, the tests and the comparison with MATLAB.

- Add a test for what you change. Tests use simulated data only; no measured data goes into the repository.
- A change to the fits must pass `python tools/simulate_fits.py --check`, which takes about a minute.
- If results change, say so in [Methods](docs/methods.md), and let projects of earlier versions keep theirs.
