"""M6: read-only dashboards (plan §14, M6).

- ``build``: reads the report files under ``reports/`` and writes one static HTML page.
  No server, no JavaScript, no forms or buttons, no MT5, no secrets.
- ``live_log`` + ``live_server`` (M6 extension): training writes live files; a local,
  loopback-only, read-only viewer shows them while PPO trains. SIMULATED only.
"""
