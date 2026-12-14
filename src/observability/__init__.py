"""Chat-run telemetry for the exported app, reported to its platform.

``metrics_callback.py`` and ``context.py`` are byte-identical copies of the
platform's (``test_standalone_metrics_parity`` keeps them so). What differs is
everything behind them: the app has no ``model_pricing``, model catalog,
Postgres metrics tables or OTel Collector, so the modules the callback reaches
for are stand-ins here - runs stay unpriced, and the finished rows go to the
platform (``metrics_writer`` -> ``telemetry_relay``), which prices them and
ships them on with its own runs.
"""
