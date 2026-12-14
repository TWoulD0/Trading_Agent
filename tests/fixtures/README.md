Small committed test data slices. Never put full datasets here.

- `xm_gold_h1_2024-02-25_2024-05-04_raw.csv`: real XM demo GOLD H1 bars, raw broker time (not UTC), read 2026-12-13. 1,127 bars. Covers the US (10 Mar) and EU (31 Mar) DST start.
- `xm_gold_specs.json`: XM GOLD symbol specs. No account data.
- `dukascopy_like_bid_h1.csv`, `dukascopy_like_ask_h1.csv`: **synthetic** prices in the Dukascopy export format (no real Dukascopy data, see DECISIONS D-020).
- `xm_eurusd_h1_2024-02-25_2024-05-04_raw.csv`: real XM demo EURUSD H1 bars, raw broker time (not UTC), read 2026-12-14 (M5b). 1,200 bars, same window as the gold slice (covers the US and EU DST start). Forex: week opens Sunday 17:00 New York, no daily break.
- `xm_eurusd_specs.json`: XM EURUSD symbol specs (forex calc mode, EUR margin currency). No account data.
