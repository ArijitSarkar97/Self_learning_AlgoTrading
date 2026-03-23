"""
Low-latency tick data and order book processing system.

Pipeline:
    WebSocket → Tick Processor → Order Book → Feature Engine → Signal Engine

Modules:
    market_stream          - Fyers WebSocket real-time data ingestion
    tick_processor         - Tick parsing, normalization, buffering
    order_book             - Real-time order book maintenance
    order_flow             - Volume delta, trade intensity, aggression
    microstructure_features - Order book imbalance, spread, liquidity
    hft_signals            - Microstructure-based trading signals
    tick_replay            - Historical tick replay for backtesting
    tick_storage           - Batched Parquet tick writer
"""
