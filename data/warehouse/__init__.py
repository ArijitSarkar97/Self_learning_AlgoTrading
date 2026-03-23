"""
Production-grade Market Data Warehouse for algorithmic trading.

Modules:
    config          - YAML-driven configuration
    downloader_fyers - Fyers API historical data downloader
    downloader_yahoo - Yahoo Finance downloader
    csv_loader      - CSV vendor data import
    data_cleaner    - Data cleaning pipeline
    data_validator  - Data quality validation
    data_merger     - Multi-source data merge engine
    data_storage    - Parquet + SQLite storage layer
    data_loader     - Data warehouse API
    scheduler       - Automatic daily update system
"""
