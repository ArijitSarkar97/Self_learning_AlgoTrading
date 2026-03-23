"""CLI: train <TICKER> — train ML models for a ticker."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.command("train")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--full", is_flag=True, help="Full retrain from scratch (default: incremental)")
@click.option("--model", "-m",
              type=click.Choice(["all", "lstm", "rf", "ppo"], case_sensitive=False),
              default="all", show_default=True,
              help="Which model(s) to train")
@click.option("--epochs", default=50, show_default=True, help="LSTM training epochs")
def train(ticker: str, interval: str, full: bool, model: str, epochs: int) -> None:
    """Train (or fine-tune) ML models for TICKER."""
    setup_logging("INFO")
    init_db()

    click.echo(f"Training {'all models' if model == 'all' else model} for {ticker}...")
    click.echo(f"Mode: {'full retrain' if full else 'incremental fine-tune'}")

    from backtesting_engine.engine import run_backtest
    from learning.model_registry import register_and_evaluate

    def run_and_register(model_type: str, train_fn, **train_kwargs):
        click.echo(f"\n  Training {model_type.upper()}...")
        try:
            result = train_fn(ticker, interval=interval, **train_kwargs)
            click.echo(f"  Running backtest for evaluation...")
            bt = run_backtest(ticker, interval=interval, days=30)
            promoted = register_and_evaluate(
                ticker=ticker,
                model_type=model_type,
                version=result.get("version", 1),
                file_path=result.get("file_path") or result.get("model_path", ""),
                sharpe=bt.sharpe_ratio,
                win_rate=bt.win_rate,
                max_drawdown=bt.max_drawdown_pct / 100,
            )
            status = "PROMOTED to champion" if promoted else "not promoted (champion retained)"
            click.echo(f"  ✓ {model_type.upper()} v{result['version']} trained — {status}")
        except Exception as exc:
            click.echo(f"  ✗ {model_type.upper()} training failed: {exc}")

    if model in ("all", "rf"):
        from models.ensemble.classifier import train as rf_train
        run_and_register("rf", rf_train)

    if model in ("all", "lstm"):
        from models.lstm.trainer import train as lstm_train
        run_and_register("lstm", lstm_train, epochs=epochs, incremental=not full)

    if model in ("all", "ppo"):
        from models.rl.trainer import train as ppo_train
        run_and_register("ppo", ppo_train, incremental=not full)

    click.echo("\nTraining complete.")
