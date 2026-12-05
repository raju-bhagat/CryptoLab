
@app.get("/api/backtest/trades")
def backtest_trades():
    if not TRADES_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Trade history not found. Run the backtesting engine."
        )

    try:
        df = pd.read_csv(TRADES_FILE)

        if df.empty:
            return {
                "trades": [],
                "total_trades": 0,
                "status": "success"
            }

        df = df.astype(object).where(pd.notna(df), None)

        return {
            "trades": df.to_dict(orient="records"),
            "total_trades": len(df),
            "status": "success"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
