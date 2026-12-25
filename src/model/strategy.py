def generate_signals(df):
    out = df.copy()
    out["M1"] = out.regime.eq("bullish_unwind")
    out["M2"] = out.regime.eq("bearish_unwind")
    out["M3"] = out.M1 | out.M2
    out["M4"] = out.M1 & out.above_ma
    out["signal"] = out.M4.astype(int)
    return out
