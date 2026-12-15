import pandas as pd


def load_panel(path):
    columns = {
        "InvoiceNo": "invoice_no",
        "StockCode": "stock_code",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "UnitPrice": "unit_price",
    }
    df = pd.read_excel(path, usecols=list(columns), dtype={"StockCode": str})
    df = df.rename(columns=columns)
    service_codes = ["POST", "DOT", "C2", "BANK CHARGES", "AMAZONFEE", "B", "M", "S"]
    code = df["stock_code"].str.upper()
    is_sale = (df["quantity"] > 0) & (df["unit_price"] > 0)
    cancelled = df["invoice_no"].astype(str).str.startswith("C")
    service = code.isin(service_codes) | code.str.startswith("GIFT_0001_", na=False)
    sales = df[is_sale & ~cancelled & ~service]
    day = sales["invoice_date"].dt.normalize().rename("date")
    daily = sales.groupby([day, "stock_code"])["quantity"].sum().unstack(fill_value=0)
    daily = daily.asfreq("D", fill_value=0).loc[:"2011-12-08"]
    known = daily.loc[:"2011-09-29"].sum() > 0
    return daily.loc[:, known]


def load_baseline(path):
    columns = ["stock_code", "origin", "date", "actual", "p50", "group", "model"]
    forecasts = pd.read_csv(
        path, usecols=columns, dtype={"stock_code": str}, parse_dates=["date", "origin"]
    )
    baseline = forecasts[forecasts["model"] == "seasonal_naive"].rename(
        columns={"p50": "baseline"}
    )
    baseline["step"] = (baseline["date"] - baseline["origin"]).dt.days + 1
    return baseline[
        ["stock_code", "origin", "date", "actual", "baseline", "group", "step"]
    ]
