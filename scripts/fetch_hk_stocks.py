import json
import os
import io
import time
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# 港交所官方港股通合資格證券名單 (Excel 下載連結)
HKEX_SOUTHBOUND_URL = "https://www.hkex.com.hk/eng/csm/ws/GetEligibleStocks.ashx?type=SOUTHBOUND&lang=tc"

# 備用核心港股通代表名單（若港交所網站連線超時則自動啟用）
FALLBACK_STOCKS = [
    {"ticker": "0700.HK", "name": "騰訊控股"}, {"ticker": "9988.HK", "name": "阿里巴巴-W"},
    {"ticker": "3690.HK", "name": "美團-W"}, {"ticker": "1810.HK", "name": "小米集團-W"},
    {"ticker": "1211.HK", "name": "比亞迪股份"}, {"ticker": "0941.HK", "name": "中國移動"},
    {"ticker": "0883.HK", "name": "中國海洋石油"}, {"ticker": "0388.HK", "name": "香港交易所"},
    {"ticker": "0939.HK", "name": "建設銀行"}, {"ticker": "1398.HK", "name": "工商銀行"},
    {"ticker": "2318.HK", "name": "中國平安"}, {"ticker": "1024.HK", "name": "快手-W"},
    {"ticker": "2015.HK", "name": "理想汽車-W"}, {"ticker": "9868.HK", "name": "小鵬汽車-W"},
    {"ticker": "0981.HK", "name": "中芯國際"}, {"ticker": "1299.HK", "name": "友邦保險"},
    {"ticker": "0005.HK", "name": "匯豐控股"}, {"ticker": "2800.HK", "name": "盈富基金"},
    {"ticker": "3033.HK", "name": "南方恒生科技"}, {"ticker": "9999.HK", "name": "網易-S"},
    {"ticker": "9618.HK", "name": "京東集團-SW"}, {"ticker": "9888.HK", "name": "百度集團-SW"},
    {"ticker": "2269.HK", "name": "藥明生物"}, {"ticker": "1109.HK", "name": "華潤置地"},
    {"ticker": "0688.HK", "name": "中國海外發展"}, {"ticker": "1929.HK", "name": "周大福"},
    {"ticker": "2331.HK", "name": "李寧"}, {"ticker": "2020.HK", "name": "安踏體育"},
    {"ticker": "0291.HK", "name": "華潤啤酒"}, {"ticker": "9633.HK", "name": "農夫山泉"},
]

def get_southbound_list():
    """從港交所抓取最新港股通名單，失敗時回退至備用核心名單"""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(HKEX_SOUTHBOUND_URL, headers=headers, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            stocks = []
            seen = set()
            for item in data.get("data", []):
                code = str(item.get("stockCode", "")).strip().zfill(4)
                # 排除 5 位數的 ETF/權證或只保留主板 4 位數代碼
                if len(code) == 5 and code.startswith("0"):
                    code = code[1:]
                if code.isdigit() and len(code) <= 4:
                    ticker = f"{code.zfill(4)}.HK"
                    name = item.get("stockName", ticker).strip()
                    if ticker not in seen:
                        seen.add(ticker)
                        stocks.append({"ticker": ticker, "name": name})
            if len(stocks) > 50:
                print(f"成功從港交所獲取 {len(stocks)} 隻港股通證券！")
                return stocks
    except Exception as e:
        print(f"港交所名單抓取失敗 ({e})，改用內建港股通核心名單")
    return FALLBACK_STOCKS

def calculate_stage_metrics(df, hsi_close):
    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA30'] = df['Close'].rolling(30).mean()
    df['MA40'] = df['Close'].rolling(40).mean()
    df['MA30_Slope'] = df['MA30'].diff()

    aligned_hsi = hsi_close.reindex(df.index).ffill()
    rs_ratio = (df['Close'] / aligned_hsi) * 100
    rs_ma52 = rs_ratio.rolling(52).mean()
    df['Mansfield_RS'] = ((rs_ratio / rs_ma52) - 1) * 100

    scores, stages = [], []
    for i in range(len(df)):
        if i < 52 or pd.isna(df['MA30'].iloc[i]):
            scores.append(0)
            stages.append("1")
            continue

        c = df['Close'].iloc[i]
        ma10, ma30, ma40 = df['MA10'].iloc[i], df['MA30'].iloc[i], df['MA40'].iloc[i]
        slope = df['MA30_Slope'].iloc[i]
        mrs = df['Mansfield_RS'].iloc[i]
        high_52w = df['High'].iloc[i-52:i+1].max()
        low_52w = df['Low'].iloc[i-52:i+1].min()

        score = 0
        if c > ma10: score += 1
        if c > ma30: score += 2
        if c > ma40: score += 1
        if ma10 > ma30: score += 1
        if slope > 0: score += 2
        if mrs > 0: score += 2
        if c >= high_52w * 0.85 and c > low_52w * 1.25: score += 1
        scores.append(min(score, 10))

        # 細分階段：2A (剛突破第2階段), 2 (上升趨勢), 3 (做頭), 4 (下跌), 1 (築底)
        prev_c = df['Close'].iloc[i-1]
        prev_ma30 = df['MA30'].iloc[i-1]
        if c > ma30 and slope > 0:
            if prev_c <= prev_ma30 or (score >= 8 and scores[i-1] < 7):
                stages.append("2A")
            else:
                stages.append("2")
        elif c < ma30 and slope < 0:
            stages.append("4")
        elif c <= ma30 and slope >= 0:
            stages.append("3")
        else:
            stages.append("1")

    df['SATA'] = scores
    df['Stage'] = stages
    return df

def main():
    os.makedirs("data", exist_ok=True)
    stock_list = get_southbound_list()
    
    # 抓取恒生指數作為基準
    hsi = yf.download("^HSI", period="3y", interval="1wk", progress=False)['Close']
    if isinstance(hsi, pd.DataFrame):
        hsi = hsi.iloc[:, 0]

    output = {}
    # 分批下載（每批 50 隻，避免 Yahoo Finance 限制與節省時間）
    batch_size = 50
    for start in range(0, len(stock_list), batch_size):
        batch = stock_list[start:start + batch_size]
        tickers_str = " ".join([s["ticker"] for s in batch])
        print(f"正在下載批次 {start+1} ~ {start+len(batch)}...")
        
        try:
            raw_data = yf.download(tickers_str, period="3y", interval="1wk", group_by="ticker", progress=False, threads=True)
        except Exception as e:
            print(f"批次下載錯誤: {e}")
            continue

        for item in batch:
            t = item["ticker"]
            try:
                df = raw_data[t] if len(batch) > 1 else raw_data
                df = df.dropna(subset=['Close'])
                if len(df) < 55:
                    continue
                df = calculate_stage_metrics(df, hsi)
                recent = df.tail(65) # 保留最近 65 週供圖表渲染

                candles = []
                for idx, row in recent.iterrows():
                    candles.append({
                        "time": idx.strftime("%Y-%m-%d"),
                        "open": round(float(row['Open']), 2),
                        "high": round(float(row['High']), 2),
                        "low": round(float(row['Low']), 2),
                        "close": round(float(row['Close']), 2),
                        "ma30": round(float(row['MA30']), 2) if not pd.isna(row['MA30']) else None,
                        "mrs": round(float(row['Mansfield_RS']), 2) if not pd.isna(row['Mansfield_RS']) else 0,
                        "sata": int(row['SATA']),
                        "stage": row['Stage']
                    })

                latest = candles[-1]
                prev = candles[-2]
                output[t] = {
                    "ticker": t,
                    "name": item["name"],
                    "is_southbound": True,
                    "latest_price": latest["close"],
                    "change_pct": round((latest["close"] - prev["close"]) / prev["close"] * 100, 2),
                    "sata_score": latest["sata"],
                    "sata_diff": latest["sata"] - prev["sata"],
                    "mrs": latest["mrs"],
                    "stage": latest["stage"],
                    "rating_pct": round(latest["sata"] * 9.25, 2),
                    "history_table": list(reversed(candles[-6:])),
                    "chart_data": candles
                }
            except Exception:
                continue
        time.sleep(1)

    with open("data/stocks.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(',', ':')) # 壓縮 JSON 體積加快網頁載入
    print(f"完成！共儲存 {len(output)} 隻港股通股票數據。")

if __name__ == "__main__":
    main()
