import json
import os
import time
import akshare as ak
import yfinance as yf
import pandas as pd
import numpy as np

CACHE_LIST_PATH = "data/southbound_list.json"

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
    """優先抓取最新完整港股通名單（附重試），失敗時讀取本地快取名單，絕不輕易掉回 30 隻"""
    for attempt in range(3):
        try:
            df_ggt = ak.stock_hk_ggt_components_em()
            stocks = []
            seen = set()
            for _, row in df_ggt.iterrows():
                code = str(row['代码']).strip().zfill(5)
                if code.startswith("0") and len(code) == 5:
                    yf_code = code[1:] + ".HK"
                else:
                    yf_code = code + ".HK"
                
                name = str(row['名称']).strip()
                if yf_code not in seen:
                    seen.add(yf_code)
                    stocks.append({"ticker": yf_code, "name": name})
            
            if len(stocks) > 200:
                print(f"成功獲取完整港股通名單，共 {len(stocks)} 隻！已更新本地快取。")
                os.makedirs("data", exist_ok=True)
                with open(CACHE_LIST_PATH, "w", encoding="utf-8") as f:
                    json.dump(stocks, f, ensure_ascii=False, indent=2)
                return stocks
        except Exception as e:
            print(f"第 {attempt+1} 次抓取完整名單失敗 ({e})，等待 5 秒後重試...")
            time.sleep(5)

    # 若外部 API 暫時無法連線，讀取本地已保存的 500+ 隻快取名單
    if os.path.exists(CACHE_LIST_PATH):
        with open(CACHE_LIST_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
            if len(cached) > 100:
                print(f"改用本地快取的港股通名單，共 {len(cached)} 隻。")
                return cached

    print("無本地快取且外部超時，暫用 30 隻核心名單。")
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
    
    hsi = yf.download("^HSI", period="3y", interval="1wk", progress=False)['Close']
    if isinstance(hsi, pd.DataFrame):
        hsi = hsi.iloc[:, 0]

    output = {}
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
                recent = df.tail(65)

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
        json.dump(output, f, ensure_ascii=False, separators=(',', ':'))
    print(f"完成！共儲存 {len(output)} 隻港股通股票數據。")

if __name__ == "__main__":
    main()
