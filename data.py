from repository import get_historical_data_trainning
from datetime import datetime, timezone
import cupy as cp
import numpy as np
from models import MarketData,time_intervals
from paths import DATA_DIR



def get_market_data(start,end,interval="15m",symbol="BTCUSDT"):
    file_path=DATA_DIR / f"{symbol}_{interval}.npz"
    start_ms=int(datetime(start, 1,1, tzinfo=timezone.utc ).timestamp() * 1000)
    end_ms=int(datetime(end, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    if file_path.is_file():
        saved = np.load(file_path)
        if start>=saved["start"] and end<=saved["end"]:
            t = saved["open_times"]
            pricesClose=saved["prices_close"][(start_ms <= t) & (t < end_ms)]
            highs=saved["highs"][(start_ms <= t) & (t < end_ms)]
            lows=saved["lows"][(start_ms <= t) & (t < end_ms)]
            open_time=saved["open_times"][(start_ms <= t) & (t < end_ms)]
            volume=saved["volume"][(start_ms <= t) & (t < end_ms)]
            data=MarketData(prices_close=np.array(pricesClose, dtype=np.float32),highs=np.array(highs, dtype=np.float32),lows=np.array(lows, dtype=np.float32),volume=np.array(volume, dtype=np.float32),open_times=np.array(open_time, dtype=np.int64 ),T=len(pricesClose))
        else:
            data = download_market_data(start,end,interval,symbol)
    else:
        data = download_market_data(start,end,interval,symbol)
    return data

def download_market_data(start,end,interval="15m",symbol="BTCUSDT"):
    pricesClose = []
    highs       = []
    lows        = []
    open_time        = []
    volume = []
    start=int(datetime(start, 1,1, tzinfo=timezone.utc ).timestamp() * 1000)
    end=int(datetime(end, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    interval_ms=time_intervals[interval]
    while start<end:
        if start+interval_ms*1000<end:
            load_end=start+interval_ms*1000
        else:
            load_end=end
        points = get_historical_data_trainning(symbol=symbol,interval=interval, startTime=start, endTime=load_end-1)
        pricesClose.extend([p["close"] for p in points])
        highs.extend([p["high"]  for p in points])
        lows.extend([p["low"]   for p in points])
        open_time.extend([p["openTime"] for p in points])
        volume.extend([p["volume"] for p in points])
        start=load_end
    data= MarketData(prices_close=np.array(pricesClose, dtype=np.float32),highs=np.array(highs, dtype=np.float32),lows=np.array(lows, dtype=np.float32),volume=np.array(volume, dtype=np.float32),open_times=np.array(open_time, dtype=np.int64 ),T=len(pricesClose))
    return data
def save_market_data(start,end,interval="15m",symbol="BTCUSDT"):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = download_market_data(start,end,interval,symbol)
    np.savez(DATA_DIR / f"{symbol}_{interval}.npz", prices_close=data.prices_close, highs=data.highs, lows=data.lows,
             volume=data.volume, open_times=data.open_times,start=start,end=end)
def count_combos(ranges):
    total = 0

    for long_window in ranges.long_window:
        for short_window in range(2, long_window// 2 + 1):
            total += 1
    total=total*len(ranges.leverage)*len(ranges.stop)*len(ranges.take)*len(ranges.n)*len(ranges.bar)
    return total
def combo_generator(mapOfSignals,_,ranges):
    for leverage in ranges.leverage :
        for stop_div in ranges.stop:
            for take_div in ranges.take:
                for n in ranges.n:
                    for long_window in ranges.long_window:
                        for short_window in range(2, long_window // 2 + 1):
                            sig_idx = mapOfSignals[long_window][short_window]
                            for bar in ranges.bar:
                                yield (n, sig_idx, bar, stop_div, take_div, leverage)
def filtered_combo_generator(mapOfSignals,best_params,_):
    for params in best_params:
        _, n, long_w, short_w, bar, stop, take, lev ,_= params
        sig_idx = mapOfSignals[int(long_w)][int(short_w)]
        yield (int(n), sig_idx, int(bar), int(stop), int(take), int(lev))
def take_chunk(gen, size,lower_limit):
    rows = []
    try:
        for i in range(size):
            rows.append(next(gen))
    except StopIteration:
        pass
    if not rows:
        return None
    data = np.array(rows, dtype=np.int32)
    n_indices_gpu  = cp.asarray(data[:, 0] - lower_limit, dtype=cp.int32)
    bars_gpu       = cp.asarray(data[:, 2],      dtype=cp.int8)
    stop_divs_gpu  = cp.asarray(data[:, 3],      dtype=cp.int32)
    take_divs_gpu  = cp.asarray(data[:, 4],      dtype=cp.int32)
    leverages_gpu = cp.asarray(data[:, 5], dtype=cp.float32)
    signal_idx_gpu = cp.asarray(data[:, 1],      dtype=cp.int32)
    return n_indices_gpu, stop_divs_gpu, take_divs_gpu, leverages_gpu, signal_idx_gpu, bars_gpu
if __name__ == "__main__":
    save_market_data(2018, 2026)
