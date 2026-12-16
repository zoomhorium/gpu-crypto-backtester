# gpu-crypto-backtester

A backtester for strategies on BTC/USDT. It uses a CUDA kernel that brute-forces SMA-crossover/ADX parameter combinations.

## What it does

To reduce overfitting, the search runs as a walk-forward in three steps: 2018–20, 2020–22 and 2022–24. Each step tests only the survivors of the step before.

## Results

The search finds millions of survivors, but the top 1,000 from the third step, ranked by balance, still fail on 2024–25. This means they are still overfitted.

## Overfitting test

Do the survivors do better than random combos in a year that neither group has seen? The test runs two groups of 1,784,639 combos each on 2024–25:

- the survivors of the third step
- random combos from the range of values the survivors contain: n, bar, stop, take and leverage each take one of the survivors' values, and the long/short pair is drawn from every valid pair with a long window from 41 to 199

The random group is drawn six times, with seeds 0 to 5. Every combo starts with a balance of 100.

| Balance after 2024–25 | Survivors | Random (6 seeds) |
|---|---|---|
| 50 or less | 52.5% | 73.7–73.8% |
| above 100 | 10.2% | 6.7% |
| above 150 | 2.1% | 1.5% |
| above 170 | 1.1% | 1.0% |

The six random groups differ from each other by less than 0.1 percentage points, so the differences between the columns are not an accident of the random draw.

Fewer survivors lose half their balance, and more of them end above 100. Above 170, the difference nearly disappears. So the search mostly keeps calm combos: they lose less, but they are only slightly more likely to win big. About 90% of the survivors still ended the year at 100 or below.

Limits:

- It is one year of data.
- Balances of 50 or less are not saved, so the average of each group can't be calculated.
- The search used 170 for two-year periods. Over one year, the same pace is about 130.

Run it with `python overfitting_test.py`. It needs `data/round3_params.npy`, and with the saved candles it takes under a minute.

## How the engine is checked

The GPU kernel's results are checked against a CPU simulation, and the two agree. A bug that made ADX 14 times too small was found and fixed.

A second check runs the survivors of the third step again on 2022–24 and compares every balance with the saved file. It found another bug: the code turned the ADX period n into a row of the ADX matrix by subtracting a fixed 2, instead of the first value of the n range. When the range didn't start at 2, the saved n values came out 2 smaller than the periods actually tested, and the highest values could point past the end of the matrix. That is why a quarter of the rows no longer matched. The code now uses the first value of the range, and a run stops with an error if an n or signal index is outside its matrix. The saved round files (not in this repository) were corrected, and the originals were kept.

A count of the candles found a third bug. 2024 should have 366 × 96 = 35,136 fifteen-minute candles, but the download returned 35,184: it repeated the candle at every boundary between two requests, 47 times a year, and added one candle from the next year. The download now gets each candle exactly once, with UTC times, and the results above come from the corrected candles.

## The heatmap tool

For one pair of parameters, the tool draws six heatmaps of the survivors in each cell: median score, count, capped sum, P90, spread and drawdown. The aim is to find stable regions instead of single lucky winners.

## How to run it

You need an NVIDIA GPU and Python 3.14. Install the packages:

```
python -m pip install -r requirements.txt
```

Then, in this folder:

- `python data.py` downloads the BTC/USDT 15-minute candles for 2018–2025 once and saves them in `data/`. Later runs read them from there instead of downloading.
- `python main.py` takes the candles from the saved file, or downloads them from Binance if the file doesn't cover the period. It runs the three search rounds on the GPU, saves the survivors in `data/` and checks them on 2024–25. This takes hours and a lot of disk space.
- `python ui.py` does the same, with parameter ranges you enter in a window. The NEW GRAPH button draws the six heatmaps from `data/round3_params.npy` in a new tab. You choose the two parameters in the drop-down menus. If `data/round3_params.npy` doesn't exist, an error message appears.
- `python graph.py` draws the six heatmaps from `data/round3_params.npy`.
- `python overfitting_test.py` runs the overfitting test described above.
- `python -m pytest` runs the tests.

No API key is needed: the candles come from Binance's public API.

## Next

New strategies, with a rework of backtest_kernel.cu.
