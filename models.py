from dataclasses import dataclass
import numpy as np
import cupy as cp
from typing import Iterable
axis_names = {"N":1,"LONG":2,"SHORT":3,"BAR":4,"STOP":5,"TAKE":6,"LEVERAGE":7}
time_intervals = {"1s":1000,"1m":60000,"3m":180000,"5m":300000,"15m":900000,"30m":1800000,"1h":3600000,"2h":7200000,"4h":14400000,"6h":21600000,"8h":28800000,"12h":43200000,"1d":86400000,"3d":259200000,"1w":604800000}
@dataclass
class Grid:
    y_values: range
    x_values : range
    medians: np.ndarray
    counts :    np.ndarray
    capped_sum: np.ndarray
    p10 : np.ndarray
    p90  : np.ndarray
    spread: np.ndarray
    drawdown : np.ndarray
@dataclass
class Ranges:
    leverage: Iterable
    stop: Iterable
    take: Iterable
    n: Iterable
    long_window: Iterable
    bar: Iterable


@dataclass
class MarketData:
    prices_close: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    volume: np.ndarray
    open_times: np.ndarray
    T: int


@dataclass
class DataForKernelGPU:
    prices: cp.ndarray
    highs: cp.ndarray
    lows: cp.ndarray
    adx_matrix: cp.ndarray
    T: int




@dataclass
class Signals:
    matrix: cp.ndarray
    reverse_map: dict
    map_of_signals: dict


class NoSurvivorsError(Exception):
    pass

@dataclass
class BestStrategyData:
    best_n: int
    best_long: int
    best_short: int
    best_bar: int
    best_stop: int
    best_take: int
    best_leverage: int
    best_balance: float
    best_score: float

@dataclass
class SurvivorsData:

    survivors: np.ndarray
@dataclass
class IndicatorData:
    adx: dict[int, np.ndarray]
    division: np.ndarray
@dataclass
class TrainingOutput:
    market_data: MarketData
    best_strategy: BestStrategyData
    survivors: SurvivorsData
    indicators: IndicatorData
    signals: Signals
