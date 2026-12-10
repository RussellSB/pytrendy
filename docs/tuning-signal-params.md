# Tune trend detection windows

Start with the defaults for your sampling cadence. `detect_trends()` chooses
a smoothing window for recognised timestamp frequencies, with a fallback of 15
observations for other frequencies or irregular timestamps. The flat and
noise windows scale with the resulting smoothing window by default. Reach
for `signal_params` when a window needs to match a time scale in your data,
such as a cycle the default smoothing washes out.

## Convert durations to counts

Pass window sizes as observation counts and segment lengths and gaps as
index steps. These counts bypass cadence scaling. For example,
`signal_params={"window_smooth": 15}` on a weekly series uses 15 weekly
observations, with 14 weeks between the first and last points in a full window.

Divide your target duration by the typical interval between observations to
estimate a number of steps. Use the median timestamp gap when the intervals
vary. To span that many steps, count one more observation for the window and
choose the nearest odd count for `window_smooth`. With irregular timestamps,
a fixed count spans different durations across the series.

| Sampling cadence | Target duration | Index steps (approx.) | `window_smooth` (observations) |
| --- | --- | ---: | ---: |
| Every 15 minutes | 24 hours | 96 | 97 |
| Hourly | 24 hours | 24 | 25 |
| Daily | 2 weeks | 14 | 15 |
| Weekly | 4 weeks | 4 | 5 |
| Fortnightly | 8 weeks | 4 | 5 |
| Monthly | 6 months | 6 | 7 |
| Yearly | 4 years | 4 | 5 |

Choose an odd `window_smooth` of at least 3 that fits the series. PyTrendy
shrinks an oversized smoothing window to fit. Use at least two observations
in `window_flat` to calculate a rolling standard deviation.

## Choose a signal parameter

Set only the keys you want to tune. Changing `window_smooth` also changes the
derived flat and noise windows. An explicit `window_flat` or `window_noise`
sets its window directly.

| Key | What it controls | Default |
| --- | --- | --- |
| `window_smooth` | Savitzky-Golay smoothing and slope window, in observations. | Inferred from the cadence, with a fallback of 15, then clamped to the series length. |
| `window_flat` | Rolling standard-deviation window used to find flat regions, in observations. | `int(window_smooth * smooth_factor)` |
| `window_noise` | Rolling mean window for the signal-to-noise ratio (SNR), in observations. | `int(window_smooth * noise_factor)` |
| `smooth_factor` | Fraction of the resolved smoothing window used to derive `window_flat`. | `0.5` |
| `noise_factor` | Fraction of the resolved smoothing window used to derive `window_noise`. | `0.5` |
| `grouping_distance` | Maximum gap between segments eligible for grouping, in steps. | `7` |
| `min_trend_length` | Minimum Up or Down segment length during extraction, in steps. | `3` |
| `min_flat_noise_length` | Minimum Flat or Noise segment length during extraction, in steps. | `1` |
| `threshold_noise` | SNR cutoff in dB for flagging potential noise. | `2.5` |
| `threshold_smooth` | Slope cutoff for directional movement, as a fraction of the signal's interquartile range (IQR). | `0.001` |
| `threshold_flat` | Multiplier applied to the minimum positive rolling standard deviation to set the exceptionally flat cutoff. | `0.835` |

## Combine window settings with detection options

Use `signal_params` to tune windows, gaps, and thresholds. Use `method_params`
to control padding and whether PyTrendy flags and avoids noise. Set
`method_params={"avoid_noise": False}` to turn off noise flagging. Set
`abrupt_padding` or `gradual_padding` in `method_params` to allow the ends of
those segments to extend forward by up to that many steps.

## Compare against the defaults

Compare results before and after tuning on the same data. On the notebook's
fortnightly series, the default window smooths away the cycles. A
seven-observation window recovers alternating uptrends and downtrends.

```python
from pytrendy import detect_trends

results = detect_trends(
    fortnightly,
    value_col="value",
    signal_params={"window_smooth": 7},
)
```

Here `fortnightly` has timestamps in its index. The notebook also shows how
to set a 25-observation smoothing window to span 24 hours on hourly data.

[Run the tuning notebook](examples/tuning_signal_params.ipynb)
