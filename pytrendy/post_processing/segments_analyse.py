"""**Add Metrics and Rank Trend Segments**"""

import pandas as pd
import numpy as np


CHANGE_RANK_DIRECTIONS = ('Any', 'Up/Down', 'Up', 'Down', 'Flat', 'Noise')


def analyse_segments(df: pd.DataFrame, value_col: str, segments: list[dict], change_rank_direction: str = 'Any') -> list[dict]:
    """
    Enhances trend segments with quantitative metrics and rankings.

    This function compares signal behaviour before and after each trend period to characterize
    the magnitude and clarity of change. 

    It computes descriptors that reflect how the signal
    transitions from a pretreatment state (before the trend) to a post-treatment state (after the trend),
    helping to validate the significance of each detected segment.

    Metrics added include:
    
    - Percent change (based on start/end values)

    - Duration in index steps

    - Cumulative total change (sum of diffs)

    - Signal-to-noise ratio (SNR)

    - Change rank (based on total change magnitude)

    These enhancements support downstream filtering, ranking, and visualization.

    Args:
        df (pd.DataFrame): 
            Time series DataFrame containing signal, noise, and smoothed columns.
        value_col (str): 
            Name of the column containing the signal to analyse.
        segments (list): 
            List of segment dictionaries with `'start'`, `'end'`, and `'direction'`.
        change_rank_direction (str, optional):
            Which segments are ranked by change. One of `'Any'`, `'Up/Down'`, `'Up'`, `'Down'`, `'Flat'`, `'Noise'`.
            Segments outside the chosen set get no `'change_rank'`. Defaults to `'Any'`, which ranks every segment.

    Returns:
        list: 
            A list of enhanced segment dictionaries with additional keys:
            - `'total_change'`, `'pct_change'`, `'mltp_change'`, `'steps'`, `'SNR'`, `'change_rank'`
    """
    segments_enhanced = []
    for segment in segments:
        segment_enhanced = segment.copy()
        df_segment = df.loc[segment['start']:segment['end']]

        # Calculate relative change from first point to last point of trend.
        val_start = df_segment[value_col].iloc[0]
        val_end = df_segment[value_col].iloc[-1]
        segment_enhanced['pct_change'] = (float(val_end / val_start - 1) if val_start != 0 else np.nan)
        segment_enhanced['mltp_change'] = (float(val_end / val_start) if val_start != 0 else np.nan)

        # Calculate steps & cumulative total change
        steps = segment['end'] - segment['start']
        if steps == 0: 
            steps = 1 # edge case for 1 step flat between noise spike & trend
        segment_enhanced['steps'] = steps # set steps

        # Calculate cumulative total change
        segment_enhanced['total_change'] = float(df_segment[value_col].diff().sum())

        # Calculate Signal to Noise Ratio
        signal_power = np.mean(df_segment['signal']**2)
        noise_power = np.mean(df_segment['noise']**2)
        segment_enhanced['SNR'] = float(10 * np.log10(signal_power / noise_power)) if noise_power != 0 else np.nan
        segments_enhanced.append(segment_enhanced)

    # Establish time index, earliest to latest
    for i, _ in enumerate(segments_enhanced):
        segments_enhanced[i]['time_index'] = i+1

    # Rank change, by steepest to shallowest change, among the segments in the chosen direction
    if change_rank_direction not in CHANGE_RANK_DIRECTIONS:
        raise ValueError(f"change_rank_direction must be one of {list(CHANGE_RANK_DIRECTIONS)}, got {change_rank_direction!r}")
    allowed_directions = {'Up', 'Down'} if change_rank_direction == 'Up/Down' else {change_rank_direction}
    ranked_segments = [seg for seg in segments_enhanced if change_rank_direction == 'Any' or seg['direction'] in allowed_directions]
    sorted_segments = sorted(ranked_segments, key=lambda x: abs(x.get('total_change', 0)), reverse=True)
    for i, seg in enumerate(sorted_segments):
        j = seg['time_index'] - 1
        segments_enhanced[j]['change_rank'] = int(i+1)

    return segments_enhanced