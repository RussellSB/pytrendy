"""**Structured Access to Detection Results**"""

import pandas as pd
import numpy as np
from collections import Counter
import math

_RENAMED_COLUMNS = {'days': 'steps'}  # old name -> new name, renamed in v2.0.0


class _ResultsFrame(pd.DataFrame):
    """``DataFrame`` that explains renamed result columns instead of raising a bare ``KeyError``."""

    @property
    def _constructor(self):
        return pd.DataFrame

    def __getitem__(self, key):
        if isinstance(key, str) and key in _RENAMED_COLUMNS and key not in self.columns:
            new = _RENAMED_COLUMNS[key]
            raise KeyError(
                f"'{key}' was renamed to '{new}' in pytrendy 2.0.0, as it counts index steps rather "
                f"than days. Use ['{new}'] instead, or pin pytrendy<2.0.0 to keep '{key}'."
            )
        return super().__getitem__(key)


class PyTrendyResults: 
    """
    Wrapper class for accessing and analysing detected trend segments.

    This class provides utilities for summarizing, filtering, and exporting trend segments
    detected by the `detect_trends` pipeline. It encapsulates both raw segment data and
    enhanced metrics such as rankings and signal-to-noise ratios.
    """

    def __init__(self, segments: list[dict], index_type: str = 'date') -> None:
        """
        Initializes the results object with a list of segments.

        Args:
            segments (list):
                List of dictionaries representing individual trend segments.
            index_type (str):
                The type of the index used for the segments (``'date'``, ``'datetime64'``,
                ``'integer'``, ``'float'``, or ``'string'``). Used to label segment boundaries
                in ``print_summary`` (e.g. ``'dates'`` vs ``'indexes'``). Defaults to ``'date'``.
        """
        self.segments = segments
        self.trend_segments = [seg for seg in self.segments if 'trend_class' in seg] # Get segments that are trends (exclude flats and noise)
        
        self.index_type = index_type

        self.set_best()
        self.set_df()
        self.set_summary()

    def set_best(self) -> None:
        """
        Selects the best trend segment by lowest ``change_rank``.

        Sets ``self.best`` to the trend segment with the lowest ``change_rank`` (derived from
        each segment's cumulative ``total_change``). Sets ``self.best`` to ``None`` when no
        trend segments exist.
        """
        if len(self.trend_segments) == 0:
            self.best = None
            return
        self.best = min(self.trend_segments, key=lambda x: x.get('change_rank', math.inf))

    def set_summary(self) -> None:
        """
        Computes and stores summary statistics for trend segments.

        Sets ``self.summary`` to counts by direction and trend class, plus the highest total
        change. Sets ``self.df_summary`` to a tabular overview of the segments, indexed by
        ``time_index``.
        """
        summary = {}

        # Exit if nothing to report on
        if len(self.segments) == 0:
            summary['df'] = pd.DataFrame()
            return

        # Count the number of segments per direction type (Up, Down, Flat, Noise)
        direction_counts = Counter(seg["direction"] for seg in self.segments)
        summary["direction_counts"] = dict(direction_counts)
        
        # Count number of segments per trend classs (abrupt, gradual)
        trend_class_counts = Counter(seg["trend_class"] for seg in self.trend_segments)
        summary["trend_class_counts"] = dict(trend_class_counts)

        # Get array of total change from trends and get max (best) total change
        changes = [seg.get("total_change", 0) for seg in self.trend_segments]
        summary['highest_total_change'] = np.max(changes) if len(changes) > 0 else None

        # Set summary df (without extra details)
        df = pd.DataFrame(self.segments)

        cols = ['time_index', 'direction', 'start', 'end', 'steps', 'total_change', 'change_rank']
        if len(changes) > 1:  #  only include trend_class if atleast one trend exists
            cols += ['trend_class']
        df = df[cols]

        df = df.set_index('time_index')
        self.df_summary = _ResultsFrame(df)

        # Set summary
        self.summary = summary

    def print_summary(self) -> None:
        """
        Prints a readable summary of detected trends.

        Includes counts, best segment info, and a full tabular display.
        """

        uptrends = self.summary['direction_counts']['Up'] if 'Up' in self.summary['direction_counts'] else 0
        downtrends = self.summary['direction_counts']['Down'] if 'Down' in self.summary['direction_counts'] else 0
        flats = self.summary['direction_counts']['Flat'] if 'Flat' in self.summary['direction_counts'] else 0 
        noise = self.summary['direction_counts']['Noise'] if 'Noise' in self.summary['direction_counts'] else 0 
        print(f'Detected: \n- {uptrends} Uptrends. \n- {downtrends} Downtrends.\n- {flats} Flats.\n- {noise} Noise.\n')

        descriptor = 'dates'
        if self.index_type in ['integer', 'float']:
            descriptor = 'indexes'
        elif self.index_type in ['string']:
            descriptor = 'labels'

        if len(self.filter_segments(direction='Up/Down')) == 0:
            print('Detected no trends...')
            return
        else:
            print(f'The best detected trend is {self.best["direction"]} between {descriptor} {self.best["start"]} - {self.best["end"]}\n')

        print('Full Results:')
        print('-------------------------------------------------------------------------------\n', 
              self.df_summary,
            '\n-------------------------------------------------------------------------------')

    def set_df(self) -> pd.DataFrame | None:
        """
        Converts the segment list into a pandas ``DataFrame`` for downstream analysis and export.

        Returns:
            pd.DataFrame | None: An empty ``DataFrame`` when there are no segments; otherwise
                ``None``, with ``self.df`` set as a side effect.
        """
        # Exit if nothing to report on
        if len(self.segments) == 0:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.segments)
        df = df.set_index('time_index')
        self.df = _ResultsFrame(df)

    def filter_segments(self, direction: str = 'Any', sort_by: str = 'time_index', format: str = 'df') -> list | pd.DataFrame:
        """
        Filters and sorts segments based on direction and ranking.

        Args:
            direction (str, optional):
                Filter by trend direction. Options: `'Any'`, `'Up/Down'`, `'Up'`, `'Down'`, `'Flat'`, `'Noise'`.
            sort_by (str, optional):
                Sort segments by `'time_index'` (ascending) or `'change_rank'` (descending).
            format (str, optional):
                Output format. `'df'` returns a DataFrame, `'dict'` returns a list of dictionaries.

        Returns:
            list | pd.DataFrame: Filtered and sorted segments in the specified format.
        """
        segments = self.segments
        if len(segments) == 0:
            return [] # return nothing if edge case

        # Sort segments by index/rank
        if sort_by == 'change_rank':
            segments = sorted(segments, key=lambda x: abs(x.get('total_change', 0)), reverse=True) # descending
        elif sort_by == 'time_index':
            segments = sorted(segments, key=lambda x: abs(x.get('time_index', 0))) # ascending
        else:
            print(f'{sort_by} is not a valid sort_by. Please try one of [\'time_index\', \'change_rank\']')

        # Filter segments by direction
        options = ['Any', 'Up/Down', 'Up', 'Down', 'Flat', 'Noise']
        if direction != 'Any' and direction in options:
            allowed_directions = {'Up', 'Down'} if direction == 'Up/Down' else {direction}
            segments = [seg for seg in segments if seg['direction'] in allowed_directions]
        if direction not in options:
            print(f'{direction} is not a valid direction. Please try one of [\'Any\', \'Up/Down\', \'Up\', \'Down\', \'Flat\', \'Noise\']')


        if format not in ['dict', 'df']:
            print(f'{format} is not a valid format. Please try one of [\'dict\', \'df\']')
        if format=='dict':
            return segments
        elif format == 'df':
            df = pd.DataFrame(segments)
            if len(segments) > 0:
                df = df.set_index('time_index')
            return _ResultsFrame(df)
        
        return segments
