"""
Tests for method_params validation in detect_trends.
"""

import pytest
import pytrendy as pt


class TestMethodParams:
    """Tests for method_params behaviour in detect_trends."""

    @pytest.mark.core
    def test_is_abrupt_padded_deprecation_warning(self):
        """Test that passing is_abrupt_padded in method_params raises a DeprecationWarning."""
        df = pt.load_data('series_synthetic')
        with pytest.warns(DeprecationWarning, match="is_abrupt_padded.*deprecated.*abrupt_padding"):
            pt.detect_trends(
                df,
                date_col='date',
                value_col='abrupt',
                plot=False,
                method_params=dict(is_abrupt_padded=True)
            )


class TestChangeRankDirection:
    """Tests for the change_rank_direction key in method_params."""

    @staticmethod
    def _detect(change_rank_direction=None, value_col='gradual', plot=False):
        df = pt.load_data('series_synthetic')
        method_params = {} if change_rank_direction is None else dict(change_rank_direction=change_rank_direction)
        return pt.detect_trends(df, date_col='date', value_col=value_col, plot=plot, method_params=method_params)

    @staticmethod
    def _ranks(results, directions):
        return sorted(seg['change_rank'] for seg in results.segments if seg['direction'] in directions)

    @pytest.mark.core
    def test_default_matches_any(self):
        """Test that omitting the key ranks every segment, the same as 'Any'."""
        default = self._detect()
        explicit = self._detect('Any')
        assert [s['change_rank'] for s in default.segments] == [s['change_rank'] for s in explicit.segments]
        assert self._ranks(default, {'Up', 'Down', 'Flat', 'Noise'}) == list(range(1, len(default.segments) + 1))

    @pytest.mark.core
    @pytest.mark.parametrize('option, ranked', [
        ('Up/Down', {'Up', 'Down'}),
        ('Up', {'Up'}),
        ('Down', {'Down'}),
        ('Flat', {'Flat'}),
    ])
    def test_only_chosen_directions_are_ranked(self, option, ranked):
        """Test that only the chosen directions get a contiguous change_rank starting at 1."""
        results = self._detect(option)
        for seg in results.segments:
            assert ('change_rank' in seg) == (seg['direction'] in ranked)
        n_ranked = sum(seg['direction'] in ranked for seg in results.segments)
        assert self._ranks(results, ranked) == list(range(1, n_ranked + 1))

    @pytest.mark.core
    def test_rank_one_is_steepest_in_chosen_direction(self):
        """Test that rank 1 is the largest absolute total_change within the chosen direction."""
        results = self._detect('Up')
        ups = [seg for seg in results.segments if seg['direction'] == 'Up']
        top = max(ups, key=lambda seg: abs(seg['total_change']))
        assert top['change_rank'] == 1

    @pytest.mark.core
    def test_best_follows_ranked_trends(self):
        """Test that .best is the best ranked trend, or None when no trend was ranked."""
        assert self._detect('Up').best['direction'] == 'Up'
        assert self._detect('Down').best['direction'] == 'Down'
        assert self._detect('Flat').best is None

    @pytest.mark.core
    def test_invalid_option_raises(self):
        """Test that an unknown option raises a ValueError listing the valid ones."""
        with pytest.raises(ValueError, match="change_rank_direction must be one of"):
            self._detect('Sideways')

    @pytest.mark.core
    def test_option_matching_no_segment(self):
        """Test that an option matching no segment leaves every segment unranked without crashing."""
        results = self._detect('Noise')
        assert all('change_rank' not in seg for seg in results.segments)
        assert results.best is None
        assert 'change_rank' not in results.df_summary.columns

    @pytest.mark.core
    def test_print_summary_without_ranked_trend(self, capsys):
        """Test that print_summary reports when trends exist but none were ranked."""
        self._detect('Flat').print_summary()
        assert 'No trend was ranked' in capsys.readouterr().out

    @pytest.mark.plot
    @pytest.mark.parametrize('option', ['Any', 'Up', 'Down', 'Flat'])
    def test_plot_runs_with_each_option(self, option):
        """Test that plotting works when only some segments carry a change_rank."""
        import matplotlib
        matplotlib.use('Agg')
        self._detect(option, plot=True)
