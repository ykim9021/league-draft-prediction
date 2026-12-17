import unittest
from lol_draft_predictor.model.features import RawStats, _loo_champ_rate, _shrink


class DraftFeatures(unittest.TestCase):
    def test_sparse_win_rate(self):
        self.assertAlmostEqual(_shrink(2, 2), 7 / 12)
        self.assertEqual(_shrink(0, 0), 0.5)

    def test_current_outcome_cancels(self):
        # Before this game, the champion had one win in three appearances.
        key = ("Example", "Top")
        for won in (False, True):
            stats = RawStats()
            stats.champ_games[key] = 4
            stats.champ_wins[key] = 1 + int(won)
            self.assertAlmostEqual(_loo_champ_rate(["Example"], won, stats), 6 / 13)

class TestReplay(unittest.TestCase):
    def test_no_future_or_simultaneous_outcomes(self):
        from forecast import replay
        import pandas as pd
        import numpy as np
        data = pd.DataFrame(dict(Team1="A",Team2="B",Team1Picks=[list("abcde")]*4,
                                 Team2Picks=[list("fghij")]*4,Winner=[1,1,2,2],
                                 DateTime_UTC=[1,1,2,3]))
        X,h = replay(data)
        np.testing.assert_array_equal(X[:2],0)
        self.assertGreater(X[2,0],0)
        data.loc[2,"Winner"] = 1
        changed,_ = replay(data)
        np.testing.assert_array_equal(X[:3],changed[:3])
        self.assertNotEqual(X[3,0],changed[3,0])
        self.assertAlmostEqual(sum(h.rating.values()),0)
