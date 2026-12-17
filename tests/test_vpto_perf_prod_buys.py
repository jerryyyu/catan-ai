import unittest

from catan_ai.engine import RESOURCES
from scripts.vpto_perf_prod_buys import possible


class PurchaseBound(unittest.TestCase):
    def setUp(self):
        self.hand = dict.fromkeys(RESOURCES, 0)
        self.hand.update(grain=1, ore=1, wool=1)

    def test_spend_and_free_roads(self):
        before = self.hand.copy()
        for kind in ['build_city', 'build_settlement']:
            self.assertFalse(possible(self.hand, [dict(type=kind)]))
        self.assertTrue(possible(self.hand, [dict(type='build_road')]))
        self.assertEqual(self.hand, before)

    def test_port_and_plenty(self):
        self.hand.update(grain=3, ore=0)
        trade = dict(type='bank_trade', give='grain', receive='ore')
        self.assertTrue(possible(self.hand, [trade]))
        self.hand.update(grain=2)
        self.assertFalse(possible(self.hand, [trade]))
        plenty = dict(type='play_development', card='year_of_plenty', resources=['grain', 'grain'])
        self.assertTrue(possible(self.hand, [plenty, trade]))

    def test_unknown_income_goes_to_engine(self):
        self.hand.update(wool=0)
        for move in [dict(type='play_development', card='monopoly'), dict(type='unknown')]:
            self.assertTrue(possible(self.hand, [move]))
