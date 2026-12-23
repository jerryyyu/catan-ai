"""Re-play a recorded OpenHex game action by action on a fresh local table.

    table = open_table(replay)
    for entry in replay['actionLog']:
        ...                       # ``table.view(color)`` / ``table.client(color).get_events(0)``: what that seat saw
        step(table, entry)
    finish(table, replay)

``onpolicy_rows`` saves replays with sorted keys, so a rebuilt hand can hold its resources in another order than the live
one. The reference engine draws a stolen card by position in that order, and a plain re-play then sometimes steals another
card (0.5 to 0.9% of games). The log names every stolen card, so ``open_table`` answers those draws from it. Every other
draw stays the table's own, and ``finish`` requires the whole event log to match.
"""


class LoggedSteals:
    """The table's RNG, except that a resource draw returns the card the log says was stolen."""

    def __init__(self, rng, cards):
        self.rng, self.cards, self.corrected = rng, list(cards), 0

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def choice(self, seq):
        drawn = self.rng.choice(seq)   # always drawn, so the later dice and development cards stay the game's
        if type(drawn).__name__ != 'Resource':
            return drawn
        if not self.cards:
            raise ValueError('the re-played game steals more often than the recorded one')
        want = self.cards.pop(0)
        match = next((card for card in seq if card.value == want), None)
        if match is None:
            raise ValueError(f'the recorded stolen {want} is not in the re-played hand')
        self.corrected += match != drawn
        return match


def open_table(replay):
    from tools.openhex.client import LocalTable, reference
    reference()
    table = LocalTable(replay['seed'])
    if table.colors != replay['turnOrder']:
        raise ValueError('turn order differs from the recording')
    table.client(table.colors[0]).enable_events()
    table.engine.rng = LoggedSteals(table.engine.rng,
                                    [e['resource'] for e in replay['events'] if e['type'] == 'resourceStolen'])
    return table


def step(table, entry):
    if bool(table.submit(entry['color'], entry['action'])['success']) != bool(entry['success']):
        raise ValueError(f'{entry["action"]["type"]} disagrees with the log')


def finish(table, replay):
    """Refuse unless the re-played game emitted exactly the recorded events; returns the corrected steals."""
    if table._events != replay['events']:
        raise ValueError('events differ from the recording')
    if table.engine.rng.cards:
        raise ValueError('recorded steals were not replayed')
    return table.engine.rng.corrected
