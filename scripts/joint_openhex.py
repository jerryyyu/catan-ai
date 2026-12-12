"""Full-game joint supervision from event-verified OpenHex logs."""

from collections import namedtuple
from dataclasses import replace
from functools import cache, lru_cache
from types import FunctionType, SimpleNamespace
from itertools import combinations_with_replacement

from catan_ai.engine import RESOURCES
from catan_ai.unified_history import HISTORY
from scripts.joint_inputs import bundle, joint_inputs
from scripts.openhex_clone_data import GameExtractor, fold_steps, ohr, res_map
from tools.openhex.clone import OFFER_SHAPES, discard_sets, offer_candidates, offer_key

Candidate = namedtuple('Candidate', 'action')


def menu(decision, obs, *, made=(), max_offers=0, acceptors=()):
    """Broadcast offers have no fixed partner. Confirmations select a public acceptor."""
    hand = obs.players[obs.seat].resources
    if decision == 'offer_settle':
        return [dict(type='settle', partner=p) for p in [None, *sorted(acceptors)]]
    if decision == 'discard':
        return [dict(type='discard', resources={r.value: n for r, n in cards.items()})
                for cards in discard_sets(hand, obs.discard_remaining[obs.seat])]
    moves = list(obs.actions)
    if decision == 'actions' and len(made) < max_offers:
        for give, receive, _ in offer_candidates(obs, obs.seat, made):
            moves.append(dict(type='offer_trade', give={r.value: n for r, n in give.items()},
                              receive={r.value: n for r, n in receive.items()}))
        for card in RESOURCES:
            if not hand[card]:
                continue
            give = {card.value: 1}
            for a, b in combinations_with_replacement([r for r in RESOURCES if r != card], 2):
                receive = {a.value: 2} if a == b else {a.value: 1, b.value: 1}
                if offer_key(give, receive) not in made:
                    moves.append(dict(type='offer_trade', give=give, receive=receive))
    return moves


@cache
def all_templates():
    # Enumerate once with enough of each resource for every supported shape.
    # Keep the reference generator's order. Store no mutable offers or hands.
    player = SimpleNamespace(resources=dict.fromkeys(RESOURCES, max(max(shape) for shape in OFFER_SHAPES)))
    view = SimpleNamespace(players=[player], seat=0, actions=())
    return tuple((tuple((i, m['give'][r.value]) for i, r in enumerate(RESOURCES) if r.value in m['give']),
                  offer_key(m['give'], m['receive']), tuple(m['give'].items()), tuple(m['receive'].items()))
                 for m in menu('actions', view, max_offers=1))


@lru_cache(maxsize=1024)
def offer_templates(counts):
    return tuple((key, give, get) for need, key, give, get in all_templates()
                 if all(counts[i] >= n for i, n in need))


def replay_menu(decision, obs, *, made=(), max_offers=0, acceptors=()):
    if decision != 'actions' or len(made) >= max_offers:
        return menu(decision, obs, made=made, max_offers=max_offers, acceptors=acceptors)
    hand = obs.players[obs.seat].resources
    counts = tuple(hand[r] for r in RESOURCES)
    return [*obs.actions, *(dict(type='offer_trade', give=dict(give), receive=dict(get))
                            for key, give, get in offer_templates(counts) if key not in made)]


class JointExtractor(GameExtractor):
    """Reuse the bridge's action mapping and turn bookkeeping, without T9 inference."""

    def __init__(self, replay, encoder=None):
        self.encoder = encoder
        super().__init__(replay, {p['name'] for p in replay['players']}, 3, self, False)
        self.order = replay['turnOrder']
        self.history = []
        self.rows = []

    seat_view = staticmethod(ohr.seat_view)

    def view(self, state, color):
        from openhex.json_codec import to_json
        full = to_json(state)
        # The first state after a roll reveals the dice. The roll decision
        # itself has already been emitted and must never see its own result.
        self.complete_roll(full.get('dice'))
        # Capture privileged counts as labels only, before filtering the actor view.
        hands = {p['color']: bundle(res_map(p['hand'])) for p in full['players']}
        seat = self.order.index(color)
        self.belief = [hands[self.order[(seat + i) % 4]] for i in range(1, 4)]
        # Remove immutable terrain before the privacy filter deep-copies the
        # fresh serialization. The same reference helper is idempotent.
        from openhex.json_codec import strip_static_board
        strip_static_board(full)
        return self.seat_view(full, color)

    def complete_roll(self, dice):
        if self.history and self.history[-1]['action']['type'] == 'roll':
            if not dice:
                raise ValueError('missing public dice following roll')
            self.history[-1]['rolled'] = dice['die1'] + dice['die2']

    def build(self, decision, obs, seat, *, offer=None, **kwargs):
        choose_menu = replay_menu if self.encoder is not None else menu
        options = choose_menu(decision, obs, **kwargs)
        self.pending.append((obs, options, offer))
        return [Candidate(action) for action in options]

    def on_action(self, state, action):
        self.pending = []
        super().on_action(state, action)
        if self.unmapped:
            raise ValueError(f'unmapped decisions: {self.unmapped}')
        if len(self.pending) != len(self.decisions):
            raise ValueError('missing decision context')
        for (obs, options, offer), row in zip(self.pending, self.decisions):
            seat = obs.seat
            if seat != self.order.index(row['color']):
                raise ValueError('seat order changed')
            view = replace(obs, events=tuple(self.history[-HISTORY:]))
            inputs = joint_inputs(view, candidates=options, settlement_offer=offer, encoder=self.encoder)
            index = row['chosen']
            labels = dict(policy=index if len(options) > 1 else -100, belief=self.belief)
            self.rows.append((inputs, labels, seat, row['decision']))
            chosen = options[index]
            # A discard bundle is private even after the action.
            public = dict(type='discard') if chosen['type'] == 'discard' else chosen
            self.history.append(dict(seat=seat, action=public))
        self.decisions.clear()


@cache
def typed_fold():
    """Bind a private copy of the replay driver to the pinned typed engine.

    Keep the reference driver's legality, event and invariant checks unchanged.
    No global mutation, including when an inconsistent replay raises.
    """
    from tools.openhex.fast_state_copy import fast_engine_type

    engine = SimpleNamespace(**{**vars(ohr.reference()), 'OpenHexEngine': fast_engine_type()})
    adapter = SimpleNamespace(**{**vars(ohr), 'reference': lambda: engine})
    return FunctionType(fold_steps.__code__, {**fold_steps.__globals__, 'ohr': adapter})


def prepared_reconstruction(board):
    """Bind one verified static board to a private copy of the bridge function."""
    from copy import deepcopy
    from tools.openhex.state import reconstruct, engine_board

    snapshot = deepcopy(board)
    prepared = engine_board(snapshot)

    def lookup(static):
        if static != snapshot:
            raise ValueError('static replay board changed')
        return prepared

    fn = FunctionType(reconstruct.__code__, {**reconstruct.__globals__, 'engine_board': lookup},
                      reconstruct.__name__, reconstruct.__defaults__, reconstruct.__closure__)
    fn.__kwdefaults__ = reconstruct.__kwdefaults__
    return fn


class StaticExtractor(JointExtractor):
    """Greedy replay only. Use the original handler for composite actions and offers."""

    def __init__(self, replay, encoder):
        super().__init__(replay, encoder)
        self.reconstruct = prepared_reconstruction(self.board)

    def record(self, view, color, decision, chosen, *, offer=None, raw=None, settle=None):
        from scripts.openhex_clone_data import chosen_engine, key_of, Unmapped
        from tools.openhex.decide import normalized, openhex_allowed

        if (decision == 'offer_settle' or (raw and raw['type'] == 'playKnight')
                or (chosen and chosen['type'] == 'offer_trade')):
            return super().record(view, color, decision, chosen, offer=offer, raw=raw, settle=settle)
        game, obs, ctx = self.reconstruct(view, color, self.board, decision=decision, offer=offer,
                                          trade_answers=self.trade_answers())
        seat = ctx['seat']
        obs = replace(obs, actions=openhex_allowed(obs, ctx, game))
        chosen = normalized(chosen if chosen is not None else chosen_engine(raw, ctx, game, seat))
        if chosen['type'] == 'offer_trade':
            raise ValueError('unexpected implicit offer')
        kw = {}
        if decision == 'actions':
            kw = dict(made=list(self.made_now(color, int(view.get('turnNumber', 0)))), max_offers=self.max_offers)
        candidates = self.build(decision, obs, seat, **kw)
        # All legal options still enter the model. Skip serializing unrelated
        # offer keys when looking up a demonstrated non-offer.
        want = key_of(chosen)
        for i, c in enumerate(candidates):
            if c.action['type'] == chosen['type'] and key_of(normalized(c.action)) == want:
                self.decisions.append(dict(decision=decision, color=color, chosen=i))
                return
        raise Unmapped(f'chosen_not_in_candidates_{decision}')


@cache
def _owned_filter():
    """Bind the pinned filter privately. Only a fresh one-seat serialization is consumed."""
    fn = ohr.hidden_info().filter_state_for_player
    return FunctionType(fn.__code__, {**fn.__globals__, 'copy': SimpleNamespace(deepcopy=lambda x: x)},
                        fn.__name__, fn.__defaults__, fn.__closure__)


def owned_view(fresh, color):
    from openhex.json_codec import convert_state_field_names, strip_static_board
    filtered = _owned_filter()(fresh, color)
    strip_static_board(filtered)
    return convert_state_field_names(filtered)


class OwnedExtractor(StaticExtractor):
    """Consume the private JSON once, after the label snapshot and before reconstruction."""

    seat_view = staticmethod(owned_view)


def openhex_rows(replay, *, typed=False, encoder=None, static=False, owned=False):
    if owned and not static:
        raise ValueError('owned view requires static replay')
    extractor = (OwnedExtractor if owned else StaticExtractor if static else JointExtractor)(replay, encoder)
    driver = typed_fold() if typed else fold_steps
    final = driver(replay, extractor.on_action)
    winner = final.winner.value
    bots = {p['color']: p['botId'] for p in replay['players']}
    if len(bots) != 4 or bots[winner] != replay['winnerBotId']:
        raise ValueError('winner mismatch')
    rows = []
    for inputs, labels, seat, phase in extractor.rows:
        labels['value'] = (extractor.order.index(winner) - seat) % 4
        # The setup road decision is the same actor's post-settlement state.
        if phase == 'setup_road':
            labels['placement_value'] = labels['value']
        rows.append((inputs, labels))
    return rows


CONTINUATION_SHA = 'd46d641876d4996fed006119f675060ef9f395308cde5e70069f063d72f1b909'
CONTINUATION_HEAD = 'a5abec3c907fb6bbc1b848ff16b3c3bf2095c7d5'


def continuation_games(root, index):
    """Only fully sealed shards guaranteed in train even if every prior attempt succeeded."""
    import hashlib
    import json
    from scripts.openhex_build import verify
    from scripts.openhex_catanrl_corpus import verify_shard

    raw = (root / 'ready.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTINUATION_SHA:
        raise ValueError('unknown continuation declaration')
    cfg = json.loads(raw)
    if index < 0 or (index + 1) * cfg['shard_games'] > cfg['selection']['train_completed_games']:
        raise ValueError('shard could intersect held-out games')
    receipt, inventory, _ = verify_shard(root, index, cfg, CONTINUATION_SHA)
    if (receipt['source'] != {'head': CONTINUATION_HEAD, 'dirty': False}
            or receipt['openhex'] != verify() or receipt['comparator']['variant'] != cfg['variant']):
        raise ValueError('continuation producer mismatch')
    yield from _continuation_prefix(root, index, receipt, inventory, None)


def _continuation_prefix(root, index, receipt, inventory, count):
    import gzip
    import hashlib
    import json
    from itertools import islice

    records = (g for g in receipt['games'] if g['exported'])
    with gzip.open(root / f'shard-{index:05d}.jsonl.gz') as stream:
        lines = stream
        if count is not None:
            records, inventory, lines = islice(records, count), inventory[:count], islice(stream, count)
        for game, entry, line in zip(records, inventory, lines, strict=True):
            if entry['seed'] != game['seed'] or hashlib.sha256(line).hexdigest() != entry['sha256']:
                raise ValueError('replay changed after verification')
            if game['native_fallbacks'] == 0:
                yield json.loads(line)


def continuation_tail(root, index):
    """Expensive opt-in for the final training shards. Count exports before filtering."""
    import hashlib
    import json
    from scripts.openhex_build import verify
    from scripts.openhex_catanrl_corpus import verify_shard

    raw = (root / 'ready.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTINUATION_SHA:
        raise ValueError('unknown continuation declaration')
    cfg = json.loads(raw)
    size = cfg['shard_games']
    limit = cfg['selection']['train_completed_games']
    if index < limit // size or index * size >= cfg['seeds'][1]:
        raise ValueError('outside continuation tail')
    build = verify()
    comparator = None
    start = 0
    digests = []
    for i in range(index + 1):
        if start >= limit:
            raise ValueError('held-out continuation shard')
        receipt, inventory, digest = verify_shard(root, i, cfg, CONTINUATION_SHA)
        if (receipt['source'] != {'head': CONTINUATION_HEAD, 'dirty': False}
                or receipt['openhex'] != build or receipt['comparator']['variant'] != cfg['variant']
                or (i and receipt['comparator'] != comparator)):
            raise ValueError('continuation producer mismatch')
        comparator = receipt['comparator']
        digests.append(digest)
        if i != index:
            start += len(inventory)
    count = min(limit - start, len(inventory))
    exported = [g for g in receipt['games'] if g['exported']]
    expected = [g['seed'] for g in exported[:count] if g['native_fallbacks'] == 0]
    boundary = dict(config_sha256=CONTINUATION_SHA, receipt_sha256=digests,
                    start=start, count=count, train_limit=limit)
    return _continuation_prefix(root, index, receipt, inventory, count), expected, boundary


def check_tail_seals(root, boundary):
    from scripts.artifact_guard import sha256

    if (sha256(root / 'ready.json') != boundary['config_sha256']
            or any(sha256(root / f'shard-{i:05d}.receipt.json') != digest
                   for i, digest in enumerate(boundary['receipt_sha256']))):
        raise ValueError('continuation seals changed')


MILESTONE_SHA = 'da75585cca255ef5d87930b753cb632edfcc2f10ab15b76434ab777c2023b51f'


def milestone_interval(manifest, index):
    """Count completed games before filtering fallbacks, including at the split."""
    if (manifest['selection_kind'] != 'early-training-prefix'
            or manifest['split'] != {'train': [0, 95000], 'test': [95000, 5000]}
            or index not in range(len(manifest['shards']))):
        raise ValueError('unexpected milestone partition')
    start = sum(s['completed'] for s in manifest['shards'][:index])
    count = min(manifest['shards'][index]['completed'], 95000 - start)
    if count <= 0:
        raise ValueError('held-out milestone shard')
    return start, count


def milestone_games(root, index):
    """Return the exact train prefix of a verified original CatanRL shard."""
    import gzip
    import hashlib
    import json
    from scripts.openhex_build import verify
    from scripts.openhex_catanrl_corpus import verify_shard

    raw = (root / 'DONE.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MILESTONE_SHA:
        raise ValueError('unknown milestone seal')
    manifest = json.loads(raw)
    start, count = milestone_interval(manifest, index)
    shard = manifest['shards'][index]
    raw_index = (root / 'games.jsonl').read_bytes()
    if hashlib.sha256(raw_index).hexdigest() != manifest['index_sha256']:
        raise ValueError('milestone index mismatch')
    selected = raw_index.splitlines()[start:start + count]
    receipt, inventory, digest = verify_shard(root, index, manifest['config'], manifest['config_sha256'])
    if (shard['shard'] != index or digest != shard['receipt_sha256']
            or len(inventory) != shard['completed'] or receipt['data_sha256'] != shard['data_sha256']
            or any(receipt[k] != v for k, v in manifest['identity'].items())
            or receipt['openhex'] != verify()):
        raise ValueError('milestone producer mismatch')
    entries = [g for g in receipt['games'] if g['exported']]
    expected = []
    for i, (item, line) in enumerate(zip(inventory[:count], selected, strict=True)):
        if json.loads(line) != dict(item, split='train', index=start + i):
            raise ValueError('milestone selection mismatch')
        if entries[i]['native_fallbacks'] == 0:
            expected.append(item['seed'])

    def read():
        with gzip.open(root / f'shard-{index:05d}.jsonl.gz') as stream:
            for game, item in zip(entries[:count], inventory[:count], strict=True):
                line = stream.readline()
                if hashlib.sha256(line).hexdigest() != item['sha256']:
                    raise ValueError('milestone replay changed after verification')
                if game['native_fallbacks'] == 0:
                    yield json.loads(line)
    return read(), expected
