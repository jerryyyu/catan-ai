"""Reconcile finished extraction folders from their slices: exit 1 on a gap, an overlap, a missing shard or too many
refused games. A part's games are its slice's; receipts written at 754a877e carry the whole request's size as ``games``.

    python scripts/joint_pv_reconcile.py FOLDER=SHARDS ...
"""
import json
import pathlib
import sys

OVERALL, PART = .02, .05


def check(folder, shards, games=1000):
    folder = pathlib.Path(folder)
    done, want = (json.loads((folder / n).read_text()) for n in ('DONE.json', 'EXTRACT.json'))
    asked = want.get('request_games', want.get('games'))
    if len(want['shards']) != shards or asked != games:
        raise ValueError(f'{folder.name}: request is {len(want["shards"])} shards x {asked}')
    spans, refused, rows, worst, kinds = {}, 0, 0, 0., {}
    for name in done['parts']:
        r = json.loads((folder / f'{name}.json').read_text())
        lo, hi = r['slice']
        spans.setdefault(name.rsplit('-', 1)[0], []).append((lo, hi))
        refused, rows, worst = refused + len(r['errors']), rows + r['rows'], max(worst, len(r['errors']) / (hi - lo))
        for e in r['errors']:
            kinds[e.split(': ', 1)[1]] = kinds.get(e.split(': ', 1)[1], 0) + 1
    if sorted(spans) != sorted(want['shards']):
        raise ValueError(f'{folder.name}: shards missing')
    for shard, s in spans.items():
        s.sort()
        if s[0][0] != 0 or s[-1][1] != games or any(a[1] != b[0] for a, b in zip(s, s[1:])):
            raise ValueError(f'{folder.name}/{shard}: slices {s} do not cover 0-{games} once')
    asked = shards * games
    print(f'  reconcile {folder.name}: {len(done["parts"])} parts, {asked} games asked, {asked - refused} accepted, '
          f'{refused} refused ({refused / asked:.2%}, worst part {worst:.1%}), {rows} rows; {kinds}')
    if refused / asked > OVERALL or worst > PART:
        raise ValueError(f'{folder.name}: refused games over the limit')


if __name__ == '__main__':
    try:
        for a in sys.argv[1:]:
            f, n = a.rsplit('=', 1)
            check(f, int(n))
    except (ValueError, OSError, KeyError) as exc:
        print(f'  RECONCILE FAILED: {exc}')
        sys.exit(1)
