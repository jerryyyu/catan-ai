"""Build the OpenHex rules comparator from the exact local CatanRL release.

The line ranges refer to the pinned file hashes below. Only the four changes
are stored here. The upstream tree, local overlay and compiled extension stay
under the ignored runs directory.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from .catanrl import CPPANATRON, ROOT, V2_ROOT, verify
from .catanrl_rules_pin import RULE_SOURCES


# Each range is zero-based and half-open, against the original release file.
EDITS = {
    'cppanatron/src/board.cpp': (
        (158, 158, """        bool road_was_cut = false;
"""),
        (170, 177, """            road_was_cut = true;
        }
        if (road_was_cut) {
            int longest = 0;
            for (const auto& [_, length] : road_lengths_) {
                longest = std::max(longest, length);
            }
            road_length_ = longest >= 5 ? longest : 0;
            if (longest < 5) {
                road_color_.reset();
            } else if (!road_color_ || road_lengths_.at(*road_color_) != longest) {
                road_color_.reset();
                for (const auto& [candidate, length] : road_lengths_) {
                    if (length != longest) {
                        continue;
                    }
                    if (road_color_) {
                        road_color_.reset();
                        break;
                    }
"""),
        (178, 179, ''),
        (230, 232, """    // The incremental placement cache may omit opponent endpoints. A trail
    // between two of them needs one of them as a starting vertex.
    std::set<int> road_nodes;
    for (const auto& [built_edge, owner] : roads_) {
        if (owner == color) {
            road_nodes.insert(built_edge.a);
            road_nodes.insert(built_edge.b);
        }
    }
    const int candidate_length = longest_acyclic_path(road_nodes, color);
"""),
        (330, 332, """            if (!is_friendly_road(edge, color) || used.contains(edge)) {
                continue;
            }
            if (is_enemy_node(neighbor, color)) {
                // The terminating road counts, but the settlement blocks continuation.
                best = std::max(best, length + 1);
"""),
    ),
    'cppanatron/src/game.cpp': (
        (133, 138, """    if (is_initial_build_phase()) {
        return std::nullopt;
"""),
        (139, 140, """    const auto seat = static_cast<std::size_t>(current_turn_index_);
    return players_[seat].actual_victory_points >= victory_points_to_win_
        ? std::optional<Color>{colors_[seat]} : std::nullopt;
"""),
    ),
    'cppanatron/src/tracker.cpp': (
        (323, 324, """    const bool constrain_turn = !game.is_initial_build_phase() && !game.winning_color().has_value();
    const auto turn_seat = static_cast<std::size_t>(game.current_turn_index());
"""),
        (329, 332, """        victory_point_caps_[seat] = development_counts_[seat];
        if (constrain_turn && seat == turn_seat) {
            victory_point_caps_[seat] = std::min(victory_point_caps_[seat],
                rules_.victory_points_to_win - 1 - state.victory_points);
        }
"""),
        (910, 913, """        if (!after.is_initial_build_phase()) {
            const int turn = after.current_turn_index();
            const int points = after.players()[static_cast<std::size_t>(turn)].victory_points;
            events.push_back(TrackerEvent::victory_point_cards(
                turn, 0, after.victory_points_to_win() - 1 - points));
"""),
        (914, 915, ''),
        (1161, 1162, """        if (!over && !truth.is_initial_build_phase() && seat == truth.current_turn_index() &&
            state.victory_points + state.development_cards[kVictoryPoint] >=
"""),
        (1175, 1177, """    // In a game in progress the current turn owner has not won. Historical
    // bounds for other seats come from the tracker. Whether a game is over is public too, but
"""),
        (1222, 1223, """    // public evidence from each seat's turns.
"""),
        (1230, 1234, """        int cap = tracker.victory_point_card_cap(seat);
        if (!game.is_initial_build_phase() && seat == game.current_turn_index()) {
            cap = std::min(cap, game.victory_points_to_win() - 1 -
                game.players()[static_cast<std::size_t>(seat)].victory_points);
        }
        caps.push_back(cap);
"""),
        (1458, 1462, """        int cap = tracker.victory_point_card_cap(seat);
        if (!game.is_initial_build_phase() && seat == game.current_turn_index()) {
            cap = std::min(cap, game.victory_points_to_win() - 1 -
                game.players()[static_cast<std::size_t>(seat)].victory_points);
        }
        caps.push_back(cap);
"""),
    ),
    'upstream/catanrl/bridge/openhex.py': (
        (77, 78, """from catanrl.bridge.tracking import transition_events
"""),
        (787, 789, """        game = self.replay.game
        if not game.is_initial_build_phase and game.winning_color is None:
            turn = game.current_turn_index
            events.append(cpp.TrackerEvent.victory_point_cards(
                turn, 0, game.vps_to_win - 1 - game.player(turn).victory_points))
"""),
        (1185, 1187, """            if ahead.winning_color is None:
                turn = ahead.current_turn_index
                tracker.apply(cpp.TrackerEvent.victory_point_cards(
                    turn, 0, ahead.vps_to_win - 1 - ahead.player(turn).victory_points))
"""),
    ),
}


def corrected_source(path: str, original: bytes) -> bytes:
    upstream, corrected = RULE_SOURCES[path]
    if sha256(original).hexdigest() != upstream:
        raise ValueError(f'{path}: unexpected upstream source')
    lines = original.decode().splitlines(keepends=True)
    for start, stop, replacement in reversed(EDITS[path]):
        lines[start:stop] = [replacement]
    result = ''.join(lines).encode()
    if sha256(result).hexdigest() != corrected:
        raise ValueError(f'{path}: unexpected corrected source')
    return result


def prepare(stock: Path, target: Path) -> None:
    from .catanrl import COMPAT_ROOT

    pins = verify(stock)
    if CPPANATRON not in pins['submodule_commits']:
        raise ValueError('unexpected cppanatron release')
    if target.exists():
        raise FileExistsError(f'choose a new build directory: {target}')
    cpp = stock / 'engine/cppanatron'
    overlay = target / 'upstream/catanrl'
    out = {}
    for path in RULE_SOURCES:
        original = (cpp / path.removeprefix('cppanatron/')) if path.startswith('cppanatron/') else (
            stock / 'src' / path.removeprefix('upstream/'))
        out[path] = corrected_source(path, original.read_bytes())

    target.mkdir(parents=True)
    subprocess.run(['git', '-C', str(cpp), 'worktree', 'add', '--detach',
                    str(target / 'cppanatron'), CPPANATRON], check=True)
    shutil.copytree(stock / 'src/catanrl', overlay, ignore=shutil.ignore_patterns('__pycache__'))
    for path, data in out.items():
        (target / path).write_bytes(data)
    subprocess.run(['uv', 'pip', 'install', '--python', str(COMPAT_ROOT / '.venv/bin/python'),
                    '--target', str(target / 'native'), '--no-deps', str(target / 'cppanatron')], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=V2_ROOT)
    args = parser.parse_args()
    prepare(ROOT / 'runs/external/catanrl', args.target.resolve())


if __name__ == '__main__':
    main()
