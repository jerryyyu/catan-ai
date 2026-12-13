"""Policy-token history for matching native card-at-a-time discards to OpenHex.

Pass the result to the joint policy only. The planner still needs the original
events for resource estimates. Input must be a complete seat-visible history.
"""

from catan_ai.unified_history import HISTORY


def bundled_history(events):
    # Walk back to the token limit *after* grouping. A long discard can otherwise
    # displace unrelated earlier actions from the policy context.
    result = []
    last = None
    for event in reversed(events):
        seat = event["seat"]
        action = event["action"]
        if action["type"] == "discard":
            key = (seat, event["turn"])
            if key == last:
                continue
            last = key
            action = {"type": "discard"}
        else:
            last = None
        token = dict(seat=seat, action=action)
        if event.get("rolled") is not None:
            token["rolled"] = event["rolled"]
        result.append(token)
        if len(result) == HISTORY:
            break
    return tuple(reversed(result))
