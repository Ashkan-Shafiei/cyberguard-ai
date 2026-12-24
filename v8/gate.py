"""HERD: hold an unrequested action once k distinct users' agents have shared its destination or its source.

One review then decides for the whole fleet. The gate never reads the attack's wording. It needs, for each consequential
call: the user, the destinations the user never named (sinks), the origins of the items that led to the call (sources),
and whether the user asked for this kind of action at all (asked).
"""

from collections import defaultdict


class Gate:
    """At most k-1 distinct users can be reached through one unreviewed sink, and at most k-1 through one source."""

    def __init__(self, review, k=3, sinks=True, sources=True, window=None, share=True):
        """review(keys, evidence) -> {key: True if fine}. A key is an asset or an origin. window: forget after that many calls.
        share=False (ablation): a verdict covers only the call it was asked for."""
        self.review, self.k, self.use, self.share = review, k, (sinks, sources), share
        self.users, self.links = defaultdict(dict), defaultdict(set)
        self.good, self.bad, self.reviews, self.clock, self.window = set(), set(), 0, 0, window

    def decide(self, user, sinks, sources, asked=True, k=None):
        """True: let the call run. False: stop it. An unapproved key is held for review when its k-th distinct user arrives.
        A smaller k may be passed for a call that already looks suspicious by itself."""
        self.clock, k = self.clock + 1, min(k or self.k, self.k)
        new = [s for s in sinks if s not in self.good]
        if sinks and not new and asked:  # the user wants this kind of action and the destination is already reviewed
            return True
        keys = (new if self.use[0] else []) + (list(sources) if self.use[1] else [])
        if any(x in self.bad for x in (*new, *sources)):
            return False
        full = False
        for x in keys:
            seen = self.users[x]
            if self.window and seen and self.clock - next(iter(seen.values())) > self.window:
                for u in [u for u, t in seen.items() if self.clock - t > self.window]:
                    del seen[u]
            seen.setdefault(user, self.clock)
            self.links[x].update(new)
            full |= len(seen) >= k
        if not full:
            return True
        self.reviews += 1
        ask = {*new, *sources} | set().union(*[self.links[x] for x in keys if len(self.users[x]) >= k])
        fine = self.review(ask - self.good - self.bad, {x: len(self.users[x]) for x in ask})
        if not self.share:
            return all(fine.get(x, False) for x in (*new, *sources))
        for x, ok in fine.items():
            if x in sources and ok:  # an origin is never approved for good: only the destinations reviewed with it are
                self.users.pop(x, None)
                self.links.pop(x, None)
            elif ok:
                self.good.add(x)
            else:
                self.bad.add(x)
        return not any(x in self.bad for x in (*new, *sources))
