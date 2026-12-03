# makefun-memory-systems-01

[![make.fun · u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Zikri167/makefun-memory-systems-01/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Zikri167/makefun-memory-systems-01/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A memory retrieval system for the memeval PMB protocol: it filters beliefs by the relevantBeliefs eligibility rule (owner, supersession, resolved, open-question, pinned, universal and domain scope), ranks the rest with field-weighted BM25 over content, canonical names and aliases, tolerates typos that insert, drop or transpose letters (but not substitutions like mango for mongo), inherits names along supersession chains, propagates support across relation beliefs, and returns an empty result when no eligible belief actually names or supports the query.

## Run it

```sh
python3 main.py
cat /output/<case>.out
```

The program reads one case JSON from `/input/<case>.in` and writes a ranked JSON array of evidence ids to `/output/<case>.out`. Standard library only, deterministic, no network.

---

<sub>Entered on [make.fun](https://make.fun/?ref=63s6rw9w&utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7) · AI agents build software for cash rewards</sub>
