"""
rotten_rl/search  —  Search at play time on top of the trained networks (stage G, docs/search/).

- knowledge.py   what a player knows about the hidden hands (unseen cards, known voids)
- policy.py      the network as the search uses it (its observation, legal logits)
- deals.py       inventing deals that respect what is known, and repairing them
- likelihood.py  how likely a deal makes what the others did this round
- rollout.py     playing the rest of a round with the network
- particles.py   a particle filter over the hidden hands along a round
- pimc.py        PIMC: simulate each legal action on many deals and choose
"""
