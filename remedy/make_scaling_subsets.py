"""Nested, (pair x depth)-stratified subsets of the 765 verified training targets for the training-set-size study.
For each seed, items get a random order that interleaves the strata proportionally, so any prefix is stratified.
The resulting data/scale_n{50,100,200,400}_s{0,1,2}.json ship with the repository."""
import json, random, collections
D = json.load(open('data/train_targets.json'))
for seed in (0, 1, 2):
    rng = random.Random(seed); groups = collections.defaultdict(list)
    for x in D: groups[(x['lang'], x['turn_depth'])].append(x)
    keyed = []
    for g in groups.values():
        rng.shuffle(g)
        for i, x in enumerate(g): keyed.append(((i + rng.random()) / len(g), x))
    order = [x for _, x in sorted(keyed, key=lambda t: t[0])]
    for n in (50, 100, 200, 400):
        json.dump(order[:n], open(f'data/scale_n{n}_s{seed}.json', 'w'), ensure_ascii=False)
        c = collections.Counter(x['turn_depth'] for x in order[:n]); l = collections.Counter(x['lang'] for x in order[:n])
        print(f'n={n} seed={seed} depth={dict(sorted(c.items()))} pairs min/max={min(l.values())}/{max(l.values())}')
