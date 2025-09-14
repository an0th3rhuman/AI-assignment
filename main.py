"""
Genetic Algorithm
Backpack capacity: 40 kg
Items (name, weight, survival_value, penalty_if_not_taken):
- Sleeping Bag   (30, 20,  0)
- Rope           (10, 10,  0)
- Bottle         ( 5, 20,  0)
- Torch+Battery  (15, 25, -20)
- Glucose        ( 5, 30,  0)
- Pocket Knife   (10, 15, -10)
- Umbrella       (20, 10,  0)

Objective: Maximize survival_value + penalties_avoided, while respecting capacity.
(If overweight, a large penalty is applied to the fitness.)
"""

import random
from typing import List, Tuple

# ----------------------- Problem Data -----------------------
ITEMS = [
    ("Sleeping Bag", 30, 20, 0),
    ("Rope", 10, 10, 0),
    ("Bottle", 5, 20, 0),
    ("Torch+Battery", 15, 25, -20),
    ("Glucose", 5, 30, 0),
    ("Pocket Knife", 10, 15, -10),
    ("Umbrella", 20, 10, 0),
]
CAPACITY = 40

# --------------------- GA Hyperparameters -------------------
POP_SIZE = 120         # population size
GENERATIONS = 250      # number of generations
PX = 0.90              # crossover probability
PM = 0.03              # mutation probability per gene
ELITE = 4              # number of elites kept each generation
TOUR_K = 3             # tournament size
RNG_SEED = 42          # for randomness

random.seed(RNG_SEED) 


def fitness(chrom: List[int]) -> Tuple[float, int, int]:
    """
    Returns (fitness, total_weight, base_survival_value).
    Fitness = sum(values of picked) + sum(penalty_if_skipped) - overweight_penalty.
    Overweight solutions are penalized heavily to be dominated in selection.
    """
    weight = sum(w * x for (_, w, _, _), x in zip(ITEMS, chrom))
    base_value = sum(v * x for (_, _, v, _), x in zip(ITEMS, chrom))
    penalty_skipped = sum(p * (1 - x) for (_, _, _, p), x in zip(ITEMS, chrom))
    score = base_value + penalty_skipped
    if weight > CAPACITY:
        overflow = weight - CAPACITY
        score -= 1000 + 50 * overflow
    return score, weight, base_value

def random_chrom() -> List[int]:
    return [random.randint(0, 1) for _ in ITEMS]

def tournament(pop, k=TOUR_K):
    """Select one individual by k-way tournament on fitness."""
    return max(random.sample(pop, k), key=lambda indiv: indiv[1][0])

def one_point_crossover(a: List[int], b: List[int]):
    """One-point crossover."""
    if len(a) < 2:
        return a[:], b[:]
    pt = random.randint(1, len(a) - 1)
    return a[:pt] + b[pt:], b[:pt] + a[pt:]

def mutate(chrom: List[int], pm: float = PM):
    """Bit-flip mutation."""
    for i in range(len(chrom)):
        if random.random() < pm:
            chrom[i] ^= 1


# Initialize population: list of tuples (chromosome, fitness_tuple)
population = [(c := random_chrom(), fitness(c)) for _ in range(POP_SIZE)]

for _ in range(GENERATIONS):
    # keep best generation
    population.sort(key=lambda x: x[1][0], reverse=True)
    new_pop = population[:ELITE]

    # Reproduce
    while len(new_pop) < POP_SIZE:
        p1 = tournament(population)[0]
        p2 = tournament(population)[0]
        if random.random() < PX:
            c1, c2 = one_point_crossover(p1, p2)
        else:
            c1, c2 = p1[:], p2[:]
        mutate(c1); mutate(c2)
        new_pop.append((c1, fitness(c1)))
        if len(new_pop) < POP_SIZE:
            new_pop.append((c2, fitness(c2)))
    population = new_pop

# ------------------------- Output ---------------------------
best_chrom, (best_fit, best_wt, base_val) = max(population, key=lambda x: x[1][0])

print("=== Genetic Algorithm Result ===")
print(f"Total weight: {best_wt} / {CAPACITY} kg")
print(f"Base survival value (sum of picked values): {base_val}")
print(f"Final fitness (values - penalties - overweight penalty): {best_fit}")
print("Chromosome (1=taken, 0=skip) by item order:")
print([int(b) for b in best_chrom])

print("\nItems chosen:")
for (name, w, v, p), bit in zip(ITEMS, best_chrom):
    if bit:
        print(f" - {name:14s}  weight={w:2d}  value={v:2d}  (penalty if skipped {p})")

print("\nItems skipped:")
for (name, w, v, p), bit in zip(ITEMS, best_chrom):
    if not bit:
        print(f" - {name:14s}  weight={w:2d}  value={v:2d}  penalty={p}")
