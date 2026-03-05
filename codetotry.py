import numpy as np
import time
import random
import csv
from typing import List
from deap import base, creator, tools, algorithms

# ==================== DEVICE DEFINITIONS ====================
devices = [
    {"name": "Lenovo K5", "processor_speed": 1.3, "cores": 4, "memory": 2, "battery": 80, "frame_processing_time": 0.434},
    {"name": "Nokia", "processor_speed": 1.4, "cores": 4, "memory": 3, "battery": 80, "frame_processing_time": 0.733},
    {"name": "Redmi", "processor_speed": 1.7, "cores": 4, "memory": 3, "battery": 80, "frame_processing_time": 0.667},
    {"name": "Nexus", "processor_speed": 1.7, "cores": 8, "memory": 3, "battery": 80, "frame_processing_time": 0.552},
    {"name": "OnePlus", "processor_speed": 2.4, "cores": 8, "memory": 3, "battery": 80, "frame_processing_time": 0.323},
]

NUM_DEVICES = len(devices)

# ==================== SIMULATION CONSTANTS ====================
MOVIE_DURATION_SECONDS = 600  # 10 minutes
FRAME_RATE = 20
TOTAL_FRAMES = MOVIE_DURATION_SECONDS * FRAME_RATE
FRAME_SIZE_MB = 32.6
FRAME_SIZE_BITS = FRAME_SIZE_MB * 8 * 1024 * 1024
bandwidths = [54e6] * NUM_DEVICES

Ttransmit = [FRAME_SIZE_BITS / bw for bw in bandwidths]
TTproc = [d["frame_processing_time"] for d in devices]
epsilon_send = [0.5] * NUM_DEVICES
epsilon_recv = [0.3] * NUM_DEVICES
epsilon_proc = [0.4] * NUM_DEVICES
Twin = [0.1] * NUM_DEVICES
Twex = [0.1] * NUM_DEVICES

# ==================== OBJECTIVE FUNCTION ====================
def compute_objectives(assignment):
    device_times = [0.0] * NUM_DEVICES
    energy = 0.0
    utilizations = []

    for i in range(NUM_DEVICES):
        num_frames = assignment.count(i)
        T_cij = num_frames * (Twin[i] + Twex[i] + TTproc[i] + Ttransmit[i])
        E_ij = num_frames * (
            Twin[i] * epsilon_recv[i]
            + TTproc[i] * epsilon_proc[i]
            + Ttransmit[i] * epsilon_send[i]
        )
        device_times[i] = T_cij
        energy += E_ij
        utilizations.append(T_cij / MOVIE_DURATION_SECONDS if MOVIE_DURATION_SECONDS else 0)

    completion_time = max(device_times)
    avg_util = sum(utilizations) / NUM_DEVICES
    throughput = TOTAL_FRAMES / completion_time if completion_time > 0 else 0
    return completion_time, energy, avg_util, throughput

# ==================== SCHEDULERS ====================
# Greedy Scheduler
def greedy_scheduler():
    assignment = []
    device_times = [0.0] * NUM_DEVICES
    for _ in range(TOTAL_FRAMES):
        idx = np.argmin(device_times)
        assignment.append(idx)
        device_times[idx] += Twin[idx] + Twex[idx] + TTproc[idx] + Ttransmit[idx]
    return assignment

# PSO Scheduler
class Particle:
    def __init__(self):
        self.position = np.random.randint(0, NUM_DEVICES, TOTAL_FRAMES)
        self.velocity = np.random.randint(-1, 2, TOTAL_FRAMES)
        self.best_position = self.position.copy()
        self.best_fitness = float('inf')

    def evaluate(self):
        comp, ene, util, _ = compute_objectives(self.position.tolist())
        fitness = 0.4 * comp + 0.3 * ene + 0.3 * (1 - util)
        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_position = self.position.copy()
        return fitness

    def update(self, global_best):
        w, c1, c2 = 0.5, 1.5, 1.5
        for i in range(len(self.velocity)):
            inertia = w * self.velocity[i]
            cognitive = c1 * random.random() * (self.best_position[i] - self.position[i])
            social = c2 * random.random() * (global_best[i] - self.position[i])
            self.velocity[i] = int(inertia + cognitive + social)
            self.position[i] = (self.position[i] + self.velocity[i]) % NUM_DEVICES

def pso_scheduler(particles=10, iterations=10):
    swarm = [Particle() for _ in range(particles)]
    global_best = swarm[0].position.copy()
    global_best_fitness = float('inf')

    for _ in range(iterations):
        for p in swarm:
            fitness = p.evaluate()
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best = p.position.copy()
        for p in swarm:
            p.update(global_best)
    return global_best.tolist()

# MOPSO Scheduler
def mopso_scheduler(population=10, iterations=10):
    all_solutions = []
    best_score = float("inf")
    best_solution = None
    for _ in range(iterations):
        for _ in range(population):
            candidate = [random.randint(0, NUM_DEVICES - 1) for _ in range(TOTAL_FRAMES)]
            all_solutions.append(candidate)
            comp, ene, util, _ = compute_objectives(candidate)
            fitness = 0.4 * comp + 0.3 * ene + 0.3 * (1 - util)
            if fitness < best_score:
                best_score = fitness
                best_solution = candidate
    return best_solution, all_solutions

# MOMPSO + GA Scheduler
creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0, -1.0))
creator.create("Individual", list, fitness=creator.FitnessMulti)
toolbox = base.Toolbox()
toolbox.register("attr_int", lambda: random.randint(0, NUM_DEVICES - 1))
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_int, TOTAL_FRAMES)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=0, up=NUM_DEVICES - 1, eta=20.0)
toolbox.register("mutate", tools.mutUniformInt, low=0, up=NUM_DEVICES - 1, indpb=0.1)

toolbox.register("select", tools.selNSGA2)
toolbox.register("evaluate", lambda ind: compute_objectives(ind)[:3])

def mompso_ga_scheduler(population=10, generations=5):
    pop = toolbox.population(n=population)
    algorithms.eaMuPlusLambda(pop, toolbox, mu=population, lambda_=20,
                              cxpb=0.6, mutpb=0.3, ngen=generations, verbose=False)
    best = tools.selBest(pop, k=1)[0]
    return best, pop

# ==================== CSV EXPORT ====================
def save_solutions_to_csv(filename, solutions):
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        for sol in solutions:
            writer.writerow(sol)

# ==================== EVALUATE ====================
def evaluate_scheduler(name: str, func):
    start = time.time()
    result = func()

    if isinstance(result, tuple) and len(result) == 2:
        assignment, all_solutions = result
    else:
        assignment = result
        all_solutions = None

    elapsed = time.time() - start
    completion, energy, utilization, throughput = compute_objectives(assignment)

    print(f"\n{name} Scheduler:")
    print(f"  Completion Time: {completion:.2f} s")
    print(f"  Energy Consumption: {energy:.2f} J")
    print(f"  Avg CPU Utilization: {utilization:.4f}")
    print(f"  Throughput: {throughput:.2f} frames/sec")
    print(f"  Optimization Time: {elapsed:.2f} s")

    if all_solutions is not None:
        print(f"  Solutions Found: {len(all_solutions)}")
        csv_filename = f"{name}_solutions.csv"
        save_solutions_to_csv(csv_filename, [list(sol) for sol in all_solutions])
        print(f" Full solution list saved to {csv_filename}")

# ==================== MAIN ====================
def main():
    schedulers = {
        "Greedy": greedy_scheduler,
        "PSO": pso_scheduler,
        "MOPSO": mopso_scheduler,
        "MOMPSO-GA": mompso_ga_scheduler
    }

    print("===== Scheduler Evaluation for 10-minute Video (12,000 frames) =====")
    for name, func in schedulers.items():
        evaluate_scheduler(name, func)

if __name__ == "__main__":
    main()
