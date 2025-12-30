import itertools
from collections import defaultdict
import time
import os
import copy
from tqdm import tqdm
import multiprocessing

teams_data = {
    "GT": {"Pts": 12, "NRR": 1.104, "Played": 8},
    "DC": {"Pts": 10, "NRR": 0.589, "Played": 7},
    "RCB": {"Pts": 10, "NRR": 0.472, "Played": 8},
    "PBKS": {"Pts": 10, "NRR": 0.177, "Played": 8},
    "LSG": {"Pts": 10, "NRR": 0.088, "Played": 8},
    "MI": {"Pts": 8, "NRR": 0.483, "Played": 8},
    "KKR": {"Pts": 6, "NRR": 0.212, "Played": 8},
    "RR": {"Pts": 4, "NRR": -0.633, "Played": 8},
    "SRH": {"Pts": 4, "NRR": -1.217, "Played": 7},
    "CSK": {"Pts": 4, "NRR": -1.392, "Played": 8},
}

fixtures = [
    ("LSG", "DC"), ("SRH", "MI"), ("RCB", "RR"), ("CSK", "SRH"),
    ("KKR", "PBKS"), ("MI", "LSG"), ("DC", "RCB"), ("RR", "GT"),
    ("DC", "KKR"), ("CSK", "PBKS"), ("RR", "MI"), ("GT", "SRH"),
    ("RCB", "CSK"), ("KKR", "RR"), ("PBKS", "LSG"), ("SRH", "DC"),
    ("MI", "GT"), ("KKR", "CSK"), ("PBKS", "DC"), ("LSG", "RCB"),
    ("SRH", "KKR"), ("PBKS", "MI"), ("DC", "GT"), ("CSK", "RR"),
    ("RCB", "SRH"), ("GT", "LSG"), ("MI", "DC"), ("RR", "PBKS"),
    ("RCB", "KKR"), ("GT", "CSK"), ("LSG", "SRH")
]

num_fixtures = len(fixtures)
total_possible_scenarios = 2**num_fixtures
target_team = "MI"
num_workers = 16

print(f"Fixtures: {num_fixtures}")
print(f"Scenarios: {total_possible_scenarios:,}")
print(f"Using {num_workers} cores")
print("-" * 30)

def update_standings(standings, home, away, winner_index):
    standings[home]["Played"] += 1
    standings[away]["Played"] += 1
    if winner_index == 0:
        standings[home]["Pts"] += 2
    else:
        standings[away]["Pts"] += 2

def get_top_teams(standings):
    return sorted(
        standings.items(),
        key=lambda item: (-item[1]["Pts"], -item[1]["NRR"])
    )[:4]

def process_scenario(args):
    scenario_index, outcome_tuple = args
    current_standings = copy.deepcopy(teams_data)
    for i, match in enumerate(fixtures):
        update_standings(current_standings, match[0], match[1], outcome_tuple[i])
    top_4 = [team for team, _ in get_top_teams(current_standings)]
    return top_4

def run_simulation_parallel():
    qualify_count = defaultdict(int)
    total_processed = 0

    start_time = time.time()
    pool = multiprocessing.Pool(processes=num_workers)
    scenario_args = enumerate(itertools.product([0, 1], repeat=num_fixtures))

    results = tqdm(
        pool.imap_unordered(process_scenario, scenario_args, chunksize=2000),
        total=total_possible_scenarios,
        desc=f"Simulating ({num_workers} workers)",
        unit="scenario",
        ncols=100
    )

    for top_4 in results:
        total_processed += 1
        for team in top_4:
            qualify_count[team] += 1

    pool.close()
    pool.join()

    print(f"\n✅ Simulated {total_processed:,} scenarios.")
    print("\n🎯 Final Qualification Probabilities:\n")
    for team in sorted(teams_data.keys()):
        probability = (qualify_count[team] / total_processed) * 100
        print(f"{team:>5}: {qualify_count[team]:>12,} / {total_processed:<12,} = {probability:.2f}%")

    print(f"\nTotal time: {time.time() - start_time:.2f} seconds")

if __name__ == '__main__':
    multiprocessing.set_start_method('fork')
    run_simulation_parallel()
