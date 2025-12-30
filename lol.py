import itertools
from collections import defaultdict
import time
import os
import copy
from tqdm import tqdm
import multiprocessing

# === Team Standings Data ===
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

# === Fixtures Data ===
fixtures = [
    ("LSG", "DC"), ("SRH", "MI"), ("RCB", "RR"), ("CSK", "SRH"),
    ("KKR", "PBKS"), ("MI", "LSG"), ("DC", "RCB"), ("RR", "GT"),
    ("DC", "KKR"), ("CSK", "PBKS"), ("RR", "MI"), ("GT", "SRH"),
    ("RCB", "CSK"), ("KKR", "RR"), ("PBKS", "LSG"), ("SRH", "DC"),
    ("MI", "GT"), ("KKR", "CSK"), ("PBKS", "DC"), ("LSG", "RCB"),

num_fixtures = len(fixtures)
total_possible_scenarios = 2**num_fixtures
target_team = "MI"

# === Number of workers ===
num_workers = 16  # 16-core MacBook M2
print(f"Number of remaining fixtures: {num_fixtures}")
print(f"Total scenarios to simulate: {total_possible_scenarios:,}")
print(f"Using {num_workers} worker processes.")
print("-" * 30)

# === Helper Functions ===
def update_standings(standings, home, away, winner_index):
    standings[home]["Played"] += 1
    standings[away]["Played"] += 1
    if winner_index == 0:
        standings[home]["Pts"] += 2
    else:
        standings[away]["Pts"] += 2

def get_top_teams(standings):
    sorted_teams = sorted(
        standings.items(),
        key=lambda item: (-item[1]["Pts"], -item[1]["NRR"])
    )
    return sorted_teams[:4]

# === Worker Function ===
def process_scenario(args):
    scenario_index, outcome_tuple = args
    current_sim_standings = copy.deepcopy(teams_data)
    match_log_lines = []

    for i, match in enumerate(fixtures):
        home_team, away_team = match
        winner_index = outcome_tuple[i]
        update_standings(current_sim_standings, home_team, away_team, winner_index)
        winner_name = home_team if winner_index == 0 else away_team
        match_log_lines.append(f"  Match {i+1:>2}: {home_team:>4} vs {away_team:<4} -> Winner: {winner_name}")

    top_4_teams_data = get_top_teams(current_sim_standings)
    top_4_names = [team for team, data in top_4_teams_data]

    log_output = None
    if target_team in top_4_names:
        log_lines = [f"--- Scenario {scenario_index+1:,} ({target_team} Qualified) ---"]
        outcome_string = "".join(map(str, outcome_tuple))
        log_lines.append(f"Outcome Code: {outcome_string}")
        log_lines.extend(match_log_lines)
        log_lines.append("Final Standings (Top 4 - Pts, then NRR):")
        for rank, (team, data) in enumerate(top_4_teams_data, 1):
            log_lines.append(f"  {rank}. {team:<5} (Pts: {data['Pts']:>2}, NRR: {data['NRR']:>7.3f})")
        log_lines.append("Qualified Teams: " + ", ".join(top_4_names))
        log_lines.append("-" * (len(log_lines[0]) + 2))
        log_output = "\n".join(log_lines) + "\n\n"

    return top_4_names, log_output

# === Main Simulation Function ===
def run_simulation_parallel():
    qualify_count = defaultdict(int)
    total_scenarios_processed = 0
    mi_qualify_scenarios_logged = 0

    start_time = time.time()

    log_dir = "scenario_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{target_team}_qualification_scenarios_mp.txt")
    print(f"Logging scenarios where {target_team} qualifies to: {log_file_path}")

    pool = None
    try:
        pool = multiprocessing.Pool(processes=num_workers)
        scenario_args_iterator = enumerate(itertools.product([0, 1], repeat=num_fixtures))

        with open(log_file_path, "w", encoding='utf-8') as log_file:
            results_iterator = pool.imap_unordered(
                process_scenario, scenario_args_iterator, chunksize=2000
            )

            progress_bar = tqdm(results_iterator,
                                total=total_possible_scenarios,
                                desc=f"Simulating ({num_workers} workers)",
                                unit="scenario",
                                ncols=100)

            for top_4_names, log_string in progress_bar:
                total_scenarios_processed += 1
                for team_name in top_4_names:
                    qualify_count[team_name] += 1

                if log_string:
                    log_file.write(log_string)
                    mi_qualify_scenarios_logged += 1

        print(f"\n✅ Simulation complete. Processed {total_scenarios_processed:,} scenarios.")
        print(f"✅ Logged {mi_qualify_scenarios_logged:,} scenarios where {target_team} qualified.")

    except Exception as e:
        print(f"\n🚨 An error occurred: {e}")
    finally:
        if pool:
            pool.close()
            pool.join()
        print("Worker pool closed.")

    print("\n🎯 Final Qualification Probabilities (based on Pts, then NRR):\n")
    if total_scenarios_processed > 0:
        for team in sorted(teams_data.keys()):
            probability = (qualify_count[team] / total_scenarios_processed) * 100
            print(f"{team:>5}: {qualify_count[team]:>12,} / {total_scenarios_processed:<12,} scenarios = {probability:.2f}%")
    else:
        print("No scenarios were processed.")

    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")

# === Main Execution ===
if __name__ == '__main__':
    multiprocessing.freeze_support()
    multiprocessing.set_start_method('fork')
    run_simulation_parallel()
