"""Parallel PPO training: several workers each play one economy, one learner updates.

Usage: python -m src.train_parallel --iterations 30 --workers 3 --days 100
Continues from data/networks/ppo_agent.pt if it exists.
"""
import os, sys, json, time, random
import multiprocessing as mp
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def worker(args):
    state_dict, seed, days = args
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, REPO); os.chdir(REPO)
    import torch; torch.set_num_threads(1)
    import src.data_types.config as config, src.data_types.constants as C
    config.VISUALIZE_GRAPHS = False; config.KEYBOARD_CONTROLS = False; config.SEED = seed
    config.READ_NETWORKS_FROM_FILE = False; config.AI_TRAINING = True
    C.MAX_DAY = days
    import src.utils.initialize as I, src.utils.update_utils as U, src.data_types.data_collections as D
    from src.data_types.person_ai_class import PersonAI
    PersonAI.brain = None
    I.start()
    agent = D.all_people[0]
    agent.policy.load_state_dict(state_dict)
    agent.should_update = lambda: False
    for d in range(days):
        U.simulate_day(d, agent)
    mem = {sid: dict(states=[t.numpy() for t in m.states], actions=[t.numpy() for t in m.actions],
                     log_probs=[float(t) for t in m.log_probs], values=[float(t) for t in m.values], rewards=m.rewards)
           for sid, m in agent.memory.items()}
    return seed, agent.episode_profit, mem

def main(iterations, workers=3, days=100):
    sys.path.insert(0, REPO); os.chdir(REPO)
    import torch
    import src.data_types.config as config
    config.READ_NETWORKS_FROM_FILE = True
    from src.data_types.person_ai_class import PersonAI, PPOBrain, PPOMemory
    brain = PPOBrain()
    learner = PersonAI.__new__(PersonAI)
    learner.brain = brain; learner.policy = brain.policy; learner.optimizer = brain.optimizer
    log = []
    ctx = mp.get_context("spawn")
    rng = random.Random(12345)
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        for it in range(iterations):
            t0 = time.time()
            sd = {k: v.detach().clone() for k, v in brain.policy.state_dict().items()}
            seeds = [rng.randrange(10**6) for _ in range(workers)]
            out = pool.map(worker, [(sd, s, days) for s in seeds])
            learner.memory = {}
            for seed, profit, mem in out:
                for sid, m in mem.items():
                    pm = PPOMemory()
                    for st, a, lp, v, r in zip(m["states"], m["actions"], m["log_probs"], m["values"], m["rewards"]):
                        pm.store(torch.tensor(st), torch.tensor(a), torch.tensor(lp), torch.tensor(v), r)
                    learner.memory[(seed, sid)] = pm
                log.append(dict(iteration=it, seed=seed, profit=profit))
            learner.episode_reward = 0.0
            learner.update_policy()
            brain.save()
            os.makedirs(os.path.join(REPO, "runs"), exist_ok=True)
            json.dump(log, open(os.path.join(REPO, "runs", "train_parallel.json"), "w"))
            print(it, [round(p) for _, p, _ in out], f"{time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--days", type=int, default=100)
    a = ap.parse_args()
    main(a.iterations, a.workers, a.days)
