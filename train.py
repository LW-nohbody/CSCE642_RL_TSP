from custom_env import CustomEnv
from custom_policy import DDQN_Policy
from rl4co.envs.routing import TSPGenerator
import torch


GAMMA = 0.9
RESET_ITERS = 100

def replay(replay_buf, policy: DDQN_Policy, mini_batch=5):
    probs = torch.zeros(len(replay_buf))
    probs.fill_(1/len(replay_buf))
    selected_idx = torch.multinomial(probs, num_samples=mini_batch)

    for idx in selected_idx:
        state, action, reward, next_state, done = replay_buf[idx]
        target = 0
        if done:
            target = reward 
        else:
            # replace with target calc from policy, reward + gamma * max(Q target)
            target = reward + GAMMA * policy.get_target_prediction(state, action)
        # gradient descent step on Q
        policy.update_network(target)
        


def train_epoch(batch_size = [1], env:CustomEnv = None, locs = None, policy = None, reward_type: str = "negative", p_traffic: td.tensor | None = None, n_iters = 0) -> float:
    #TODO: add replay
    if(env == None or locs == None):
        print("Must include env and locs arguments")
        return -1

    init_state = env._reset(locs, batch_size, p_traffic) # initialize state, no beginning location chosen yet
    starting_action = torch.multinomial(init_state["action_mask"].float(), 1).squeeze(-1) #TODO: replace with call to policy
    init_state.set("action", starting_action)
    actions = torch.tensor([[starting_action]])
    state = env._step(init_state) # starting state, has chosen location to begin tour (will not have a reward yet)
    reward = 0 #start with no reward
    replay_buf = torch.tensor([[init_state, starting_action, reward, state, state["done"]]])

    while(True):
        chosen_action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1) #TODO: replace with call to policy
        actions = torch.cat([actions, torch.tensor([[chosen_action]])], dim=-1)

        state.set("action", chosen_action)
        next_state = env._step(state)
        

        reward = env._get_reward(td=next_state, actions=actions, reward_type=reward_type)
        next_state.set("reward", reward)
        replay_buf = torch.cat([replay_buf, torch.tensor([[state, chosen_action, reward, next_state, next_state["done"]]])], dim=0)
        #TODO: track number of updates between Q resets, and after fixed number of them reset Q for reward calculation to Q for action selection
        n_iters += 1
        if(n_iters >= RESET_ITERS):
            policy.reset_target()

        state = next_state
        if(state["done"]):
            break
    
    print("epoch's reward: ", state["reward"])

    overall_tour_distance = -1 * env._get_reward(state, actions, "negative") #gets straight forward tour length as sum of distances between each city in tour
    return overall_tour_distance

def main():
    num_epochs = 20
    batch_size = [1]
    generator = TSPGenerator(num_loc=20, loc_distribution="uniform")
    env = CustomEnv(generator)
    locs = generator._generate(batch_size)
    p_traffic = torch.rand((*batch_size, locs["locs"].shape[-2]))
    n_iters = 0
    for epoch in range(num_epochs):
        print(f"---- Epoch {epoch} ----")
        
        distance = train_epoch(batch_size, env, locs, p_traffic, n_iters) #TODO: add generator and policy, and specify reward type
        print("Overall distance: ", distance)

if __name__ == "__main__":
    main()
