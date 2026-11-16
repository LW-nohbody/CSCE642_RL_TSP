from custom_env import CustomEnv
from rl4co.envs.routing import TSPGenerator

def train_epoch(batch_size = [1], generator: TSPGenerator = None, policy = None, reward_type: str = "negative"):
    if generator == None:
        generator = TSPGenerator(num_loc=20, loc_distribution="uniform")
    env = CustomEnv(generator)
    locs = generator._generate(batch_size)
    state = env._reset(locs, batch_size) # initialize state, no beginning location chosen yet
    starting_action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1) #TODO: replace with call to policy
    state.set("action", starting_action)
    actions = torch.tensor([[starting_action]])
    state = env.step(state)["next"] # starting state, has chosen location to begin tour (will not have a reward yet)

    while(True):
        chosen_action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1) #TODO: replace with call to policy
        actions = torch.cat([actions, torch.tensor([[chosen_action]])], dim=-1)

        state.set("action", chosen_action)
        next_state = env.step(state)["next"]
        

        reward = env.get_reward(next_state, actions, reward_type)
        next_state.set("reward", reward)

        state = next_state
        if(state["done"]):
            break
    
    print("epoch's reward: ", state["reward"])

    overall_tour_distance = -1 * env.get_reward(state, actions, "negative") #gets straight forward tour length as sum of distances between each city in tour
    return overall_tour_distance
