# based on RL4CO's environment class, create a new environment class with our custom reward functions
# will need to at minimum overwrite the _get_reward function, perhaps also _reset function and _step function (redefine states)
# may need to look into what replace_selected_actions does - is it their implementation of the epsilon greedy strategy?

import torch

from tensordict.tensordict import TensorDict

from rl4co.envs.routing import TSPEnv, TSPGenerator
from rl4co.utils.ops import gather_by_index, get_distance


class CustomEnv(TSPEnv):
    '''
    Based on RL4CO's TSP Environment class, with the only changes being redefining the state TensorDict to include a traffic attribute, and for rewards to be updated each step
    Also altered _get_reward to let the rewards be calculated at each step taking into account that step's Traffic values, and giving options on the reward function to use
    '''

    @staticmethod
    def _step(td: TensorDict) -> TensorDict:
        # Directly taken from RL4CO's implementation
        current_node = td["action"]
        first_node = current_node if td["i"].all() == 0 else td["first_node"]

        # # Set not visited to 0 (i.e., we visited the node) ## Is of td[action_mask], but with values marked in current_node set to 0 (what values get marked in current node??)
        available = td["action_mask"].scatter(
            -1, current_node.unsqueeze(-1).expand_as(td["action_mask"]), 0
        )

        # We are done there are no unvisited locations
        done = torch.sum(available, dim=-1) == 0

        # The reward is calculated outside via get_reward for efficiency, so we carry it over from last state here
        # Altered implementation below here.
        reward = td["reward"]

        num_loc = td["locs"].shape[-2]
        rand_values = torch.rand((*(td.batch_size), num_loc)) #chooses random values between 1 and 0 for each city
        diff = torch.sub(rand_values, td["p_traffic"]) #rand - p_traffic
        traffic = torch.where(diff <= 0, 1, 0) # rand - p_traffic < 0 == rand < p_traffic

        td.update(
            {
                "first_node": first_node,
                "current_node": current_node,
                "i": td["i"] + 1,
                "action_mask": available,
                "reward": reward,
                "done": done,
                "traffic": traffic,
            },
        )
        return td
    
    def _reset(self, td: TensorDict | None = None, batch_size=None, p_traffic: torch.Tensor | None = None) -> TensorDict:
        # Directly taken from RL4CO's implementation
        # Initialize locations
        device = td.device
        init_locs = td["locs"]

        # We do not enforce loading from self for flexibility
        num_loc = init_locs.shape[-2]

        # Other variables
        current_node = torch.zeros((batch_size), dtype=torch.int64, device=device)
        available = torch.ones(
            (*batch_size, num_loc), dtype=torch.bool, device=device
        )  # 1 means not visited, i.e. action is allowed
        i = torch.zeros((*batch_size, 1), dtype=torch.int64, device=device)

        #Altered implementation below here
        # p_traffic = torch.rand((*batch_size, num_loc)) # each city has own probability to not experience traffic
        rand_values = torch.rand((*batch_size, num_loc)) #chooses random values between 1 and 0 for each city
        diff = torch.sub(rand_values, p_traffic) #rand - p_traffic
        traffic = torch.where(diff <= 0, 1, 0) # rand - p_traffic < 0 == rand < p_traffic


        return TensorDict(
            {
                "locs": init_locs,
                "first_node": current_node,
                "current_node": current_node,
                "i": i,
                "action_mask": available,
                "reward": torch.zeros((*batch_size, 1), dtype=torch.float32),
                "p_traffic": p_traffic,
                "traffic": traffic
            },
            batch_size=batch_size,
        )
    
    def _get_reward(self, td: TensorDict, actions: torch.Tensor, reward_type) -> torch.Tensor:
        '''
            Rewards should be gathered cumulatively for each state (except initial), then at end of the tour, add on the distance from last node to first node
        '''
        locs_ordered = gather_by_index(td["locs"], actions) #Taken from RL4CO's implementation 

        next_distance = get_distance(locs_ordered[0][-1], locs_ordered[0][-2]) #calculate distance to next node
        if(td["traffic"][0][actions[0][-1]] == 1): # Check if we experience traffic at next location we travel to
                next_distance *= 1.5
    
        end_distance = 0
        # Check if a tour is completed (if each node is visited once and only once)
        if((torch.arange(actions.size(1), out=actions.data.new()).view(1, -1).expand_as(actions) == actions.data.sort(1)[0]).all()): # Taken from RL4CO's implementation to check tour validity
                end_distance = get_distance(locs_ordered[0][0], locs_ordered[0][-1]) # get distance from ending node in tour back to starting node
                if(td["traffic"][0][actions[0][0]] == 1): # check if we experience traffic at location we travel to
                    end_distance *= 1.5
        
        if(reward_type == "inverse"):
            inverse_distance = 1/next_distance 
            if(end_distance != 0): # Can be a problem if end_distance = 0 because we would divide by 0, so need to check first
                inverse_distance += 1/end_distance

            return td["reward"] + inverse_distance
        elif(reward_type == "negative"):
            next_distance += end_distance #no problem is end_distance = 0

            return td["reward"] - next_distance
    



def main():
    BATCH_SIZE = [1]
    generator = TSPGenerator(num_loc=50, loc_distribution="uniform")
    env = CustomEnv(generator)
    locs = generator._generate(BATCH_SIZE)
    p_traffic = torch.rand((*BATCH_SIZE, locs["locs"].shape[-2]))
    state = env._reset(locs, BATCH_SIZE, p_traffic) 
    print("Initial state: ", state)
    action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1) #action_mask is the probability of selecting each city (in this use) (with city specified by index)
    print("Selected action: ", action)
    state.set("action", action)
    state = env._step(state)
    print("new state: ", state)
    actions = torch.tensor([[action]])
    new_action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1)
    new_state = state.set("action", new_action)
    new_state = env._step(new_state)
    actions = torch.cat([actions, torch.tensor([[new_action]])], dim=-1)
    print("All selected actions: ", actions)
    reward = env._get_reward(new_state, actions, "inverse")
    new_state["reward"] = reward
    print("One step reward: ", reward)

if __name__ == "__main__":
    main()
