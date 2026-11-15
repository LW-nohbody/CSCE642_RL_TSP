# based on RL4CO's environment class, create a new environment class with our custom reward functions
# will need to at minimum overwrite the _get_reward function, perhaps also _reset function and _step function (redefine states)
# may need to look into what replace_selected_actions does - is it their implementation of the epsilon greedy strategy?

import torch

from tensordict.tensordict import TensorDict

from rl4co.envs.routing import TSPEnv, TSPGenerator


class CustomEnv(TSPEnv):

    @staticmethod
    def _step(td: TensorDict) -> TensorDict:
        current_node = td["action"]
        first_node = current_node if td["i"].all() == 0 else td["first_node"]

        # # Set not visited to 0 (i.e., we visited the node) ## Is of td[action_mask], but with values marked in current_node set to 0 (what values get marked in current node??)
        available = td["action_mask"].scatter(
            -1, current_node.unsqueeze(-1).expand_as(td["action_mask"]), 0
        )

        # We are done there are no unvisited locations
        done = torch.sum(available, dim=-1) == 0

        # The reward is calculated outside via get_reward for efficiency, so we set it to 0 here
        reward = torch.zeros_like(done)

        num_loc = td["locs"].shape[-2]
        rand_values = torch.rand((*(td.batch_size), num_loc)) #chooses random values between 1 and 0 for each city
        traffic = torch.where(rand_values >= 0.5, 1, 0) #Assigns city traffic with prob of 0.5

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
    
    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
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

        rand_values = torch.rand((*batch_size, num_loc)) #chooses random values between 1 and 0 for each city
        traffic = torch.where(rand_values >= 0.5, 1, 0) #Assigns city traffic with prob of 0.5


        return TensorDict(
            {
                "locs": init_locs,
                "first_node": current_node,
                "current_node": current_node,
                "i": i,
                "action_mask": available,
                "reward": torch.zeros((*batch_size, 1), dtype=torch.float32),
                "traffic": traffic
            },
            batch_size=batch_size,
        )
    
    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor: 
        if self.check_solution:
            self.check_solution_validity(td, actions)

        # Gather locations in order of tour and return distance between them (i.e., -reward)
        locs_ordered = gather_by_index(td["locs"], actions)
        #Get tour_length sums the distances travelled between each city
        #TODO: define a similar function that sums the inverse of the distances (can use get_distance utility function)
        return -get_tour_length(locs_ordered)


def main():
    BATCH_SIZE = [1]
    generator = TSPGenerator(num_loc=50, loc_distribution="uniform")
    env = CustomEnv(generator)
    locs = generator._generate(BATCH_SIZE)
    state = env._reset(locs, BATCH_SIZE) 
    print("Initial state: ", state)
    action = torch.multinomial(state["action_mask"].float(), 1).squeeze(-1) #action_mask is the probability of selecting each city (in this use) (with city specified by index)
    print("Selected action: ", action)
    state.set("action", action)
    state = env.step(state)
    print("new state: ", state)


if __name__ == "__main__":
    main()
