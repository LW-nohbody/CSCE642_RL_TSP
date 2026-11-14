# based on RL4CO's environment class, create a new environment class with our custom reward functions
# will need to at minimum overwrite the _get_reward function, perhaps also _reset function and _step function (redefine states)
# may need to look into what replace_selected_actions does - is it their implementation of the epsilon greedy strategy?

import torch

from tensordict.tensordict import TensorDict

from rl4co.envs.routing import TSPEnv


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

        rand_values = torch.rand(len(td["action_mask"])) #chooses random values between 1 and 0 for each city
        traffic = torch.tensor([1 if val >= 0.5 else 0 for val in rand_values]) #Assigns city traffic with prob of 0.5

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
    
    # def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
    #     pass 
    
    # def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor: 
    #     pass