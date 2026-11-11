# based on RL4CO's environment class, create a new environment class with our custom reward functions
# will need to at minimum overwrite the _get_reward function, perhaps also _reset function and _step function (redefine states)
# may need to look into what replace_selected_actions does - is it their implementation of the epsilon greedy strategy?

import torch

from tensordict.tensordict import TensorDict

from rl4co.envs.routing.tsp import TSPEnv


class customEnv(TSPEnv):
    @static method
    def _step(td: TensorDict) -> TensorDict:
        pass 
    
    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        pass 
    
    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor: 
        pass