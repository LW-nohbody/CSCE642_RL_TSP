# may need to create our own policy

from rl4co.models import AttentionModelPolicy #the policy they used in minimalistc TSP example, is an encoder decoder neural network policy
# and is a wrapper for the ConstructivePolicy class, which inherits from torch.nn.Module
