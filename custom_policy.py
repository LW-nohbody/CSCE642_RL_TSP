# may need to create our own policy

from rl4co.models import AttentionModelPolicy #the policy they used in minimalistc TSP example, is an encoder decoder neural network policy
# and is a wrapper for the ConstructivePolicy class, which inherits from torch.nn.Module

#TODO List
# 1) Need to create class to choose actions with epsilon greedy policy

# 2) Need to create class to choose action with greedy policy - for baseline comparisons

# 3) Each class, should have a function to interface with our Q estimations. Similar to the Q function classes in professors DQN file we did for homework
