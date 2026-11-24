# may need to create our own policy

from rl4co.models import AttentionModelPolicy #the policy they used in minimalistc TSP example, is an encoder decoder neural network policy
import torch
# and is a wrapper for the ConstructivePolicy class, which inherits from torch.nn.Module

#TODO List
# 1) Need to create class to choose actions with epsilon greedy policy

# 2) Need to create class to choose action with greedy policy - for baseline comparisons

# 3) Each class, should have a function to interface with our Q estimations. Similar to the Q function classes in professors DQN file we did for homework


class DDQN_Policy(): #Double Deep Q Learning 
    def __init__(self):
        # Establish both target and evaluation networks, including an optimizer for each
        pass

    def get_action(self, state) -> int:
        '''
        Chooses action based on epsilon greedy policy from evaluation network
        Returns: Chosen action represented as int
        '''
        pass 
    
    def get_greedy_action(self, state) -> int:
        '''
        Chooses action based on greedy policy from evaluation network
        Returns: Chosen action represented as int
        '''
        pass
    
    def get_target_prediction(self, states, actions) -> float:
        '''
        Get prediction from target network for state action pair
        Returns: float for prediction
        '''
        pass 
    
    def update_network(self, prediction):
        '''
        Randomly update either target or evaluation network with prediction based on gradient descent
        should use loss of (prediction - chosen_network.predict(state, action, weights))^2
        Returns: Nothing
        '''
        pass
    
    def reset_target(self):
        '''
        Sets target network to have same weights as evaluation network
        Returns: Nothing
        '''
        pass
