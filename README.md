# CSCE642_RL_TSP
Compare multiple RL algorithms, Double Q-Learning, DQN, Double DQN, and REINFORCE to solve TSP with uncertain costs between nodes

## Setup ##
Create a python virtual environment with: `python3 -m venv .venv`

Start the virtual environment with `source [path to .venv]/.venv/bin/activate`

Install dependencies with `pip3 install -r [path to requirements.txt]/requirements.txt`

## Running ## 
Run using `python3 run_policies.py [--reward] <negative, inverse> [--seed] [--validate] [--dq-epsiodes] [--dqn-episodes] [--reinforce-epochs] [--quick]`  
Or you can run with `run_policies [--reward] <negative, inverse> [--seed] [--validate] [--dq-epsiodes] [--dqn-episodes] [--reinforce-epochs] [--quick]` using the run_policies executable located in the dist/run_policies folder, which won't require the setup steps but will require it to be run with the Linux OS (WSL will also work)  
Will run all polcies on multiple TSP graphs that are randomly generated with AI4CO's RL4CO's TSPGenerator class.  
    <li> --reward: specifies what reward type to use: negative or inverse. If negative, reward are the negative sum of distances between nodes. If inverse, rewards are the sum of the inverse of the distances between nodes
    <li> --seed: specified random generation seed for training
    <li> --validation: Use the validation maps
    <li> --dq-episodes: How many episodes for Double Q Learning to run on each map
    <li> --dqn-episodes: How many episodes for DQN and Double DQN to run on each map
    <li> --reinforce-epochs: How many epochs REINFORCE should train for
    <li> --quick: Run each policy for a short period of time, to get a starting estimate of each's performance
    
