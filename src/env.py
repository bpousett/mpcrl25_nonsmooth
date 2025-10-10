import numpy as np
from pydrake.gym import DrakeGymEnv
from pydrake.all import DiagramBuilder, Simulator, StartMeshcat
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from drake_sim import make_1dof_sphere_block_simulator
# Initialize Algorithms

def make_sim(meshcat):
    params = {
        "sim_time_step": 1e-3,
        "initial_state": np.array([-1.5, -1, 1.0, 0]),
    }


    diagram = make_1dof_sphere_block_simulator(
            params["sim_time_step"],
            params["initial_state"][0:2],
            meshcat=meshcat)


    context = diagram.CreateDefaultContext()
    simulator = Simulator(diagram, context)
    return simulator

def reset_handler(sim: Simulator, context, seed=None):
    
    min_distance = 0.25
    max_distance = 0.8
    max_object_offset = 0.4
    max_velocity = 0.1

    # Box
    q_box = np.random.uniform(-max_object_offset, 0)
    # Sphere
    separation = np.random.uniform(min_distance, max_distance)
    q_sphere = q_box - separation

    v_sphere = np.random.uniform(-max_velocity, max_velocity)
    v_box = 0

    x0 = np.array([q_sphere, q_box, v_sphere, v_box], dtype=np.float64)


def reward(system, context):
    plant = system.GetSubsystemByName("plant")
    plant_context = system.GetMutableSubsystemContext(plant, context)
    state = plant.GetPositionsAndVelocities(plant_context)
    x, x_box, xdot, xdot_box = state
    # Reward terms
    goal_x = 0.0
    reward = 1 - abs(np.tanh((x_box)-goal_x))
     

    # Termination condition
    return reward


action_space = spaces.Box(low=-50.0, high=50.0, shape=(1,), dtype=np.float32)
obs_low  = np.array([-2.0, -2.0, -2, -2], dtype=np.float32)
obs_high = np.array([ 2.0,  2.0,  2.0,  2.0], dtype=np.float32)
observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

meshcat = StartMeshcat()

env= DrakeGymEnv(
    simulator=make_sim(meshcat),
    time_step=1e-3,
    action_space=action_space,
    observation_space=observation_space,
    reward=reward,
    action_port_id="actuation",
    observation_port_id="state",
    reset_handler=reset_handler,
    render_mode="human",
    )


model = PPO("MlpPolicy", env , verbose=1, seed=42)
model.learn(total_timesteps=200_000)

# for _ in range(1000):
#     action, _states = model.predict(obs)
#     obs, rewards, dones, info = env.step(action)
#     env.render()