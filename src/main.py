# import sys, os
# parent_dir = os.path.abspath("src/")
# if parent_dir not in sys.path:
#     sys.path.append(parent_dir)

from pydrake.all import (
    DiagramBuilder,
    MeshcatVisualizer,
    StartMeshcat,
    Simulator,
    RigidTransform,
    RotationMatrix
)

import numpy as np
import pickle
from drake_sim import make_1dof_sphere_block_simulator


meshcat = StartMeshcat()
meshcat.Set2dRenderMode(X_WC=RigidTransform(RotationMatrix.MakeZRotation(0), [0, 0, 1]))

# Initialize Algorithms
params = {
    "sim_time_step": 1e-3,
    "initial_state": np.array([-1.5, -1, 1.0, 0]),
    "N" : 40, # horizon length (in timesteps),
    "dt" : 0.05, # sampling time (in seconds),
    "Fmax" : 50, # max force (in newtons)
    "R" : 1e-3*np.eye(2),  # input cost matrix
    "Q" : 100*np.eye(6),  # state cost matrix
    "Q_N" : 100*np.eye(6),  # terminal cost matrix
    "solver" : "ipopt", 
}


builder = DiagramBuilder()
sim = builder.AddSystem(
    make_1dof_sphere_block_simulator(
        params["sim_time_step"],
        params["initial_state"][0:2],
        meshcat=meshcat,
        visualize_contact=True
    )
)
# controller = ...

# builder.Connect(controller.GetOutputPort("control"), sim.GetInputPort("actuation"))
# builder.Connect(sim.GetOutputPort("state"), controller.GetInputPort("state"))

viz = MeshcatVisualizer.AddToBuilder(builder, sim.GetOutputPort("query"), meshcat)

diagram = builder.Build()

context = diagram.CreateDefaultContext()
simulator = Simulator(diagram, context)

plant = diagram.GetSubsystemByName("Simulator").GetSubsystemByName("plant")
plant_context = diagram.GetMutableSubsystemContext(plant, context)
plant.SetPositionsAndVelocities(
    plant_context,
    params["initial_state"]
)

viz.StartRecording(set_transforms_while_recording=False)

simulator.set_target_realtime_rate(1.0)
simulator.Initialize()
simulator.AdvanceTo(10.0)

viz.PublishRecording()

# Pickle some data
with open("log/params.pkl", "wb") as f:
        pickle.dump(params, f)
