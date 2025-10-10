from pydrake.all import (
    DiagramBuilder,
    ZeroOrderHold,
    ConstantVectorSource,
    AddMultibodyPlantSceneGraph,
    MultibodyPlant,
    Parser,
    RigidTransform,
    RollPitchYaw,
    ContactVisualizer,
    ContactVisualizerParams,
    CoulombFriction,
    RoleAssign,
    ProximityProperties,
    AddContactMaterial,
    MeshcatVisualizer
)
import pathlib
import numpy as np


def make_1dof_sphere_block_simulator(
        sim_time_step: float, 
        initial_state: np.ndarray,
        meshcat = None,
        visualize_contact = False
    ):
    assert(len(initial_state)==2)

    # Hardcoded
    box_path = str(pathlib.Path(__file__).parent.parent.resolve()) + "/xml/box_1dof.sdf"
    robot_path = str(pathlib.Path(__file__).parent.parent.resolve()) + "/xml/sphere_1dof.sdf"

    builder = DiagramBuilder()

    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, MultibodyPlant(sim_time_step))
    parser = Parser(plant)
    # Add the robot
    parser.AddModels(robot_path)
    robot_idx = plant.GetModelInstanceByName("sphere_1dof")
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("link0", robot_idx))
    # Add the brick
    Parser(plant).AddModels(box_path)
    box_idx = plant.GetModelInstanceByName("box_1dof")
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("link0", box_idx))

    ## SET THE CONTACT PARAMETERS ##
    inspector = scene_graph.model_inspector()

    for gid in inspector.GetAllGeometryIds():
        for sid in inspector.GetAllSourceIds():
            if inspector.GetName(sid) == inspector.GetOwningSourceName(gid):
                fid = inspector.GetFrameId(gid)
                fname = inspector.GetName(fid)

                if "::sphere" in fname:
                    print(inspector.GetName(sid), inspector.GetName(gid), inspector.GetName(fid))
                    props = ProximityProperties()
                    AddContactMaterial(
                        dissipation=20, # default value is 20 s/m
                        point_stiffness=1e3, # N/m
                        friction=CoulombFriction(0.8, 0.6), 
                        properties=props)
                    try:
                        # will throw if a 'visual' component
                        scene_graph.AssignRole(sid, gid, props, RoleAssign.kReplace)
                    except RuntimeError as e:
                        pass
                if "::box" in fname:
                    print(inspector.GetName(sid), inspector.GetName(gid), inspector.GetName(fid))
                    props = ProximityProperties()
                    AddContactMaterial(
                        dissipation=20, # default value is 20 s/m
                        point_stiffness=1e6, # N/
                        friction=CoulombFriction(0.8, 0.6), 
                        properties=props)
                    try:
                        # will throw if a 'visual' component
                        scene_graph.AssignRole(sid, gid, props, RoleAssign.kReplace)
                    except RuntimeError as e:
                        pass

    plant.Finalize()
    plant.SetDefaultPositions(initial_state)
    plant.set_name("plant")
    scene_graph.set_name("scene_graph")
    viz = MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)

    builder.ExportInput(plant.get_actuation_input_port(robot_idx), "actuation")
    builder.ExportOutput(scene_graph.get_query_output_port(), "query")
    builder.ExportOutput(plant.get_state_output_port(), "state")

    # Add Contact Visualization
    if visualize_contact:
        params = ContactVisualizerParams()
        ContactVisualizer.AddToBuilder(builder, plant, meshcat, params)

    diagram = builder.Build()
    diagram.set_name("Simulator")
    return diagram
