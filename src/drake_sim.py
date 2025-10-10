from pydrake.all import (
    DiagramBuilder,
    LeafSystem,
    AddMultibodyPlantSceneGraph,
    MultibodyPlant,
    Parser,
    ContactVisualizer,
    ContactVisualizerParams,
    CoulombFriction,
    RoleAssign,
    ProximityProperties,
    AddContactMaterial,
    PassThrough,
    Adder,
    plot_system_graphviz,
)
import pathlib
import numpy as np


class Friction_1Dof(LeafSystem):
    """System with static and dynamic friction"""
    def __init__(self, mu_s, mu_d):
        LeafSystem.__init__(self)
        self.mu_s = mu_s
        self.mu_d = mu_d

        # Ports
        self._x = self.DeclareVectorInputPort("state", 2)
        self.DeclareVectorOutputPort("control", 1, self.calc_friction)
    
    def calc_friction(self, context, output):
        x = self._x.Eval(context)
        vo = x[-1]
        output.set_value(
            np.array([-self.mu_s*np.sign(vo) - self.mu_d*vo])
            )


def make_1dof_sphere_block_simulator(
        sim_time_step: float, 
        mu_s: float = 1.0,
        mu_d: float = 1.0,
        meshcat = None,
        visualize_contact = False
    ):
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
    # Add the box
    Parser(plant).AddModels(box_path)
    box_idx = plant.GetModelInstanceByName("box_1dof")
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("link0", box_idx))

    # set the contact parameters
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
    plant.set_name("plant")
    scene_graph.set_name("scene_graph")

    # ===== friction model =====
    friction = builder.AddSystem(Friction_1Dof(mu_s, mu_d))

    builder.Connect(plant.get_state_output_port(box_idx), friction.get_input_port())
    builder.Connect(friction.get_output_port(), plant.get_actuation_input_port(box_idx))

    # ===== interface =====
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


if __name__ == "__main__":
    diagram = make_1dof_sphere_block_simulator(1e-3, np.zeros(4))

    import matplotlib.pyplot as plt
    im = plot_system_graphviz(diagram)
    plt.savefig("diagram.svg", dpi=600)
