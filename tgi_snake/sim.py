"""Batched Newton SolverMuJoCo GPU simulation; native moving-surface belts."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import numpy as np
import torch
from .model import JOINTS, BODIES, source_geometry, write_scene
from .control import SCALE, JOINT_TORQUE_LIMIT, TRACK_RADIUS, filter_action, joint_torque, track_step

from .timing import DT, DEFAULT_PHYSICS_HZ, physics_substeps
from .floor_contact import GROUND_GROUPS, floor_shell_mapping, floor_pair_groups

PHYSICS_DT = 1.0 / DEFAULT_PHYSICS_HZ
GEOMS = source_geometry()
NAMES = [g.get("name") for _, g in GEOMS]
PADS = [[i for i, (b,g) in enumerate(GEOMS) if b == t and g.get("class") == "track_pad"]
        for t in ("front_track", "back_track")]


def rotation(q):
    """Newton xyzw quaternion to rotation matrix."""
    x,y,z,w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


class SnakeSim:
    def __init__(self, corridor, num_envs=16, device="cuda:0", nconmax=256, njmax=1024,
                 physics_hz=DEFAULT_PHYSICS_HZ):
        self.substeps = physics_substeps(physics_hz)
        self.physics_hz = physics_hz
        self.physics_dt = 1.0 / physics_hz
        import newton
        import warp as wp
        import mujoco_warp as mjw
        self.wp, self.newton, self.mjw = wp, newton, mjw
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Newton GPU project requires CUDA-enabled PyTorch and Warp")
        wp.init()
        self.n = num_envs
        self.corridor = corridor
        self.temp = tempfile.TemporaryDirectory()
        scene = Path(self.temp.name)/"corridor.xml"
        write_scene(corridor, scene, physics_hz=physics_hz)
        self.scene_path = scene
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(scene), parse_visuals=False, parse_sites=False,
                         collapse_fixed_joints=False, enable_self_collisions=True)
        all_worlds = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(all_worlds)
        all_worlds.replicate(builder, num_envs)
        self.model = all_worlds.finalize(device=device)
        self.solver = newton.solvers.SolverMuJoCo(self.model, use_mujoco_cpu=False,
                         use_mujoco_contacts=True, separate_worlds=True, nconmax=nconmax,
                         njmax=njmax, iterations=50, cone="elliptic", integrator="implicitfast")
        self.a, self.b = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.m, self.d = self.solver.mjw_model, self.solver.mjw_data
        if not hasattr(self.m, "geom_surfacevel") or not hasattr(self.m, "flg_surfacevel"):
            raise RuntimeError("Installed Newton/MuJoCo Warp lacks geom_surfacevel; update the GPU backend. No CPU fallback.")
        # The model field is normally broadcast across worlds. Allocate a row per world.
        self.m.geom_surfacevel = wp.zeros((num_envs, self.solver.mj_model.ngeom),
                            dtype=self.m.geom_surfacevel.dtype, device=device)
        self.m.flg_surfacevel = True
        self.solver.mj_model.flg_surfacevel = True
        def lookup(labels, name):
            ids = [i for i,l in enumerate(labels) if l == name or l.endswith("/"+name)]
            if len(ids) != num_envs:
                raise RuntimeError(f"Expected {num_envs} instances of {name}; got {ids}")
            return np.asarray(ids)
        qstart = self.model.joint_q_start.numpy()
        dstart = self.model.joint_qd_start.numpy()
        joints = [lookup(self.model.joint_label,j) for j in ("floating_base",)+JOINTS]
        self.rootq = self.tensor(qstart[joints[0]][:,None]+np.arange(7),torch.long)
        self.rootd = self.tensor(dstart[joints[0]][:,None]+np.arange(6),torch.long)
        self.qidx = self.tensor(np.stack([qstart[j] for j in joints[1:]],1),torch.long)
        self.didx = self.tensor(np.stack([dstart[j] for j in joints[1:]],1),torch.long)
        self.bodyidx = self.tensor(np.stack([lookup(self.model.body_label,n) for n in BODIES],1),torch.long)
        shape_ids = np.stack([lookup(self.model.shape_label,n) for n in NAMES],1)
        mapping = self.solver.mjc_geom_to_newton_shape.numpy()
        ids = np.array([[np.where(mapping[w] == shape_ids[w,k])[0][0] for k in range(len(NAMES))] for w in range(num_envs)])
        self.gids = self.tensor(ids,torch.long)
        self.world = torch.arange(num_envs,device=device)[:,None]
        self.pad_indices = [self.tensor(pads, torch.long) for pads in PADS]
        self.pad_gids = [self.gids.index_select(1, pads) for pads in self.pad_indices]
        self.equal_pad_counts = len(PADS[0]) == len(PADS[1])
        if self.equal_pad_counts:
            self.pads_per_track = len(PADS[0])
            self.flat_pads = torch.cat(self.pad_indices)
            self.flat_pad_gids = torch.cat(self.pad_gids, dim=1)
        self.contact_range = torch.arange(self.d.naconmax, device=device)
        self.glookup = torch.full((num_envs,self.solver.mj_model.ngeom),-1,device=device,dtype=torch.long)
        self.glookup[self.world,self.gids] = torch.arange(len(NAMES),device=device)
        floor, shells = floor_shell_mapping(mapping, self.model.shape_label)
        self.floor_lookup = self.tensor(floor, torch.bool)
        self.shell_lookup = self.tensor(shells, torch.long)
        self.contact_ids = wp.array(np.arange(self.d.naconmax,dtype=np.int32),device=device)
        self.contact_wrench = wp.zeros(self.d.naconmax,dtype=wp.spatial_vector,device=device)
        self.initial_q = self.view(self.model.joint_q).clone()
        self.initial_d = self.view(self.model.joint_qd).clone()
        self.omega = torch.zeros((num_envs,2),device=device)
        self.integral = torch.zeros((num_envs,4),device=device)
        self.action = torch.zeros((num_envs,6),device=device)
        self.load = torch.zeros((num_envs,len(NAMES),3),device=device)
        self.ground_force = torch.zeros((num_envs, GROUND_GROUPS), device=device)
        self.scale = self.tensor(SCALE)
        self.steps = torch.zeros(num_envs,dtype=torch.long,device=device)
        self.reset()
        # Let the original robot settle without applying belt torque.
        for _ in range(25):
            self.step(torch.zeros_like(self.action))
        self.initial_q = self.view(self.a.joint_q).clone()
        self.initial_d.zero_()
        self.reset()

    def close(self):
        """Release externally owned scene files after all queued GPU work."""
        self.wp.synchronize_device(self.model.device)
        self.temp.cleanup()

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, device=self.device,dtype=dtype)

    def view(self, arr):
        return self.wp.to_torch(arr)

    def stream(self):
        return self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(self.device)))

    @torch.no_grad()
    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(self.n,dtype=torch.bool,device=self.device)
        with self.stream():
            indices = mask.nonzero(as_tuple=True)[0]
            q_indices = torch.cat((self.rootq.index_select(0, indices),
                                   self.qidx.index_select(0, indices)), dim=1)
            d_indices = torch.cat((self.rootd.index_select(0, indices),
                                   self.didx.index_select(0, indices)), dim=1)
            for state in (self.a,self.b):
                for arr, initial, idx in ((state.joint_q, self.initial_q, q_indices),
                                          (state.joint_qd, self.initial_d, d_indices)):
                    v = self.view(arr)
                    v[idx] = initial[idx]
                self.newton.eval_fk(self.model,state.joint_q,state.joint_qd,state)
            self.omega[indices] = 0
            self.integral[indices] = 0
            self.action[indices] = 0
            self.load[indices] = 0
            self.ground_force[indices] = 0
            self.steps[indices] = 0
            if hasattr(self.d,"qacc_warmstart"):
                self.view(self.d.qacc_warmstart)[indices] = 0
        return self.state()

    def state(self):
        q = self.view(self.a.joint_q)
        d = self.view(self.a.joint_qd)
        root = q[self.rootq]
        vel = d[self.rootd]
        return torch.cat((root[:,:3],rotation(root[:,3:7]).flatten(1),vel,
                          q[self.qidx],d[self.didx],self.omega,self.action,self.integral / JOINT_TORQUE_LIMIT),1)

    def body_poses(self, world=0):
        return self.view(self.a.body_q)[self.bodyidx[world]].detach().cpu().numpy()

    def forces(self):
        self.mjw.contact_force(self.m,self.d,self.contact_ids,True,self.contact_wrench)
        c = self.d.contact
        world_ids = self.view(c.worldid).long()
        worlds = world_ids.clamp(0, self.n - 1)
        geoms = self.view(c.geom).long()
        valid = self.contact_range < self.view(self.d.nacon).reshape(-1)[0]
        force = self.view(self.contact_wrench)[:,:3]
        geom_valid = (geoms >= 0) & (geoms < self.glookup.shape[1])
        safe_geoms = geoms.clamp(0, self.glookup.shape[1] - 1)
        labels = self.glookup[worlds[:, None], safe_geoms]
        robot = geom_valid & (labels >= 0)
        valid = valid & (world_ids >= 0) & (world_ids < self.n)
        out = torch.zeros_like(self.load).reshape(-1,3)
        for k,sign in ((0,-1),(1,1)):
            label = labels[:, k]
            mask = valid & robot[:, k]
            index = worlds*len(NAMES)+label.clamp_min(0)
            out.index_add_(0,index,torch.where(mask[:,None],sign*force,0.0))
        # A contact must pair a named shell with the floor, not a pad or obstacle.
        floor = geom_valid & self.floor_lookup[worlds[:, None], safe_geoms]
        shells = torch.where(geom_valid, self.shell_lookup[worlds[:, None], safe_geoms], -1)
        groups = floor_pair_groups(torch, floor, shells, valid)
        mask = groups >= 0
        # Sum magnitudes before reducing across contacts, so they cannot cancel.
        magnitude = torch.linalg.vector_norm(torch.where(mask[:, None], force, 0.0), dim=-1)
        ground = torch.zeros_like(self.ground_force).flatten()
        ground.index_add_(0, worlds * GROUND_GROUPS + groups.clamp_min(0), magnitude)
        return out.reshape_as(self.load), ground.reshape_as(self.ground_force)

    @torch.no_grad()
    def step(self, action):
        self.action = filter_action(torch, self.action, action)
        target = self.action*self.scale
        total = torch.zeros_like(self.load)
        ground_total = torch.zeros_like(self.ground_force)
        with self.stream():
            desired = target[:, [0, 5]]
            sv = self.view(self.m.geom_surfacevel)
            joint_f = self.view(self.control.joint_f)
            qa, qb = self.view(self.a.joint_q), self.view(self.b.joint_q)
            da, db = self.view(self.a.joint_qd), self.view(self.b.joint_qd)
            for _ in range(self.substeps):
                q = qa[self.qidx]
                dq = da[self.didx]
                torque, self.integral = joint_torque(
                    torch, target[:, 1:5], q, dq, self.integral, self.physics_dt
                )
                joint_f[self.didx] = torque
                # Local +X of each pad follows the belt around both arcs.
                # Contact load projects onto each pad's actual world tangent.
                axes = self.view(self.d.geom_xmat).reshape(self.n, -1, 3, 3)
                if self.equal_pad_counts:
                    tangent = axes[self.world, self.flat_pad_gids, :, 0]
                    projected = self.load.index_select(1, self.flat_pads) * tangent
                    load = TRACK_RADIUS * projected.reshape(self.n, 2, self.pads_per_track, 3).sum((2, 3))
                    self.omega, _ = track_step(
                        torch, desired, self.omega, load, self.physics_dt
                    )
                    belt_velocity = (TRACK_RADIUS * self.omega[:, :, None]).expand(
                        -1, -1, self.pads_per_track
                    ).reshape(self.n, -1)
                    sv[self.world, self.flat_pad_gids, 0] = belt_velocity
                else:
                    for k, (pads, gids) in enumerate(zip(self.pad_indices, self.pad_gids)):
                        tangent = axes[self.world, gids, :, 0]
                        load = TRACK_RADIUS * (self.load.index_select(1, pads) * tangent).sum((1, 2))
                        self.omega[:, k], _ = track_step(
                            torch, desired[:, k], self.omega[:, k], load, self.physics_dt
                        )
                        sv[self.world, gids, 0] = TRACK_RADIUS * self.omega[:, k, None]
                self.solver.step(self.a,self.b,self.control,None,self.physics_dt)
                self.a,self.b = self.b,self.a
                qa, qb = qb, qa
                da, db = db, da
                self.load, ground = self.forces()
                total += self.load
                ground_total += ground
        self.ground_force = ground_total / self.substeps
        self.steps += 1
        return self.state(), total / self.substeps
