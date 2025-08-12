from collections import defaultdict, deque, namedtuple
import functools as ft
from gymnasium import spaces
import numpy as np
from numpy.random import default_rng
import os
import sumolib
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

from envs.tsc.enums import ObsEnum, ObsSharing, RewEnum, RewOps
from envs.tsc.configs import signal_configs
from envs.tsc.sumo_env_base import SumoEnvironment, TrafficSignal

class MultiAgentSumoEnv(SumoEnvironment):
    def __init__(self, net_file, route_file, out_csv_name=None,
                 obs_feat=None, obs_sharing=ObsSharing.NEIGHBOUR, rew_feat=None, rew_lambda=None,
                 rew_eval_feat=None, rew_eval_lambda=None, rew_op=RewOps.MAX, rew_map=lambda x: x,
                 rew_norm=False, info_feat=None, info_mode=None, begin_time=0, max_time=20000,
                 prerun_time=0, delta_time=1, delta_time_act=5, max_depart_delay=100000,
                 waiting_time_memory=1000, time_to_teleport=-1, yellow_time=2,
                 min_green=5, max_green=50, sumo_seed=None, fixed_ts=False, sumo_warnings=True, phase_pairs=None, valid_acts=None, lane_sets=None,
                 render_mode=None, display_dims=None, visualise_zoom=100, visualise_x=0,
                 visualise_y=0, failure_prob=0, failure_start=None, failure_time=None,
                 noise_mean=0, noise_sd=0):
        render_mode = ("human" if render_mode == "gui" else render_mode)
        use_gui = (render_mode is not None)
        sumo_seed = "random" if sumo_seed is None else sumo_seed

        self.signal_cls = ft.partial(FlexTrafficSignal, obs_feat=obs_feat,
            rew_feat=rew_feat, rew_lambda=rew_lambda, rew_eval_feat=rew_eval_feat,
            rew_eval_lambda=rew_eval_lambda, rew_op=rew_op, rew_map=rew_map, rew_norm=rew_norm,
            info_feat=info_feat, fixed_ts=fixed_ts, delta_time_act=delta_time_act)

        self.obs_feat = obs_feat
        self.rew_feat = rew_feat
        self.rew_lambda = rew_lambda
        self.rew_eval_feat = rew_eval_feat
        self.rew_eval_lambda = rew_eval_lambda
        self.info_feat = info_feat
        self.info_mode = info_mode

        self.phase_pairs = phase_pairs
        self.lane_sets = lane_sets
        self.delta_time_act = delta_time_act
        self.prerun_time = prerun_time

        has_ttc = ((RewEnum.TTC in rew_feat) or (RewEnum.TTC in rew_eval_feat) or
                   (RewEnum.TTC in info_feat))
        has_pet = ((RewEnum.PET in rew_feat) or (RewEnum.PET in rew_eval_feat) or
                   (RewEnum.PET in info_feat))
        has_ssm = has_ttc or has_pet
        if has_ssm:
            route_file = self._inject_ssm(route_file, has_ttc, has_pet)

        super().__init__(net_file, route_file,
                         signal_cls=self.signal_cls, out_csv_name=out_csv_name,
                         use_gui=use_gui, render_mode=render_mode, display_dims=display_dims,
                         begin_time=begin_time, max_time=max_time,
                         max_depart_delay=max_depart_delay, waiting_time_memory=waiting_time_memory,
                         time_to_teleport=time_to_teleport, delta_time=delta_time,
                         yellow_time=yellow_time, min_green=min_green, max_green=max_green,
                         single_agent=False, add_system_info=False, add_per_agent_info=False,
                         sumo_seed=sumo_seed, fixed_ts=fixed_ts, sumo_warnings=sumo_warnings)

        self.world = None
        self.agents = [namedtuple("Agent", ["name", "adversary"])(ts, False)
                  for ts in self.ts_ids]
        self.nagents = len(self.ts_ids)
        self.agent_types = ["agent" for _ in self.ts_ids]

        self.net_loaded = sumolib.net.readNet(self._net)
        self.obs_sharing = obs_sharing
        self.graph = np.eye(len(self.ts_ids))
        self.graph_edges = {ts_i: {ts_j: [] for ts_j in self.ts_ids} for ts_i in self.ts_ids}

        node_for_ts = [None for _ in self.ts_ids]
        for node in self.net_loaded.getNodes():
            if node.getType() != "traffic_light":
                continue
            node_id = node.getID()
            if node_id not in self.ts_ids:
                edge_ids = set(node.getIncoming())
                for candidate_i, ts in enumerate(self.ts_ids):
                    if node_for_ts[candidate_i] is not None:
                        continue
                    ts_obj = self.net_loaded.getTLS(ts)
                    ts_edge_ids = set(ts_obj.getEdges())
                    if edge_ids == ts_edge_ids:
                        i = candidate_i
                        node_for_ts[candidate_i] = node_id
                        break
            else:
                i = self.ts_ids.index(node_id)
                node_for_ts[i] = node_id

        for i, ts in enumerate(self.ts_ids):
            node = self.net_loaded.getNode(node_for_ts[i])

            neighbours = node.getNeighboringNodes()
            neighbour_ids = set()
            visited_nodes = set()
            node_queue = deque()

            for neighbour in neighbours:
                node_queue.append((neighbour, 1))

            while len(node_queue) > 0:
                candidate_node, candidate_dist = node_queue.pop()
                candidate_id = candidate_node.getID()

                if candidate_id in node_for_ts:
                    visited_nodes.add(candidate_id)
                    candidate_j = node_for_ts.index(candidate_id)
                    candidate_ts = self.ts_ids[candidate_j]
                    neighbour_ids.add(candidate_ts)

                elif candidate_dist > 5:
                    continue

                elif candidate_id not in visited_nodes:
                    visited_nodes.add(candidate_id)
                    candidate_neighbours = candidate_node.getNeighboringNodes()
                    for neighbour in candidate_neighbours:
                        node_queue.append((neighbour, candidate_dist + 1))

            for neighbour_id in neighbour_ids:
                if neighbour_id == ts:
                    continue
                j = self.ts_ids.index(neighbour_id)
                self.graph[i, j] = 1
                self.graph[j, i] = 1

        if obs_sharing == ObsSharing.ALL:
            self.graph = np.ones_like(self.graph)

        self.graph_nonzeros = {ts_i: [ts_j for j, ts_j in enumerate(self.ts_ids)
            if self.graph[i, j] == 1] for i, ts_i in enumerate(self.ts_ids)}

        self.infos = {ts: None for ts in self.ts_ids}
        self.last_acts = {ts: None for ts in self.ts_ids}
        self.last_rewards = {ts: 0 for ts in self.ts_ids}

        if isinstance(valid_acts, dict):
            self.valid_acts = []
            for ts in self.ts_ids:
                if (not self.fixed_ts and self.traffic_signals[ts].num_green_phases
                        != len(valid_acts[ts].keys())):
                    raise IndexError(f"Inconsistent act count in valid acts config for {ts}")
                self.valid_acts.append(valid_acts[ts])

            self.reverse_valid_acts = [{a: i for i, a in valid_acts[ts].items()}
                for ts in self.ts_ids]
        else:
            self.valid_acts = valid_acts
            self.reverse_valid_acts = None

        self.visualiser = None
        self.visualise_prefix = None
        self.visualise_zoom = visualise_zoom
        self.visualise_x = visualise_x
        self.visualise_y = visualise_y

        self.uncertainty_enabled = False
        self.failure_prob = failure_prob
        if failure_start is not None and failure_time is not None:
            min_len = min(len(failure_start), len(failure_time))
            failure_start = failure_start[:min_len]
            failure_time = failure_time[:min_len]
            for i in range(min_len - 1):
                if failure_start[i] + failure_time[i] > failure_start[i + 1]:
                    failure_start.pop(i + 1)
                    failure_time.pop(i + 1)
            self.failure_idx = 0
        else:
            self.failure_idx = None
        self.failure_start = failure_start
        self.failure_time = failure_time
        self.noise_mean = noise_mean
        self.noise_sd = noise_sd

        self.obs_mask = {ts: np.ones(self.traffic_signals[ts].observation_space.shape)
            for ts in self.ts_ids}
        self.rng = default_rng(seed=sumo_seed)

    def seed(self, seed):
        self.sumo_seed = seed

    def register_visualiser(self, visualiser, visualise_prefix):
        self.visualiser = visualiser
        self.visualise_prefix = visualise_prefix

    @property
    def observation_space(self):
        obs_space = {ts: self.traffic_signals[ts].observation_space for ts in self.ts_ids}

        if self.obs_sharing != ObsSharing.SELF:
            obs_space_shapes = {ts: obs_space[ts].shape for ts in self.ts_ids}
            obs_space_list = [[obs_space_shapes[j] for j in self.graph_nonzeros[ts]]
                for ts in self.ts_ids]
            obs_space_summed = [tuple(map(sum, zip(*space_list)))
                for space_list in obs_space_list]

            obs_space_vecs = [np.full(obs_space_sum, np.inf, dtype=np.float32)
                for obs_space_sum in obs_space_summed]
            obs_space = [spaces.Box(low=-obs_space_vec, high=obs_space_vec, dtype=np.float32)
                for obs_space_vec in obs_space_vecs]
        else:
            obs_space = [obs_space[ts] for ts in self.ts_ids]

        return obs_space

    @property
    def action_space(self):
        return [self.traffic_signals[ts].action_space for ts in self.ts_ids]

    def _compute_observations(self):
        raw_obs = {ts: self.traffic_signals[ts].compute_observation() for ts in self.ts_ids}
        noised_obs = {ts: self._noise_observations(ts, raw_obs[ts]) for ts in self.ts_ids}

        if self.obs_sharing != ObsSharing.SELF:
            shared_obs = {ts_i: np.concatenate(([noised_obs[ts_i],
                    *[raw_obs[ts_j] for ts_j in self.graph_nonzeros[ts_i] if ts_j != ts_i]]))
                for ts_i in self.ts_ids}
        else:
            shared_obs = raw_obs

        self.observations.update({ts: shared_obs[ts] for ts in self.ts_ids})

        return {ts: self.observations[ts].copy() for ts in self.observations.keys()}

    def _noise_observations(self, ts, obs):
        if not self.uncertainty_enabled:
            return obs

        orig_obs = obs
        obs_indices = self.traffic_signals[ts].obs_indices

        phase_indices = obs_indices[ObsEnum.PHASE] + obs_indices[ObsEnum.PHASE_ONEHOT]
        pressure_indices = obs_indices[ObsEnum.PRESSURE]

        if self.noise_sd > 0:
            noise = self.rng.normal(loc=self.noise_mean, scale=self.noise_sd,
                size=obs.shape)
            obs += noise

        sim_step_delta = self.sim_step - self.sim_begin_time

        if self.failure_prob > 0:
            if (self.failure_idx is None or sim_step_delta >=
                    self.failure_start[self.failure_idx]):
                obs_mask = self.rng.binomial(n=1, p=1-self.failure_prob, size=obs.shape)

                if self.failure_idx is not None:
                    self.failure_idx += 1
                    if self.failure_idx >= len(self.failure_start):
                        self.failure_idx = None
                    self.obs_mask[ts] = obs_mask
                else:
                    self.obs_mask[ts] = np.minimum(obs_mask,
                        self.obs_mask[ts])

            if self.failure_idx is not None:
                curr_failure_end = (self.failure_start[self.failure_idx - 1] +
                    self.failure_time[self.failure_idx - 1])
            else:
                curr_failure_end = np.inf
            if sim_step_delta <= curr_failure_end:
                obs = np.multiply(obs, self.obs_mask[ts])

        phase_obs = np.around(orig_obs[phase_indices])
        obs[phase_indices] = np.clip(phase_obs, 0,
                                     self.traffic_signals[ts].num_green_phases - 1)

        orig_obs = obs
        obs = np.clip(obs, 0, np.inf)
        obs[pressure_indices] = orig_obs[pressure_indices]

        return obs

    def _compute_rewards(self, evaluate=False):
        self.rewards.update(
            {ts: self.traffic_signals[ts].compute_reward(evaluate) for ts in self.ts_ids})
        return {ts: self.rewards[ts] for ts in self.rewards.keys()}

    def _compute_infos(self):
        by_vehtype = (self.info_mode == "vehtype")
        mean_list = [RewEnum.WAIT_TIME, RewEnum.WAIT_TIME_VEH, RewEnum.SPEED, RewEnum.SPEED_VEH]

        infos = {ts: self.traffic_signals[ts].compute_info(
                           by_vehtype=by_vehtype) for ts in self.ts_ids}
        for ts in self.ts_ids:
            self.infos[ts] = {rew_feat: infos[ts][rew_feat]["__all__"]["sum"]
                                    if rew_feat in mean_list else
                                    infos[ts][rew_feat]["__all__"]["mean"]
                                    for rew_feat in infos[ts].keys()}

        for rew_feat in infos[ts].keys():
            for key in infos[ts][rew_feat]:
                rews_sum = np.sum([infos[ts][rew_feat][key]["sum"]
                                           for ts in self.ts_ids])
                if (rew_feat in mean_list):
                    rews_count = np.sum([infos[ts][rew_feat][key]["sum"] /
                                         infos[ts][rew_feat][key]["mean"]
                                         if infos[ts][rew_feat][key]["sum"] > 0 else 0
                                         for ts in self.ts_ids])
                    rews_agg = rews_sum / (rews_count if rews_count > 0 else 1)
                else:
                    rews_agg = rews_sum

                if key not in self.infos.keys():
                    self.infos[key] = {}
                self.infos[key][rew_feat] = rews_agg

        return self.infos

    def info_callback(self, agent, *_):
        info = self._get_per_agent_info()
        return {key: info[key] for key in info.keys()
                if key.startswith(agent.name)}

    def reset(self, seed=None, **kwargs):
        super().reset(seed, **kwargs)

        if self.visualise_zoom is not None:
            self.sumo.gui.setZoom("View #0", self.visualise_zoom)
        if self.visualise_x is not None and self.visualise_y is not None:
            self.sumo.gui.setOffset("View #0", self.visualise_x, self.visualise_y)

        if self.prerun_time > 0:
            sumos = [self.sumo]

            for ts in self.ts_ids:
                for sumo in sumos:
                    sumo.trafficlight.setProgramLogic(ts, self.traffic_signals[ts].orig_logic)

            for _ in range(self.prerun_time):
                self._sumo_step()

            for ts in self.ts_ids:
                logic = self.traffic_signals[ts].logic
                if logic is not None:
                    self.sumo.trafficlight.setProgramLogic(ts, logic)

        if self.single_agent:
            return self._compute_observations()[self.ts_ids[0]], self._compute_info()
        else:
            return self._compute_observations()

    def step(self, action, get_infos=False, evaluate=False):
        observations, rewards, dones, _ = super().step(action)

        if evaluate:
            rewards = self._compute_rewards(evaluate)
        self.last_rewards = rewards
        infos = None
        if get_infos:
            infos = self._compute_infos()

        return observations, action, rewards, dones, infos

    def _run_steps(self):
        for _ in range(int(self.sim_delta_time)):
            if self.visualiser is not None and self.visualise_prefix is not None:
                n_steps = self.sim_max_time - (self.sim_begin_time + self.prerun_time)
                step_str = str(self.sim_step).zfill(int(np.floor(np.log10(n_steps)) + 1))

                visualise_path = os.path.join(self.visualiser.visdir,
                                              f"{self.visualise_prefix}_step_{step_str}.png")
                self.sumo.gui.screenshot("View #0", visualise_path, *self.visualiser.dims)

            self._sumo_step()
            for ts in self.ts_ids:
                self.traffic_signals[ts].update()

    def _inject_ssm(self, route_file, has_ttc, has_pet):
        xml_route = ET.parse(route_file)
        xml_route_root = xml_route.getroot()

        junk_xml = NamedTemporaryFile(delete=False).name

        for xml_child in xml_route_root:
            if xml_child.tag in ["vehicle", "trip", "flow"]:
                xml_ssm = ET.Element("param")
                xml_ssm.attrib["key"] = "has.ssm.device"
                xml_ssm.attrib["value"] = "true"
                xml_child.append(xml_ssm)

                xml_measures = ET.Element("param")
                xml_measures.attrib["key"] = "device.ssm.measures"
                measures = []
                if has_ttc:
                    measures.append("TTC")
                if has_pet:
                    measures.append("PET")
                xml_measures.attrib["value"] = " ".join(measures)
                xml_child.append(xml_measures)

                xml_thresholds = ET.Element("param")
                xml_thresholds.attrib["key"] = "device.ssm.thresholds"
                thresholds = []
                if has_ttc:
                    thresholds.append("100.0")
                if has_pet:
                    thresholds.append("100.0")
                xml_thresholds.attrib["value"] = " ".join(thresholds)
                xml_child.append(xml_thresholds)

                xml_trajectories = ET.Element("param")
                xml_trajectories.attrib["key"] = "device.ssm.trajectories"
                xml_trajectories.attrib["value"] = "true"
                xml_child.append(xml_trajectories)

                xml_range = ET.Element("param")
                xml_range.attrib["key"] = "device.ssm.range"
                xml_range.attrib["value"] = "true"
                xml_child.append(xml_range)

                xml_extratime = ET.Element("param")
                xml_extratime.attrib["key"] = "device.ssm.extratime"
                xml_extratime.attrib["value"] = "true"
                xml_child.append(xml_extratime)

                xml_file = ET.Element("param")
                xml_file.attrib["key"] = "device.ssm.file"
                xml_file.attrib["value"] = junk_xml
                xml_child.append(xml_file)

                xml_geo = ET.Element("param")
                xml_geo.attrib["key"] = "device.ssm.geo"
                xml_geo.attrib["value"] = "false"
                xml_child.append(xml_geo)

        temp_xml = NamedTemporaryFile(delete=False).name
        xml_route.write(temp_xml)
        return temp_xml

    @staticmethod
    def init_from_config(config):
        # RESCO environments
        if config.roadnet in signal_configs.keys():
            signal_config = signal_configs[config.roadnet]
            phase_pairs = signal_config["phase_pairs"]
            valid_acts = signal_config["valid_acts"]
            lane_sets = {key: signal_config[key]["lane_sets"] for key in signal_config.keys()
                if key not in ["phase_pairs", "corridors", "valid_acts"]}
        else:
            phase_pairs = None
            valid_acts = None
            lane_sets = None

        if config.roadnet == "cologne3":
            net_file = os.path.join(config.roadnet, "cologne3.net.xml")
            route_file = os.path.join(config.roadnet, "cologne3.rou.xml")
            begin_time = 25200
            max_time = 28800
        elif config.roadnet == "ingolstadt7":
            net_file = os.path.join(config.roadnet, "ingolstadt7.net.xml")
            route_file = os.path.join(config.roadnet, "ingolstadt7.rou.xml")
            begin_time = 57600
            max_time = 61200
        else:
            raise NotImplementedError("Unknown roadnet class")

        if config.visualise_zoom is None:
            visualise_zoom = 0
        else:
            visualise_zoom = config.visualise_zoom
        if config.visualise_x is None:
            visualise_x = 0
        else:
            visualise_x = config.visualise_x
        if config.visualise_y is None:
            visualise_y = 0
        else:
            visualise_y = config.visualise_y
        if config.sim_render != "gui":
            visualise_zoom = None
            visualise_x = None
            visualise_y = None

        if config.time_start is not None:
            begin_time = config.time_start
        if config.time_end is not None:
            max_time = config.time_end

        prerun_time = 0
        if config.time_prerun > 0:
            orig_begin_time = begin_time
            begin_time = max(begin_time - config.time_prerun, 0)
            prerun_time = int(orig_begin_time - begin_time)

        net_file = os.path.join(config.dir_data, net_file)
        route_file = os.path.join(config.dir_data, route_file)

        if config.enable_logs:
            exp_name = "exp" if config.exp_name is None else config.exp_name
            out_csv_filename = os.path.join(config.dir_logs, exp_name)
        else:
            out_csv_filename = None

        return MultiAgentSumoEnv(net_file, route_file, out_csv_name=out_csv_filename,
            obs_feat=config.obs_feat, obs_sharing=config.obs_sharing, rew_feat=config.rew_feat,
            rew_lambda=config.rew_lambda, rew_eval_feat=config.rew_eval_feat,
            rew_eval_lambda=config.rew_eval_lambda, rew_op=config.rew_op, rew_map=config.rew_map,
            rew_norm=config.rew_norm, info_feat=config.info_feat, info_mode=config.info_mode,
            begin_time=begin_time, max_time=max_time, prerun_time=prerun_time,
            waiting_time_memory=max_time, delta_time=config.time_delta,
            delta_time_act=config.time_delta_act, yellow_time=config.time_yellow,
            min_green=config.time_green_lower, max_green=config.time_green_upper,
            sumo_seed=config.seed, fixed_ts=config.fixed_ts, sumo_warnings=not config.sumo_silent,
            phase_pairs=phase_pairs, valid_acts=valid_acts, lane_sets=lane_sets,
            render_mode=config.sim_render, display_dims=config.sim_dims,
            visualise_zoom=visualise_zoom, visualise_x=visualise_x, visualise_y=visualise_y,
            failure_prob=config.failure_prob, failure_start=config.failure_start,
            failure_time=config.failure_time, noise_mean=config.noise_mean,
            noise_sd=config.noise_sd)

class FlexTrafficSignal(TrafficSignal):
    def __init__(self, env, ts_id, delta_time, yellow_time, min_green, max_green,
                 begin_time, reward_fn, sumo, obs_feat=None, rew_feat=None, rew_lambda=None,
                 rew_eval_feat=None, rew_eval_lambda=None, rew_op=RewOps.MAX, rew_map=lambda x: x,
                 rew_norm=False, info_feat=None, fixed_ts=False, delta_time_act=5):
        super().__init__(env, ts_id, delta_time, yellow_time,
                         min_green, max_green, begin_time, reward_fn=reward_fn, sumo=sumo)

        links = sumo.trafficlight.getControlledLinks(ts_id)
        links = [link for roadlink in links for link in roadlink]
        self.in_lanes = [link[0] for link in links]
        self.out_lanes = [link[1] for link in links]

        lanes_to_links = {lane: [link for i, link in enumerate(links)
            if self.in_lanes[i] == lane] for lane in set(self.in_lanes)}
        lanes_to_links_idx = {lane: 0 for lane in lanes_to_links.keys()}

        self.lane_sets = {
            "in": env.lane_sets[ts_id],
            "out": defaultdict(list)
        }
        for movement in self.lane_sets["in"].keys():
            movement_in_lanes = self.lane_sets["in"][movement]
            movement_link_in_lanes = [lane for lane in movement_in_lanes
                                      if lane in lanes_to_links_idx.keys()]
            movement_link_idx = [lanes_to_links_idx[lane] for lane in movement_link_in_lanes]

            movement_out_lanes = [lanes_to_links[lane][movement_link_idx[i]][1]
                for i, lane in enumerate(movement_link_in_lanes)]
            if len(movement_in_lanes) > 0 and len(movement_out_lanes) == 0:
                raise IndexError(f"No out lanes found for {ts_id} {movement}")

            for lane in movement_link_in_lanes:
                lanes_to_links_idx[lane] += 1
            self.lane_sets["out"][movement].extend(movement_out_lanes)

        self.phase_pairs = env.phase_pairs
        self.obs_feat = obs_feat
        self.rew_feat = rew_feat
        self.rew_lambda = rew_lambda
        self.rew_eval_feat = rew_eval_feat
        self.rew_eval_lambda = rew_eval_lambda
        self.info_feat = info_feat
        self.last_reward = 0
        self.rew_op = rew_op
        self.rew_map = rew_map
        self.rew_norm = rew_norm
        self.delta_time_act = delta_time_act
        self.act_counter = 0

        self.fixed_ts = fixed_ts
        if self.fixed_ts:
            sumo.trafficlight.setProgram(ts_id, "0")

        self.build_observation_space()
        self.vehtypes = list(sumo.vehicletype.getIDList()) + ["__all__"]
        self.init_waiting_times = {}

    @property
    def time_to_act(self):
        act_at_delta = (self.act_counter % self.delta_time_act == 0)
        return (super().time_to_act or self.fixed_ts) and act_at_delta

    @property
    def last_green_time(self):
        return self.env.sumo.trafficlight.getPhaseDuration(self.id)

    def build_observation_space(self):
        obs_dim = 0
        obs_spaces = []
        self.obs_indices = defaultdict(list)

        for obs in self.obs_feat:
            last_obs_dim = obs_dim
            if obs == ObsEnum.PHASE:
                obs_dim += 1
                obs_spaces.append(spaces.Discrete(1))
            elif obs == ObsEnum.PHASE_ONEHOT:
                obs_dim += self.num_green_phases
                obs_spaces.append(spaces.Discrete(self.num_green_phases))
            elif obs in [ObsEnum.IN_DENSITY, ObsEnum.QUEUE, ObsEnum.WAIT_TIME,
                         ObsEnum.SPEED, ObsEnum.MWAQ]:
                obs_dim += len(self.lanes)
                obs_spaces.extend([spaces.Discrete(10)
                    for _ in range(len(self.lanes))])
            elif obs in [ObsEnum.QUEUE_PHASE, ObsEnum.PRESSURE]:
                obs_dim += len(self.lane_sets["in"])
                obs_spaces.extend([spaces.Discrete(10)
                    for _ in range(len(self.lane_sets["in"]))])
            elif obs == ObsEnum.OUT_DENSITY:
                obs_dim += len(self.out_lanes)
                obs_spaces.extend([spaces.Discrete(10)
                    for _ in range(len(self.out_lanes))])
            elif obs == ObsEnum.MIN_GREEN:
                obs_dim += 1
                obs_spaces.append(spaces.Discrete(2))
            else:
                raise NotImplementedError("Unsupported observation enum")

            obs_range = np.arange(last_obs_dim, obs_dim)
            self.obs_indices[obs].extend(obs_range)

        self.obs_dim = obs_dim

        self.observation_space = spaces.Box(low=np.full(obs_dim, -np.inf, dtype=np.float32),
            high=np.full(obs_dim, np.inf, dtype=np.float32), dtype=np.float32)
        self.observation_space_discrete = spaces.Tuple(obs_spaces)

    def compute_observation(self):
        observation = []

        for obs in self.obs_feat:
            if obs == ObsEnum.PHASE:
                phase = int(self.green_phase)
                observation.append(phase)
            elif obs == ObsEnum.PHASE_ONEHOT:
                phase_onehot = [int(self.green_phase == i) for i in range(self.num_green_phases)]
                observation.extend(phase_onehot)
            elif obs == ObsEnum.IN_DENSITY:
                density = self.get_in_lanes_density()
                observation.extend(density)
            elif obs == ObsEnum.OUT_DENSITY:
                out_density = self.get_out_lanes_density()
                observation.extend(out_density)
            elif obs == ObsEnum.QUEUE:
                queue = self.get_lanes_queue(by_vehtype=False)["__all__"]
                observation.extend(queue)
            elif obs == ObsEnum.QUEUE_PHASE:
                queue_phase = self.get_phases_queue(return_pressure=False,
                                                    by_vehtype=False)["__all__"]
                observation.extend(queue_phase)
            elif obs == ObsEnum.PRESSURE:
                pressure = self.get_phases_queue(return_pressure=True,
                                                 by_vehtype=False)["__all__"]
                observation.extend(pressure)
            elif obs == ObsEnum.WAIT_TIME:
                wait_time = self.get_waiting_time(by_lane=True,
                                                 by_vehtype=False)["__all__"]
                wait_time = [np.sum(x) for x in wait_time]
                observation.extend(wait_time)
            elif obs == ObsEnum.SPEED:
                speed = self.get_speed(by_lane=True, by_vehtype=False)["__all__"]
                speed = [np.mean(x) for x in speed]
                observation.append(speed)
            elif obs == ObsEnum.MWAQ:
                mwaq = self.get_lanes_mwaq(by_vehtype=False)["__all__"]
                observation.append(mwaq)
            elif obs == ObsEnum.MIN_GREEN:
                min_green = int(self.time_since_last_phase_change >=
                    self.min_greens[self.green_phase] + self.yellow_times[self.green_phase])
                observation.append(min_green)
            else:
                raise NotImplementedError("Unsupported observation enum")

        return np.array(observation, dtype=np.float32)

    def compute_reward(self, evaluate=False):
        rew_feats = self.rew_eval_feat if evaluate else self.rew_feat
        rew_lambdas = self.rew_eval_lambda if evaluate else self.rew_lambda
        reward = 0

        for i, rew_feat in enumerate(rew_feats):
            raw_reward = self.get_raw_reward(rew_feat)["__all__"]
            rew_op = self.rew_op if not self.rew_norm else None

            reward_stats = self.get_reward_stats(raw_reward, rew_op)
            reward_part = reward_stats[self.rew_op] * rew_lambdas[i]

            if self.rew_norm:
                reward_part = reward_part / reward_stats["max"]

            if rew_feat not in [RewEnum.SPEED, RewEnum.SPEED_VEH]:
                reward_part *= -1

            reward += reward_part

        if self.rew_map:
            reward = self.rew_map(reward)

        return reward

    def compute_info(self, by_vehtype=False):
        infos = {}

        for rew_feat in self.info_feat:
            raw_reward_dict = self.get_raw_reward(rew_feat, by_vehtype)
            infos[rew_feat] = {}

            for vehtype in raw_reward_dict:
                raw_reward = raw_reward_dict[vehtype]
                if len(raw_reward) == 0:
                    raw_reward = [0]
                info = self.get_reward_stats(raw_reward)
                infos[rew_feat][vehtype] = info

        return infos

    def get_raw_reward(self, rew_feat, by_vehtype=False):
        if rew_feat == RewEnum.VOLUME:
            if by_vehtype:
                self._update_vehtypes()
            raw_reward = self._get_veh_list_dict(by_vehtype=by_vehtype)
            raw_reward = {key: len(value) for key, value in raw_reward.items()}
        elif rew_feat == RewEnum.QUEUE:
            raw_reward = self.get_lanes_queue(by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.PRESSURE:
            raw_reward = self.get_phases_queue(return_pressure=True,
                                               by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.WAIT_TIME:
            raw_reward = self.get_waiting_time(by_lane=True,
                                               by_vehtype=by_vehtype)
            raw_reward = {key: [self.get_reward_stats(x, self.rew_op)
                for x in value] for key, value in raw_reward.items()}
        elif rew_feat == RewEnum.WAIT_TIME_VEH:
            raw_reward = self.get_waiting_time(by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.SPEED:
            raw_reward = self.get_speed(by_lane=True, by_vehtype=by_vehtype)
            raw_reward = {key: [self.get_reward_stats(x, self.rew_op)
                for x in value] for key, value in raw_reward.items()}
        elif rew_feat == RewEnum.SPEED_VEH:
            raw_reward = self.get_speed(by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.MWAQ:
            raw_reward = self.get_lanes_mwaq(by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.TTC:
            raw_reward = self.get_ttc(by_vehtype=by_vehtype)
        elif rew_feat == RewEnum.PET:
            raw_reward = self.get_pet(by_vehtype=by_vehtype)
        else:
            raise NotImplementedError("Unsupported reward enum")

        return raw_reward

    def get_reward_stats(self, raw_reward, op=None):
        if len(raw_reward) == 0:
            return {
                "sum": 0, "min": 0, "p10": 0, "mean": 0,
                "median": 0, "p90": 0, "max": 0, "std": 0
            }
        else:
            raw_reward = np.clip(raw_reward, -1e2, 1e2)
            ops_dict = {
                "sum": np.sum,
                "min": np.min,
                "p10": lambda x: np.percentile(x, 10),
                "mean": np.mean,
                "median": np.median,
                "p90": lambda x: np.percentile(x, 90),
                "max": np.max,
                "std": np.std
            }
            if op is None:
                return {op: ops_dict[op](raw_reward) for op in ops_dict.keys()}
            else:
                return {op: ops_dict[op](raw_reward)}

    def _update_vehtypes(self):
        veh_list = []
        for lane in self.in_lanes:
            veh_list += self.env.sumo.lane.getLastStepVehicleIDs(lane)

        for veh in veh_list:
            vehtype = self.env.sumo.vehicle.getTypeID(veh)
            self.vehtypes.add(vehtype)

    def _get_veh_list_dict(self, by_vehtype=False, lanes=None):
        if lanes is None:
            lanes = self.lanes

        veh_list = {vehtype: [] for vehtype in
                    (self.vehtypes if by_vehtype else ["__all__"])}
        for lane in lanes:
            veh_list["__all__"] += self.sumo.lane.getLastStepVehicleIDs(lane)

        if by_vehtype:
            for veh in veh_list["__all__"]:
                vehtype = self.sumo.vehicle.getTypeID(veh)
                veh_list[vehtype].append(veh)

        return veh_list

    def get_lanes_queue(self, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        queues = {vehtype: [] for vehtype in
                  (self.vehtypes if by_vehtype else ["__all__"])}
        queues["__all__"] = [
            self.sumo.lane.getLastStepHaltingNumber(lane)
            for lane in self.lanes
        ]

        if by_vehtype:
            for lane in self.lanes:
                veh_list = self._get_veh_list_dict(by_vehtype=by_vehtype, lanes=[lane])
                for vehtype in veh_list:
                    if vehtype != "__all__":
                        halted_vehs = [veh for veh in veh_list[vehtype]
                                       if self.sumo.vehicle.getSpeed(veh) < 0.1]
                        queues[vehtype].append(len(halted_vehs))

        return queues

    def get_phases_queue(self, return_pressure=False, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        queues = {vehtype: [] for vehtype in
                  (self.vehtypes if by_vehtype else ["__all__"])}
        in_lanes = self.lane_sets["in"]
        out_lanes = self.lane_sets["out"]

        for direction in in_lanes.keys():
            in_queue = np.sum([self.sumo.lane.getLastStepHaltingNumber(lane)
                               for lane in in_lanes[direction]])

            if by_vehtype:
                in_queues = {vehtype: 0 for vehtype in
                             (self.vehtypes if by_vehtype else ["__all__"])}
                veh_list = self._get_veh_list_dict(by_vehtype, lanes=in_lanes[direction])
                for vehtype in veh_list:
                    if vehtype != "__all__":
                        halted_vehs = [veh for veh in veh_list[vehtype]
                                       if self.sumo.vehicle.getSpeed(veh) < 0.1]
                        in_queues[vehtype] = len(halted_vehs)

            if return_pressure:
                out_queue = np.sum([self.sumo.lane.getLastStepHaltingNumber(lane)
                                    for lane in out_lanes[direction]])
                queues["__all__"].append(in_queue - out_queue)

                if by_vehtype:
                    out_queues = {vehtype: 0 for vehtype in
                                  (self.vehtypes if by_vehtype else ["__all__"])}
                    veh_list = self._get_veh_list_dict(by_vehtype, lanes=out_lanes[direction])
                    for vehtype in veh_list:
                        if vehtype != "__all__":
                            halted_vehs = [veh for veh in veh_list[vehtype]
                                        if self.sumo.vehicle.getSpeed(veh) < 0.1]
                            out_queues[vehtype] = len(halted_vehs)

                        queues[vehtype].append(in_queues[vehtype] - out_queues[vehtype])
            else:
                queues["__all__"].append(in_queue)

        return queues

    def get_waiting_time(self, by_lane=False, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        wait_times = {vehtype: [] for vehtype in
                      (self.vehtypes if by_vehtype else ["__all__"])}
        existing_veh_list = self.init_waiting_times.keys()
        curr_veh_list = []

        for lane in self.lanes:
            if by_lane:
                wait_times_lane = {vehtype: [] for vehtype in
                                   (self.vehtypes if by_vehtype else ["__all__"])}

            veh_list = self.sumo.lane.getLastStepVehicleIDs(lane)
            curr_veh_list += veh_list
            for veh in veh_list:
                if veh not in existing_veh_list:
                    self.init_waiting_times[veh] = (
                        self.sumo.vehicle.getAccumulatedWaitingTime(veh) -
                        self.sumo.vehicle.getWaitingTime(veh)
                    )

                wait_time = (self.sumo.vehicle.getAccumulatedWaitingTime(veh) -
                             self.init_waiting_times[veh])
                if by_vehtype:
                    vehtype = self.sumo.vehicle.getTypeID(veh)
                if by_lane:
                    wait_times_lane["__all__"].append(wait_time)
                    if by_vehtype:
                        wait_times_lane[vehtype].append(wait_time)
                else:
                    wait_times["__all__"].append(wait_time)
                    if by_vehtype:
                        wait_times[vehtype].append(wait_time)

            if len(wait_times["__all__"]) == 0:
                wait_times["__all__"] = [0]
            if by_lane:
                if len(wait_times_lane["__all__"]) == 0:
                    wait_times_lane["__all__"] = [0]
                for key in wait_times_lane.keys():
                    wait_times[key].append(wait_times_lane[key])

        for veh in set(existing_veh_list) - set(curr_veh_list):
            del self.init_waiting_times[veh]

        return wait_times

    def get_speed(self, by_lane=False, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        speeds = {vehtype: [] for vehtype in
                  (self.vehtypes if by_vehtype else ["__all__"])}
        for lane in self.lanes:
            if by_lane:
                speeds_lane = {vehtype: [] for vehtype in
                               (self.vehtypes if by_vehtype else ["__all__"])}
            veh_list = self.sumo.lane.getLastStepVehicleIDs(lane)

            for veh in veh_list:
                speed = self.sumo.vehicle.getSpeed(veh)
                if by_vehtype:
                    vehtype = self.sumo.vehicle.getTypeID(veh)
                if by_lane:
                    speeds_lane["__all__"].append(speed)
                    if by_vehtype:
                        speeds_lane[vehtype].append(speed)
                else:
                    speeds["__all__"].append(speed)
                    if by_vehtype:
                        speeds[vehtype].append(speed)

            if len(speeds["__all__"]) == 0:
                speeds["__all__"] = [0]
            if by_lane:
                if len(speeds_lane["__all__"]) == 0:
                    speeds_lane["__all__"] = [0]
                for key in speeds_lane.keys():
                    speeds[key].append(speeds_lane[key])

        return speeds

    def get_lanes_mwaq(self, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        mwaq_per_lane = {vehtype: [] for vehtype in
                         (self.vehtypes if by_vehtype else ["__all__"])}
        wait_times = self.get_waiting_time(by_lane=True, by_vehtype=by_vehtype)
        queue_lengths = self.get_lanes_queue(by_vehtype=by_vehtype)

        for vehtype in wait_times.keys():
            for i in range(len(self.lanes)):
                if len(wait_times[vehtype][i]) == 0:
                    mwaq = 0
                else:
                    max_wait_time = np.max(wait_times[vehtype][i])
                    mwaq = queue_lengths[vehtype][i] * max_wait_time
                mwaq_per_lane[vehtype].append(mwaq)

        return mwaq_per_lane

    def get_ttc(self, by_vehtype=False):
        return self._get_veh_param("device.ssm.minTTC", by_vehtype)

    def get_pet(self, by_vehtype=False):
        return self._get_veh_param("device.ssm.minPET", by_vehtype)

    def _get_veh_param(self, param, by_vehtype=False):
        if by_vehtype:
            self._update_vehtypes()
        vals = {vehtype: [] for vehtype in
                  (self.vehtypes if by_vehtype else ["__all__"])}
        for lane in self.in_lanes:
            veh_list = self.env.sumo.lane.getLastStepVehicleIDs(lane)

            for veh in veh_list:
                val = self.env.sumo.vehicle.getParameter(veh, param)
                try:
                    val = float(val)
                except ValueError:
                    val = 0
                if by_vehtype:
                    vehtype = self.env.sumo.vehicle.getTypeID(veh)
                vals["__all__"].append(val)
                if by_vehtype:
                    vals[vehtype].append(val)

            if len(vals["__all__"]) == 0:
                vals["__all__"] = [0]

        return vals
