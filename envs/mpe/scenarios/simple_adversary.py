import numpy as np
from envs.mpe.core import World, Agent, Landmark
from envs.mpe.scenario import BaseScenario

class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_agents = 3
        world.num_agents = num_agents
        num_adversaries = 1
        num_landmarks = num_agents - 1
        # add agents
        world.agents = [Agent() for _ in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = False
            agent.silent = True
            agent.adversary = True if i < num_adversaries else False
            agent.size = 0.15
        # add landmarks
        world.landmarks = [Landmark() for _ in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = 'landmark %d' % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.08
        # make initial conditions
        self.reset_world(world)
        return world

    def reset_world(self, world):
        # random properties for agents
        world.agents[0].color = np.array([0.85, 0.35, 0.35])
        for agent in world.agents:
            agent.color = np.array([0.35, 0.35, 0.85])
        # random properties for landmarks
        for landmark in world.landmarks:
            landmark.color = np.array([0.15, 0.15, 0.15])
        # set goal landmark
        goal = np.random.choice(world.landmarks)
        goal.color = np.array([0.15, 0.65, 0.15])
        for agent in world.agents:
            agent.goal_a = goal
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = np.random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for landmark in world.landmarks:
            landmark.state.p_pos = np.random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    def benchmark_data(self, agent, world):
        # returns data for benchmarking purposes
        if agent.adversary:
            dists = []
            for l in world.landmarks:
                dists.append(np.sum(np.square(agent.state.p_pos - l.state.p_pos)))
            dists.append(np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos)))
            return tuple(dists)
        else:
            dists = []
            for l in world.landmarks:
                dists.append(np.sum(np.square(agent.state.p_pos - l.state.p_pos)))
            dists.append(np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos)))
            return tuple(dists)

    # return all agents that are not adversaries
    def good_agents(self, world):
        return [agent for agent in world.agents if not agent.adversary]

    # return all adversarial agents
    def adversaries(self, world):
        return [agent for agent in world.agents if agent.adversary]

    def reward(self, agent, world):
        # Agents are rewarded based on minimum agent distance to each landmark
        return (self.adversary_reward(agent, world) if agent.adversary else
                self.agent_reward(agent, world))

    def agent_reward(self, _, world):
        # Calculate negative reward for adversary
        adversary_agents = self.adversaries(world)
        adv_rew = sum([np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                        for a in adversary_agents])

        # Calculate positive reward for agents
        good_agents = self.good_agents(world)
        pos_rew = -min(
            [np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                for a in good_agents])
        return pos_rew + adv_rew

    def adversary_reward(self, agent, _):
        # Rewarded based on proximity to the goal landmark
        return -np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))

    def get_diff(self, d, t):
        if d < -t:
            return [1., 0.]
        elif d > t:
            return [0., 1.]
        else:
            return [0., 0.]

    def observation(self, agent, world):
        t = 0.08
        # get positions of all entities in this agent's reference frame
        entity_pos, entity_inds = [], []
        for entity in world.landmarks:
            diff = entity.state.p_pos - agent.state.p_pos
            entity_pos.append(diff)
            for d in diff:
                if d < -t:
                    entity_inds.extend([1., 0.])
                elif d > t:
                    entity_inds.extend([0., 1.])
                else:
                    entity_inds.extend([0., 0.])
        # entity colors
        entity_color = []
        for entity in world.landmarks:
            entity_color.append(entity.color)
        # communication of all other agents
        other_pos, other_inds = [], []
        for other in world.agents:
            if other is agent: continue
            diff = other.state.p_pos - agent.state.p_pos
            other_pos.append(diff)
            for d in diff:
                if d < -t:
                    other_inds.extend([1., 0.])
                elif d > t:
                    other_inds.extend([0., 1.])
                else:
                    other_inds.extend([0., 0.])
        # goals of good agent
        agent_goal_inds = []
        if not agent.adversary:
            goal_diff = agent.goal_a.state.p_pos - agent.state.p_pos
            for _ in goal_diff:
                if d < -t:
                    agent_goal_inds.extend([1., 0.])
                elif d > t:
                    agent_goal_inds.extend([0., 1.])
                else:
                    agent_goal_inds.extend([0., 0.])
        # default obs space: continuous
        if not agent.adversary:
            ob = np.concatenate([agent.goal_a.state.p_pos - agent.state.p_pos] + entity_pos + other_pos)
        else:
            ob = np.concatenate(entity_pos + other_pos)
        return ob
