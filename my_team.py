# my_team.py
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html


import random
import util
from capture_agents import CaptureAgent
from game import Directions
from util import nearest_point


def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='MinimaxDefensiveAgent',
                num_training=0):
    """
    Create agents by name
    """
    def _make(name, idx):
        cls = globals().get(name)
        if cls is None:
            raise ValueError("Unknown agent class: %s" % name)
        return cls(idx)
    return [_make(first, first_index), _make(second, second_index)]


class SmartAgent(CaptureAgent):
    """
    Implementations:
    - dead-end detection (simple local check)
    - textbook A* (maintain g, f, came_from, reconstruct path)
    - utility helpers for gate selection and safety checks
    """

    def register_initial_state(self, game_state):
        super(SmartAgent, self).register_initial_state(game_state)
        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height

        # history for livelock detection
        self.obs_history = []
        self.stuck_target = None

        # boundary / midpoint for this side
        self.mid_x = (self.width - 1) // 2 if self.red else self.width // 2
        self.boundary = [p for p in [(self.mid_x, y) for y in range(self.height)] if not self.walls[p[0]][p[1]]]

        # precompute dead-ends set
        self.dead_ends = self._find_dead_ends(game_state)

    def _find_dead_ends(self, game_state):
        """Return set of positions that are local dead-ends (3 or more neighboring walls)"""
        walls = game_state.get_walls()
        dead_ends = set()
        for x in range(1, self.width - 1):
            for y in range(1, self.height - 1):
                if walls[x][y]:
                    continue
                neighbors = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
                wall_count = sum(1 for nx, ny in neighbors if walls[nx][ny])
                if wall_count >= 3:
                    dead_ends.add((x, y))
        return dead_ends

    def _gate_positions(self):
        """Return dictionary of top/mid/bottom gate positions"""
        if not self.boundary:
            return {'top': self.start, 'mid': self.start, 'bot': self.start}
        n = len(self.boundary)
        top = self.boundary[-2] if n > 2 else self.boundary[-1]
        bot = self.boundary[1] if n > 2 else self.boundary[0]
        mid = self.boundary[n // 2]
        return {'top': top, 'mid': mid, 'bot': bot}

    def select_flanking_gate(self, game_state, visible_ghosts):
        """
        Choose a gate by maximizing the minimal distance to visible ghosts
        Ties are broken deterministically
        """
        gates = list(self._gate_positions().values())
        if not gates:
            return self.start

        pos = game_state.get_agent_position(self.index)

        def min_dist_to_ghost(gate):
            if not visible_ghosts:
                return float('inf')
            return min(self.get_maze_distance(gate, g.get_position()) for g in visible_ghosts if g.get_position())

        gates_sorted = sorted(gates, key=lambda g: (-min_dist_to_ghost(g), self.get_maze_distance(pos, g)))
        return gates_sorted[0]

    def simulation_safe(self, game_state, target_pos, max_depth=20):
        """
        if nearest visible ghost is sufficiently far
        compared to our distance to target, consider it safe
        """
        my_pos = game_state.get_agent_position(self.index)
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        ghosts = [e for e in enemies if not e.is_pacman and e.get_position() is not None and e.scared_timer == 0]
        if not ghosts:
            return True

        my_dist = self.get_maze_distance(my_pos, target_pos)
        ghost_dists = [self.get_maze_distance(target_pos, g.get_position()) for g in ghosts]
        if not ghost_dists:
            return True
        min_ghost_dist = min(ghost_dists)
        # guard: if we reach target significantly earlier than ghosts, accept risk
        return (my_dist * 2 + 2) < min_ghost_dist

    # A* implementation from the lecture notes
    def _a_star(self, game_state, target_pos, dangerous_agents, padding=True):
        """
        - dangerous_agents: list of agent states whose positions should be avoided
        - padding: whether to avoid immediate neighbor tiles around dangerous agents.
        """
        start = nearest_point(game_state.get_agent_position(self.index))
        if start == target_pos:
            return Directions.STOP

        # Build unsafe set
        unsafe = set()
        for agent in dangerous_agents:
            pos = agent.get_position()
            if pos is None:
                continue
            gpos = nearest_point(pos)
            gx, gy = int(gpos[0]), int(gpos[1])
            unsafe.add((gx, gy))
            if padding:
                unsafe.update([(gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)])

        def neighbors_of(node):
            x, y = int(node[0]), int(node[1])
            for nx, ny, action in ((x + 1, y, Directions.EAST), (x - 1, y, Directions.WEST),
                                   (x, y + 1, Directions.NORTH), (x, y - 1, Directions.SOUTH)):
                if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[nx][ny]:
                    yield (nx, ny), action

        # A* structures
        frontier = util.PriorityQueue()
        g_score = {start: 0}
        f_score = {start: self.get_maze_distance(start, target_pos)}
        came_from = {}

        frontier.push(start, f_score[start])

        while not frontier.is_empty():
            current = frontier.pop()
            if current == target_pos:
                # reconstruct path and return first action
                path = []
                node = current
                while node != start:
                    prev, action = came_from[node]
                    path.append(action)
                    node = prev
                return path[-1] if path else Directions.STOP

            for nbr, action in neighbors_of(current):
                if nbr in unsafe:
                    continue
                tentative_g = g_score[current] + (1 + (3 if nbr in self.dead_ends else 0))
                if tentative_g < g_score.get(nbr, float('inf')):
                    came_from[nbr] = (current, action)
                    g_score[nbr] = tentative_g
                    h = self.get_maze_distance(nbr, target_pos)
                    f = tentative_g + h
                    f_score[nbr] = f
                    frontier.push(nbr, f)

        return None  # no path found

    # class wrapper for A*
    def go_around(self, game_state, target_pos, dangerous_agents):
        return self._a_star(game_state, target_pos, dangerous_agents, padding=False)

    # wrapper to keep CaptureAgent compatibility
    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    # default learning-style stubs (kept for compatibility)
    def get_features(self, game_state, action):
        return util.Counter()

    # for default model no weights
    def get_weights(self, game_state, action):
        return {}


class OffensiveReflexAgent(SmartAgent):
    """
    Attacking agent: prioritises capsules, avoids dead-end food unless simulation_safe,
    uses flanking gates when pressured, and falls back to reflex evaluation.
    """

    def register_initial_state(self, game_state):
        super(OffensiveReflexAgent, self).register_initial_state(game_state)
        self.obs_history = []
        self.stuck_target = None
        self.retreat_steps = 0
        self.chase_timer = 0
        self.middle_failed = False

    def _select_food_target(self, game_state, active_ghosts):
        """Prefer nearest safe food, accept dead-end food only if simulation predicts safety."""
        food = self.get_food(game_state).as_list()
        if not food:
            return None
        my_pos = game_state.get_agent_position(self.index)

        candidates = []
        for f in food:
            if f in self.dead_ends and not self.simulation_safe(game_state, f):
                continue
            candidates.append(f)
        if not candidates:
            candidates = food
        return min(candidates, key=lambda p: self.get_maze_distance(my_pos, p))

    def _flanking_gate_strategy(self, game_state, ghosts):
        """
        Our strategy:
        - Attempt middle first since it's the broadest
        - If that path failed recently, choose the gate with larger clearance from ghosts
        """
        gates = self._gate_positions()
        mid = gates['mid']
        if not self.middle_failed:
            return mid
        # Compare top/bot clearance
        visible = [g for g in ghosts if g.get_position() is not None]
        if not visible:
            return random.choice([gates['top'], gates['bot']])
        def clearance(gate):
            return min(self.get_maze_distance(gate, g.get_position()) for g in visible)
        return max([gates['top'], gates['bot']], key=clearance)

    def choose_action(self, game_state):
        legal = game_state.get_legal_actions(self.index)
        if Directions.STOP in legal:
            legal.remove(Directions.STOP)
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # gather visible opponents
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        active_ghosts = [e for e in enemies if not e.is_pacman and e.get_position() is not None and e.scared_timer == 0]
        scared_ghosts = [e for e in enemies if not e.is_pacman and e.get_position() is not None and e.scared_timer > 0]

        # priority: nearby capsules if no direct threat
        capsules = self.get_capsules(game_state)
        if capsules:
            nearest_cap = min(capsules, key=lambda c: self.get_maze_distance(my_pos, c))
            cap_dist = self.get_maze_distance(my_pos, nearest_cap)
            direct_threat = any(self.get_maze_distance(my_pos, g.get_position()) <= 3 for g in active_ghosts) if active_ghosts else False
            if cap_dist < 5 and not direct_threat:
                a = self.go_around(game_state, nearest_cap, active_ghosts)
                if a in legal and a is not None:
                    return a

        # reset middle strategy when safely back and carrying nothing
        if not my_state.is_pacman and my_state.num_carrying == 0:
            self.middle_failed = False

        # opportunistic defense: chase invaders on our side
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
        if self.chase_timer > 0:
            self.chase_timer -= 1
            if not invaders:
                self.chase_timer = 0
        if not my_state.is_pacman and invaders and self.chase_timer == 0:
            closest = min(invaders, key=lambda i: self.get_maze_distance(my_pos, i.get_position()))
            if self.get_maze_distance(my_pos, closest.get_position()) <= 2:
                self.chase_timer = 4
        if self.chase_timer > 0 and invaders:
            target = min(invaders, key=lambda i: self.get_maze_distance(my_pos, i.get_position()))
            best = min(legal, key=lambda a: self.get_maze_distance(self.get_successor(game_state, a).get_agent_position(self.index), target.get_position()))
            return best

        # livelock detection
        self.obs_history.append(my_pos)
        if len(self.obs_history) > 30:
            self.obs_history.pop(0)
        is_stuck = False
        if len(self.obs_history) >= 10 and len(set(self.obs_history[-10:])) <= 3:
            is_stuck = True
        if len(self.obs_history) >= 30 and len(set(self.obs_history)) <= 12:
            is_stuck = True

        # retreat logic
        if self.retreat_steps > 0:
            self.retreat_steps -= 1
            gates = self._gate_positions()
            retreat_target = random.choice([gates['top'], gates['bot']])
            a = self.go_around(game_state, retreat_target, active_ghosts)
            if a in legal and a is not None:
                return a
            return random.choice(legal) if legal else Directions.STOP

        # if stuck and ghosts present: back off and pick flank
        if is_stuck and active_ghosts:
            self.middle_failed = True
            self.stuck_target = self._flanking_gate_strategy(game_state, active_ghosts)
            self.retreat_steps = 5
            a = self.go_around(game_state, self.stuck_target, active_ghosts)
            if a in legal and a is not None:
                return a

        # pick up capsule if we can reach it before ghosts
        if capsules and active_ghosts:
            nearest_cap = min(capsules, key=lambda c: self.get_maze_distance(my_pos, c))
            dist_to_cap = self.get_maze_distance(my_pos, nearest_cap)
            dist_ghost_to_me = min(self.get_maze_distance(my_pos, g.get_position()) for g in active_ghosts)
            if dist_ghost_to_me > dist_to_cap:
                a = self.go_around(game_state, nearest_cap, active_ghosts)
                if a in legal and a is not None:
                    return a

        # survival: if a ghost is too close, move toward a safer gate
        if active_ghosts:
            closest_dist = min(self.get_maze_distance(my_pos, g.get_position()) for g in active_ghosts)
            if closest_dist <= 5:
                flank = self._flanking_gate_strategy(game_state, active_ghosts)
                a = self.go_around(game_state, flank, active_ghosts)
                if a in legal and a is not None:
                    return a

        # return home when carrying many pellets or time is low
        carrying = my_state.num_carrying
        time_left = game_state.data.timeleft
        food_left = len(self.get_food(game_state).as_list())
        go_home = carrying > 5 or (time_left < 200 and carrying > 0) or food_left <= 2
        if scared_ghosts:
            go_home = False  # exploit scared ghosts instead of returning
        if go_home:
            # choose action that minimizes distance to any safe cell
            def home_score(a):
                pos2 = self.get_successor(game_state, a).get_agent_position(self.index)
                dist = min(self.get_maze_distance(pos2, b) for b in self.boundary)
                if active_ghosts:
                    ghost_dist = min(self.get_maze_distance(pos2, g.get_position()) for g in active_ghosts)
                    if ghost_dist <= 1:
                        dist += 1
                return dist
            best = min(legal, key=home_score)
            return best

        # if ghosts are scared: hunt them
        if scared_ghosts:
            target = min(scared_ghosts, key=lambda g: self.get_maze_distance(my_pos, g.get_position()))
            a = self.go_around(game_state, target.get_position(), dangerous_agents=[])
            if a in legal and a is not None:
                return a

        # normal food search
        food_target = self._select_food_target(game_state, active_ghosts)
        if food_target:
            a = self.go_around(game_state, food_target, active_ghosts)
            if a in legal and a is not None:
                return a

        # fallback: simple reflex evaluation
        return self.choose_offensive_action(game_state, legal, active_ghosts, scared_ghosts)

    def choose_offensive_action(self, game_state, actions, active_ghosts, scared_ghosts):
        # compute simple feature-based evaluation and pick best
        values = [self.evaluate(game_state, a, scared_ghosts) for a in actions]
        maxv = max(values) if values else None
        candidates = [a for a, v in zip(actions, values) if v == maxv]
        return random.choice(candidates) if candidates else random.choice(actions)

    def evaluate(self, game_state, action, scared_ghosts):
        features = self.get_features(game_state, action, scared_ghosts)
        weights = self.get_weights(game_state, action, scared_ghosts)
        return features * weights

    def get_features(self, game_state, action, scared_ghosts):
        features = util.Counter()
        succ = self.get_successor(game_state, action)
        pos = succ.get_agent_state(self.index).get_position()
        foods = self.get_food(succ).as_list()
        features['successor_score'] = -len(foods)
        if foods:
            features['distance_to_food'] = min(self.get_maze_distance(pos, f) for f in foods)
            closest = min(foods, key=lambda f: self.get_maze_distance(pos, f))
            if closest in self.dead_ends and not self.simulation_safe(game_state, closest):
                features['distance_to_food'] += 100
        caps = self.get_capsules(succ)
        if caps:
            features['capsule_dist'] = min(self.get_maze_distance(pos, c) for c in caps)
        return features

    def get_weights(self, game_state, action, scared_ghosts):
        # if ate capsule
        if scared_ghosts:
            return {'successor_score': 200, 'dist_to_scared': -20, 'eat_ghost': 1}
        # normal behavior
        return {'successor_score': 100, 'distance_to_food': -1, 'capsule_dist': -2}


class MinimaxDefensiveAgent(SmartAgent):
    """
    Minimax defensive agent with alpha-beta prune
    """

    def __init__(self, index, depth=2):
        super(MinimaxDefensiveAgent, self).__init__(index)
        self.depth = depth
        self.last_food = []
        self.target = None
        self.step_count = 0

    def register_initial_state(self, game_state):
        super(MinimaxDefensiveAgent, self).register_initial_state(game_state)
        self.last_food = self.get_food_you_are_defending(game_state).as_list()
        self.target = None
        self.step_count = 0

    def choose_action(self, game_state):
        legal = game_state.get_legal_actions(self.index)
        if Directions.STOP in legal:
            legal.remove(Directions.STOP)
        self.step_count += 1

        my_pos = game_state.get_agent_position(self.index)
        opponents = self.get_opponents(game_state)

        # Visible invaders
        invaders = [(i, game_state.get_agent_state(i)) for i in opponents
                    if game_state.get_agent_state(i).is_pacman and game_state.get_agent_state(i).get_position() is not None]

        # If no invaders: patrol towards midpoint gate
        mid_gate = self.boundary[len(self.boundary) // 2] if self.boundary else my_pos
        if not invaders:
            # prefer to stay near the middle gate
            best = min(legal, key=lambda a: self.get_maze_distance(self.get_successor(game_state, a).get_agent_position(self.index), mid_gate))
            return best

        # choose the closest invader and run minimax with alpha-beta
        invader_index = min(invaders, key=lambda t: self.get_maze_distance(my_pos, t[1].get_position()))[0]

        best_score = float('-inf')
        best_actions = []
        alpha = float('-inf')
        beta = float('inf')

        for a in legal:
            succ = self.get_successor(game_state, a)
            score = self._min_value(succ, self.depth - 1, invader_index, alpha, beta)
            if score > best_score:
                best_score = score
                best_actions = [a]
            elif score == best_score:
                best_actions.append(a)
            alpha = max(alpha, best_score)

        return random.choice(best_actions) if best_actions else random.choice(legal)

    def _max_value(self, game_state, depth, invader_index, alpha, beta):
        if depth == 0:
            return self.evaluate_state(game_state, invader_index)
        actions = game_state.get_legal_actions(self.index)
        if Directions.STOP in actions:
            actions.remove(Directions.STOP)
        if not actions:
            return self.evaluate_state(game_state, invader_index)
        v = float('-inf')
        for a in actions:
            succ = self.get_successor(game_state, a)
            v = max(v, self._min_value(succ, depth - 1, invader_index, alpha, beta))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    def _min_value(self, game_state, depth, invader_index, alpha, beta):
        if depth == 0:
            return self.evaluate_state(game_state, invader_index)
        inv_state = game_state.get_agent_state(invader_index)
        if inv_state.get_position() is None:
            return self.evaluate_state(game_state, invader_index)
        actions = game_state.get_legal_actions(invader_index)
        if Directions.STOP in actions:
            actions.remove(Directions.STOP)
        if not actions:
            return self.evaluate_state(game_state, invader_index)
        v = float('inf')
        for a in actions:
            succ = game_state.generate_successor(invader_index, a)
            v = min(v, self._max_value(succ, depth - 1, invader_index, alpha, beta))
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    def evaluate_state(self, game_state, invader_index):
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        inv_state = game_state.get_agent_state(invader_index)
        inv_pos = inv_state.get_position()

        # If invader is gone or no longer pacman, high reward
        if inv_pos is None or not inv_state.is_pacman:
            return 1000

        defended_food = self.get_food_you_are_defending(game_state).as_list()
        dist_inv_to_food = min((self.get_maze_distance(inv_pos, f) for f in defended_food), default=10)
        dist_me_to_inv = self.get_maze_distance(my_pos, inv_pos)

        features = util.Counter()
        features['inv_far_from_food'] = dist_inv_to_food
        features['me_close_to_inv'] = -dist_me_to_inv
        features['on_defense'] = 0 if my_state.is_pacman else 1

        weights = {'inv_far_from_food': 1.0, 'me_close_to_inv': 2.0, 'on_defense': 50.0}
        return features * weights

    def _patrol_action(self, game_state, actions):
        """Fallback patrol behavior that moves towards recently eaten food or a defended cluster"""
        my_pos = game_state.get_agent_position(self.index)
        current_food = self.get_food_you_are_defending(game_state).as_list()

        if len(current_food) < len(self.last_food):
            eaten = set(self.last_food) - set(current_food)
            if eaten:
                self.target = list(eaten)[0]
        self.last_food = current_food

        if self.target:
            if my_pos == self.target:
                self.target = None
            else:
                best = min(actions, key=lambda a: self.get_maze_distance(self.get_successor(game_state, a).get_agent_position(self.index), self.target))
                return best

        if current_food:
            best = min(actions, key=lambda a: min(self.get_maze_distance(self.get_successor(game_state, a).get_agent_position(self.index), f) for f in current_food))
            return best

        return random.choice(actions) if actions else Directions.STOP
