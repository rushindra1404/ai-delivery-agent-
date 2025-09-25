# delivery_agent.py
#
# This script implements an autonomous delivery agent that navigates a 2D grid
# environment. It includes implementations of uninformed (BFS, Uniform-Cost)
# and informed (A*) search algorithms, as well as a local search strategy
# for dynamic replanning.
#
# Required dependencies: None (uses standard Python libraries)
#
# To run:
#   python delivery_agent.py <map_file> <start_x> <start_y> <goal_x> <goal_y> <algorithm>
#
# Available algorithms:
#   - bfs
#   - ucs (uniform-cost search)
#   - a_star
#   - local_search (for dynamic replanning)
#
# Example (static map):
#   python delivery_agent.py map_small.txt 0 0 4 4 a_star
#
# Example (dynamic map, showing replanning):
#   python delivery_agent.py map_dynamic.txt 0 0 9 9 a_star --dynamic

import heapq
import collections
import random
import time
import sys

# --- Data Structures for Search Algorithms ---

class Node:
    """A node in the search tree. Stores state, parent, and cost information."""
    def __init__(self, position, parent=None, cost=0, heuristic=0):
        self.position = position
        self.parent = parent
        self.cost = cost
        self.heuristic = heuristic
        self.total_cost = self.cost + self.heuristic

    def __lt__(self, other):
        """Used for priority queue comparison in UCS and A*."""
        return self.total_cost < other.total_cost

class PriorityQueue:
    """A min-heap based priority queue for search algorithms."""
    def __init__(self):
        self.elements = []

    def empty(self):
        return len(self.elements) == 0

    def put(self, item, priority):
        heapq.heappush(self.elements, (priority, item))

    def get(self):
        return heapq.heappop(self.elements)[1]

# --- Environment and Agent Model ---

class GridEnvironment:
    """Represents the 2D grid city environment."""
    def __init__(self, filepath):
        self.grid = []
        self.width = 0
        self.height = 0
        self.moving_obstacles = {}  # {time: [(x, y), ...]}
        self.load_map(filepath)
        print(f"Loaded map: {self.width}x{self.height}")

    def load_map(self, filepath):
        """Parses the map file to build the grid and obstacle data."""
        try:
            with open(filepath, 'r') as f:
                lines = f.readlines()
            
            # Read dimensions
            dims = list(map(int, lines[0].strip().split()))
            self.width, self.height = dims[0], dims[1]
            lines = lines[1:]

            # Read grid costs
            self.grid = [list(map(int, row.strip().split())) for row in lines[:self.height]]
            lines = lines[self.height:]

            # Read dynamic obstacles if present
            if lines and lines[0].strip() == "DYNAMIC_OBSTACLES":
                lines = lines[1:]
                for line in lines:
                    parts = line.strip().split()
                    obstacle_id = parts[0]
                    path = [tuple(map(int, parts[i:i+2])) for i in range(1, len(parts), 2)]
                    for t, pos in enumerate(path):
                        if t not in self.moving_obstacles:
                            self.moving_obstacles[t] = []
                        self.moving_obstacles[t].append(pos)
        except Exception as e:
            print(f"Error loading map file: {e}")
            sys.exit(1)

    def is_valid(self, pos):
        """Checks if a position is within the grid boundaries."""
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def get_cost(self, pos):
        """Returns the movement cost for a given cell."""
        x, y = pos
        if not self.is_valid(pos):
            return float('inf')
        return self.grid[y][x]

    def get_neighbors(self, pos):
        """Returns 4-connected neighbors of a position."""
        x, y = pos
        neighbors = []
        # Up, Down, Left, Right
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            new_pos = (x + dx, y + dy)
            if self.is_valid(new_pos):
                neighbors.append(new_pos)
        return neighbors

    def is_obstacle(self, pos, time_step=None):
        """Checks if a position is a static or dynamic obstacle at a given time."""
        x, y = pos
        if self.grid[y][x] == -1: # -1 indicates a static obstacle
            return True
        if time_step is not None and time_step in self.moving_obstacles:
            if pos in self.moving_obstacles[time_step]:
                return True
        return False

# --- Search Algorithms ---

def reconstruct_path(current_node):
    """Reconstructs the path from a goal node back to the start node."""
    path = []
    current = current_node
    while current:
        path.append(current.position)
        current = current.parent
    return path[::-1] # Reverse the path

def bfs(env, start, goal):
    """Breadth-First Search (uninformed). Finds the shortest path in terms of steps."""
    print("Running Breadth-First Search...")
    start_time = time.time()
    queue = collections.deque([Node(start)])
    visited = {start}
    nodes_expanded = 0

    while queue:
        current_node = queue.popleft()
        nodes_expanded += 1
        current_pos = current_node.position

        if current_pos == goal:
            end_time = time.time()
            path = reconstruct_path(current_node)
            print(f"Path found in {len(path)-1} steps.")
            print(f"Total path cost: {current_node.cost}")
            print(f"Nodes expanded: {nodes_expanded}")
            print(f"Time taken: {end_time - start_time:.4f} seconds")
            return path

        for next_pos in env.get_neighbors(current_pos):
            if next_pos not in visited and not env.is_obstacle(next_pos):
                visited.add(next_pos)
                new_cost = current_node.cost + env.get_cost(next_pos)
                queue.append(Node(next_pos, current_node, new_cost))
    
    end_time = time.time()
    print(f"No path found. Time taken: {end_time - start_time:.4f} seconds")
    return None

def uniform_cost_search(env, start, goal):
    """Uniform-Cost Search (uninformed). Finds the cheapest path."""
    print("Running Uniform-Cost Search...")
    start_time = time.time()
    frontier = PriorityQueue()
    frontier.put(Node(start), 0)
    cost_so_far = {start: 0}
    nodes_expanded = 0

    while not frontier.empty():
        current_node = frontier.get()
        nodes_expanded += 1
        current_pos = current_node.position

        if current_pos == goal:
            end_time = time.time()
            path = reconstruct_path(current_node)
            print(f"Path found in {len(path)-1} steps.")
            print(f"Total path cost: {current_node.cost}")
            print(f"Nodes expanded: {nodes_expanded}")
            print(f"Time taken: {end_time - start_time:.4f} seconds")
            return path

        for next_pos in env.get_neighbors(current_pos):
            new_cost = cost_so_far[current_pos] + env.get_cost(next_pos)
            if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                cost_so_far[next_pos] = new_cost
                frontier.put(Node(next_pos, current_node, new_cost), new_cost)
    
    end_time = time.time()
    print(f"No path found. Time taken: {end_time - start_time:.4f} seconds")
    return None

def manhattan_distance(pos1, pos2):
    """Heuristic function: Manhattan distance. Admissible for this problem."""
    x1, y1 = pos1
    x2, y2 = pos2
    return abs(x1 - x2) + abs(y1 - y2)

def a_star(env, start, goal, time_step=0):
    """A* Search (informed). Finds the cheapest path using a heuristic."""
    print("Running A* Search...")
    start_time = time.time()
    frontier = PriorityQueue()
    start_node = Node(start, cost=0, heuristic=manhattan_distance(start, goal))
    frontier.put(start_node, start_node.total_cost)
    cost_so_far = {start: 0}
    nodes_expanded = 0
    
    path_found = False
    
    while not frontier.empty():
        current_node = frontier.get()
        nodes_expanded += 1
        current_pos = current_node.position

        if current_pos == goal:
            path_found = True
            end_time = time.time()
            path = reconstruct_path(current_node)
            print(f"Path found in {len(path)-1} steps.")
            print(f"Total path cost: {current_node.cost}")
            print(f"Nodes expanded: {nodes_expanded}")
            print(f"Time taken: {end_time - start_time:.4f} seconds")
            return path, nodes_expanded, current_node.cost

        for next_pos in env.get_neighbors(current_pos):
            # Account for future moving obstacles
            new_time = time_step + current_node.cost + env.get_cost(next_pos)
            if env.is_obstacle(next_pos, new_time):
                continue # Cannot move into an occupied cell

            new_cost = cost_so_far[current_pos] + env.get_cost(next_pos)
            if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                cost_so_far[next_pos] = new_cost
                heuristic = manhattan_distance(next_pos, goal)
                next_node = Node(next_pos, current_node, new_cost, heuristic)
                frontier.put(next_node, next_node.total_cost)

    if not path_found:
        end_time = time.time()
        print(f"No path found. Time taken: {end_time - start_time:.4f} seconds")
    return None, nodes_expanded, None

def hill_climbing_replanning(env, current_pos, goal):
    """
    A simple hill-climbing strategy for replanning.
    Finds a local optimum path by iteratively moving to the best neighbor.
    This is fast but can get stuck in local maxima.
    """
    print("Running Hill-Climbing Replanning...")
    path = [current_pos]
    path_cost = 0

    for _ in range(100): # Limit steps to prevent infinite loops
        if current_pos == goal:
            print(f"Replanning successful. Path cost: {path_cost}")
            return path, path_cost

        neighbors = env.get_neighbors(current_pos)
        
        # Filter out obstacles and find the best neighbor
        best_neighbor = None
        min_heuristic = float('inf')

        for neighbor in neighbors:
            if not env.is_obstacle(neighbor):
                h = manhattan_distance(neighbor, goal)
                if h < min_heuristic:
                    min_heuristic = h
                    best_neighbor = neighbor
        
        if best_neighbor:
            current_pos = best_neighbor
            path.append(current_pos)
            path_cost += env.get_cost(current_pos)
        else:
            print("Hill-climbing got stuck or no valid moves.")
            return None, None # Stuck
    
    print("Hill-climbing failed to find a path within step limit.")
    return None, None

def run_agent(env, start, goal, algorithm, dynamic=False):
    """Main loop to simulate the agent's movement and replanning."""
    if algorithm == "bfs":
        path = bfs(env, start, goal)
        return path
    elif algorithm == "ucs":
        path = uniform_cost_search(env, start, goal)
        return path
    elif algorithm == "a_star":
        path, _, _ = a_star(env, start, goal)
        if not dynamic:
            return path
    elif algorithm == "local_search" and not dynamic:
        path, _ = hill_climbing_replanning(env, start, goal)
        return path
    
    if dynamic:
        # Dynamic replanning proof-of-concept
        print("\n--- Starting Dynamic Simulation with Replanning ---")
        current_pos = start
        path_list = [start]
        time_step = 0
        
        while current_pos != goal:
            print(f"\nTime step {time_step}: Agent is at {current_pos}.")

            # Plan a new path
            print("Agent is planning...")
            path_plan, _, _ = a_star(env, current_pos, goal, time_step)
            
            if not path_plan:
                print("No path found to goal. Agent is stuck.")
                return None
            
            # Agent takes the first step of the planned path
            next_pos_planned = path_plan[1]
            next_pos_path = path_plan[1]
            
            # Check for sudden, unpredictable dynamic obstacle
            if random.random() < 0.2: # 20% chance of a random obstacle appearing
                potential_obstacle = random.choice(env.get_neighbors(current_pos))
                if env.is_valid(potential_obstacle) and not env.is_obstacle(potential_obstacle):
                    print(f"ALERT! Unpredictable obstacle appeared at {potential_obstacle}!")
                    # Use a local search to replan quickly
                    path_replan, _ = hill_climbing_replanning(env, current_pos, goal)
                    if path_replan:
                        print("Replanning with local search successful.")
                        next_pos_path = path_replan[1]
                    else:
                        print("Local search failed. Agent must wait or find another path.")
            
            # Move the agent
            if not env.is_obstacle(next_pos_path, time_step + 1):
                current_pos = next_pos_path
                path_list.append(current_pos)
                time_step += 1
                print(f"Agent moves to {current_pos}.")
            else:
                print(f"Agent must wait at {current_pos} as a planned path is blocked.")
                time_step += 1

        print("\n--- Simulation Complete ---")
        print(f"Agent reached goal at {current_pos} in {time_step} steps.")
        return path_list

# --- Command Line Interface ---

if __name__ == "__main__":
    if len(sys.argv) < 7:
        print("Usage: python delivery_agent.py <map_file> <start_x> <start_y> <goal_x> <goal_y> <algorithm> [--dynamic]")
        sys.exit(1)

    map_file = sys.argv[1]
    start = (int(sys.argv[2]), int(sys.argv[3]))
    goal = (int(sys.argv[4]), int(sys.argv[5]))
    algorithm = sys.argv[6]
    dynamic_mode = "--dynamic" in sys.argv

    if algorithm not in ["bfs", "ucs", "a_star", "local_search"]:
        print(f"Error: Unknown algorithm '{algorithm}'. Please choose from bfs, ucs, a_star, local_search.")
        sys.exit(1)

    env = GridEnvironment(map_file)
    run_agent(env, start, goal, algorithm, dynamic_mode)
