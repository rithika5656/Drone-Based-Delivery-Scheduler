import heapq
import math
from typing import List, Tuple, Dict

class Graph:
    """Graph representation for delivery locations"""
    
    def __init__(self):
        self.nodes = {}
        self.edges = {}
    
    def add_node(self, node_id: str, lat: float, lon: float):
        """Add a delivery location (node)"""
        self.nodes[node_id] = (lat, lon)
        self.edges[node_id] = []
    
    def add_edge(self, from_node: str, to_node: str, weight: float = None):
        """Add route between locations"""
        if weight is None:
            # Calculate Euclidean distance between coordinates
            lat1, lon1 = self.nodes[from_node]
            lat2, lon2 = self.nodes[to_node]
            weight = math.sqrt((lat2 - lat1)**2 + (lon2 - lon1)**2)
        
        self.edges[from_node].append((to_node, weight))
    
    def heuristic(self, node1: str, node2: str) -> float:
        """Heuristic function for A* (Euclidean distance)"""
        lat1, lon1 = self.nodes[node1]
        lat2, lon2 = self.nodes[node2]
        return math.sqrt((lat2 - lat1)**2 + (lon2 - lon1)**2)


class PathfindingAlgorithm:
    """Base class for pathfinding algorithms"""
    
    @staticmethod
    def dijkstra(graph: Graph, start: str, end: str) -> Tuple[List[str], float]:
        """
        Dijkstra's algorithm for shortest path
        Returns: (path, distance)
        """
        distances = {node: float('inf') for node in graph.nodes}
        distances[start] = 0
        previous = {node: None for node in graph.nodes}
        unvisited = [(0, start)]
        
        while unvisited:
            current_distance, current_node = heapq.heappop(unvisited)
            
            if current_distance > distances[current_node]:
                continue
            
            if current_node == end:
                break
            
            for neighbor, weight in graph.edges[current_node]:
                distance = current_distance + weight
                
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    previous[neighbor] = current_node
                    heapq.heappush(unvisited, (distance, neighbor))
        
        # Reconstruct path
        path = []
        current = end
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()
        
        return path, distances[end]
    
    @staticmethod
    def a_star(graph: Graph, start: str, end: str) -> Tuple[List[str], float]:
        """
        A* algorithm for shortest path
        Returns: (path, distance)
        """
        open_set = [(0, start)]
        came_from = {}
        g_score = {node: float('inf') for node in graph.nodes}
        g_score[start] = 0
        f_score = {node: float('inf') for node in graph.nodes}
        f_score[start] = graph.heuristic(start, end)
        
        while open_set:
            current_f, current_node = heapq.heappop(open_set)
            
            if current_node == end:
                # Reconstruct path
                path = [current_node]
                while current_node in came_from:
                    current_node = came_from[current_node]
                    path.append(current_node)
                path.reverse()
                return path, g_score[end]
            
            for neighbor, weight in graph.edges[current_node]:
                tentative_g_score = g_score[current_node] + weight
                
                if tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current_node
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + graph.heuristic(neighbor, end)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return [], float('inf')


class DroneSimulation:
    """Simulate drone delivery routes"""
    
    def __init__(self, num_drones: int, depot: str):
        self.num_drones = num_drones
        self.depot = depot
        self.drone_routes = [[] for _ in range(num_drones)]
        self.total_distance = 0.0
    
    def assign_deliveries(self, graph: Graph, deliveries: List[str], algorithm: str = 'dijkstra'):
        """
        Assign deliveries to drones and compute routes
        Uses greedy assignment with nearest neighbor
        """
        algorithm_func = PathfindingAlgorithm.dijkstra if algorithm == 'dijkstra' else PathfindingAlgorithm.a_star
        
        drone_distances = [0.0] * self.num_drones
        
        for delivery in deliveries:
            # Assign to drone with shortest current route
            best_drone = min(range(self.num_drones), key=lambda i: drone_distances[i])
            
            # Calculate route from depot to delivery
            current_location = self.depot if not self.drone_routes[best_drone] else self.drone_routes[best_drone][-1]
            path, distance = algorithm_func(graph, current_location, delivery)
            
            self.drone_routes[best_drone].append(delivery)
            drone_distances[best_drone] += distance
        
        self.total_distance = sum(drone_distances)
        return self.drone_routes, drone_distances
    
    def calculate_route_stats(self, graph: Graph) -> Dict:
        """Calculate statistics for all drone routes"""
        stats = {
            'total_drones': self.num_drones,
            'total_distance': self.total_distance,
            'drone_routes': self.drone_routes,
            'average_distance_per_drone': self.total_distance / self.num_drones if self.num_drones > 0 else 0
        }
        return stats
