from flask import Flask, request, jsonify
from flask_cors import CORS
from algorithms import Graph, PathfindingAlgorithm, DroneSimulation

app = Flask(__name__)
CORS(app)

# Global graph and simulation state
delivery_graph = None
simulation = None

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'service': 'Drone Delivery Scheduler API'})

@app.route('/api/graph/init', methods=['POST'])
def init_graph():
    """Initialize graph with nodes (delivery locations)"""
    global delivery_graph
    
    data = request.json
    delivery_graph = Graph()
    
    try:
        for location in data.get('locations', []):
            delivery_graph.add_node(
                location['id'],
                location['latitude'],
                location['longitude']
            )
        
        # Add edges between all pairs
        nodes = list(delivery_graph.nodes.keys())
        for i, from_node in enumerate(nodes):
            for to_node in nodes[i+1:]:
                delivery_graph.add_edge(from_node, to_node)
                delivery_graph.add_edge(to_node, from_node)
        
        return jsonify({
            'status': 'success',
            'message': f'Graph initialized with {len(nodes)} locations',
            'nodes': len(nodes)
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/pathfinding/dijkstra', methods=['POST'])
def dijkstra_route():
    """Find shortest path using Dijkstra's algorithm"""
    global delivery_graph
    
    if delivery_graph is None:
        return jsonify({'status': 'error', 'message': 'Graph not initialized'}), 400
    
    try:
        data = request.json
        start = data.get('start')
        end = data.get('end')
        
        path, distance = PathfindingAlgorithm.dijkstra(delivery_graph, start, end)
        
        return jsonify({
            'status': 'success',
            'algorithm': 'Dijkstra',
            'path': path,
            'distance': round(distance, 4)
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/pathfinding/astar', methods=['POST'])
def astar_route():
    """Find shortest path using A* algorithm"""
    global delivery_graph
    
    if delivery_graph is None:
        return jsonify({'status': 'error', 'message': 'Graph not initialized'}), 400
    
    try:
        data = request.json
        start = data.get('start')
        end = data.get('end')
        
        path, distance = PathfindingAlgorithm.a_star(delivery_graph, start, end)
        
        return jsonify({
            'status': 'success',
            'algorithm': 'A*',
            'path': path,
            'distance': round(distance, 4)
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/simulation/init', methods=['POST'])
def init_simulation():
    """Initialize drone simulation"""
    global simulation, delivery_graph
    
    if delivery_graph is None:
        return jsonify({'status': 'error', 'message': 'Graph not initialized'}), 400
    
    try:
        data = request.json
        num_drones = data.get('num_drones', 1)
        depot = data.get('depot', list(delivery_graph.nodes.keys())[0])
        
        simulation = DroneSimulation(num_drones, depot)
        
        return jsonify({
            'status': 'success',
            'message': f'Simulation initialized with {num_drones} drones',
            'depot': depot
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/simulation/run', methods=['POST'])
def run_simulation():
    """Run simulation with deliveries"""
    global simulation, delivery_graph
    
    if simulation is None or delivery_graph is None:
        return jsonify({'status': 'error', 'message': 'Simulation not initialized'}), 400
    
    try:
        data = request.json
        deliveries = data.get('deliveries', [])
        algorithm = data.get('algorithm', 'dijkstra')
        
        routes, distances = simulation.assign_deliveries(delivery_graph, deliveries, algorithm)
        stats = simulation.calculate_route_stats(delivery_graph)
        
        return jsonify({
            'status': 'success',
            'algorithm': algorithm,
            'routes': routes,
            'drone_distances': [round(d, 4) for d in distances],
            'stats': {
                'total_distance': round(stats['total_distance'], 4),
                'average_distance_per_drone': round(stats['average_distance_per_drone'], 4),
                'total_drones': stats['total_drones']
            }
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/simulation/stats', methods=['GET'])
def get_stats():
    """Get current simulation statistics"""
    global simulation
    
    if simulation is None:
        return jsonify({'status': 'error', 'message': 'No simulation running'}), 400
    
    stats = simulation.calculate_route_stats(None)
    return jsonify({'status': 'success', 'stats': stats})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
