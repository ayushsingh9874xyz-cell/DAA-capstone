"""
Capstone Assignment: Mini-Courier Planner
Course: Design & Analysis of Algorithms (ETCCDA302)
Student: Aditya R Menon | Roll No: 2501630006 | B.Tech CSE (Robotics & AI)
"""

from dataclasses import dataclass
import heapq
import random
import time
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# PHASE 1: DATA STRUCTURES & GRAPH MODELING
# ==============================================================================


@dataclass(frozen=True)
class Parcel:
    """Represents a single courier package with delivery constraints."""

    parcel_id: str
    destination: int  # Node ID in the city graph
    weight: int  # Integer weight in kg (for 0/1 Knapsack DP)
    value: int  # Delivery revenue / priority score
    deadline_hrs: float  # Delivery deadline in hours (lower = more urgent)


class CityGraph:
    """Weighted undirected graph representing delivery hubs and road distances."""

    def __init__(self, node_names: Dict[int, str]):
        self.node_names: Dict[int, str] = node_names
        self.adj: Dict[int, List[Tuple[int, float]]] = {
            node_id: [] for node_id in node_names
        }

    def add_road(self, u: int, v: int, distance_km: float) -> None:
        """Adds a bidirectional road edge between node u and node v."""
        self.adj[u].append((v, distance_km))
        self.adj[v].append((u, distance_km))


# ==============================================================================
# PHASE 2: PACKAGE PRIORITIZATION (MERGE SORT) & BOX FILLING (0/1 KNAPSACK DP)
# ==============================================================================


def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """
    Sorts parcels in ascending order of deadline_hrs (tie-broken by higher value).
    Time Complexity: O(n log n) in best, average, and worst cases.
    Space Complexity: O(n) auxiliary space.
    """
    if len(parcels) <= 1:
        return parcels

    mid = len(parcels) // 2
    left_half = merge_sort_parcels(parcels[:mid])
    right_half = merge_sort_parcels(parcels[mid:])

    return _merge(left_half, right_half)


def _merge(left: List[Parcel], right: List[Parcel]) -> List[Parcel]:
    merged: List[Parcel] = []
    i = j = 0

    while i < len(left) and j < len(right):
        # Primary key: earlier deadline; Secondary key: higher value
        left_key = (left[i].deadline_hrs, -left[i].value)
        right_key = (right[j].deadline_hrs, -right[j].value)

        if left_key <= right_key:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def knapsack_01_dp(
    parcels: List[Parcel], capacity: int
) -> Tuple[int, List[Parcel], List[List[int]]]:
    """
    Solves the 0/1 Knapsack problem using Bottom-Up Dynamic Programming.
    Time Complexity: O(n * W), where n = number of parcels, W = vehicle capacity.
    Space Complexity: O(n * W) to store the full DP table for backtracking.
    """
    n = len(parcels)
    dp: List[List[int]] = [[0] * (capacity + 1) for _ in range(n + 1)]

    # Build DP table
    for i in range(1, n + 1):
        wt = parcels[i - 1].weight
        val = parcels[i - 1].value
        for w in range(capacity + 1):
            if wt <= w:
                dp[i][w] = max(dp[i - 1][w], val + dp[i - 1][w - wt])
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtrack to find selected parcels
    selected: List[Parcel] = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen = parcels[i - 1]
            selected.append(chosen)
            w -= chosen.weight

    selected.reverse()
    return dp[n][capacity], selected, dp


# ==============================================================================
# PHASE 3: SHORTEST PATHS (DIJKSTRA) & ROUTE APPROXIMATION (NEAREST-NEIGHBOR TSP)
# ==============================================================================


def dijkstra_shortest_paths(
    graph: CityGraph, source: int
) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    """
    Computes single-source shortest paths using Dijkstra's Algorithm with a min-heap.
    Time Complexity: O((V + E) log V)
    Space Complexity: O(V)
    """
    distances: Dict[int, float] = {
        node: float("inf") for node in graph.node_names
    }
    predecessors: Dict[int, Optional[int]] = {
        node: None for node in graph.node_names
    }
    distances[source] = 0.0

    min_heap: List[Tuple[float, int]] = [(0.0, source)]

    while min_heap:
        curr_dist, u = heapq.heappop(min_heap)

        if curr_dist > distances[u]:
            continue

        for v, weight in graph.adj[u]:
            new_dist = curr_dist + weight
            if new_dist < distances[v]:
                distances[v] = new_dist
                predecessors[v] = u
                heapq.heappush(min_heap, (new_dist, v))

    return distances, predecessors


def reconstruct_path(
    predecessors: Dict[int, Optional[int]], start: int, end: int
) -> List[int]:
    """Reconstructs the exact road node sequence between two stops."""
    path: List[int] = []
    curr: Optional[int] = end
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = predecessors[curr]
    path.reverse()
    return path if path and path[0] == start else []


def nearest_neighbor_tsp(
    stops: List[int],
    depot: int,
    dist_matrix: Dict[int, Dict[int, float]],
) -> Tuple[List[int], float]:
    """
    Approximates the Traveling Salesperson Problem (TSP) tour using Nearest-Neighbor.
    Time Complexity: O(k^2), where k = number of unique delivery stops.
    Space Complexity: O(k)
    """
    unvisited = set(stops)
    unvisited.discard(depot)

    tour: List[int] = [depot]
    current = depot
    total_distance = 0.0

    while unvisited:
        next_stop = min(unvisited, key=lambda node: dist_matrix[current][node])
        total_distance += dist_matrix[current][next_stop]
        tour.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    # Return to depot
    total_distance += dist_matrix[current][depot]
    tour.append(depot)
    return tour, total_distance


# ==============================================================================
# INTEGRATED PLANNER PIPELINE
# ==============================================================================


def run_courier_planner(
    graph: CityGraph,
    parcels: List[Parcel],
    capacity: int,
    depot: int = 0,
    verbose: bool = True,
) -> Dict[str, object]:
    """Executes all algorithmic stages and records step-by-step execution times."""
    timings: Dict[str, float] = {}

    # 1. Sorting Stage
    t0 = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels)
    timings["merge_sort_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. Dynamic Programming Knapsack Stage
    t1 = time.perf_counter()
    max_value, selected_parcels, dp_table = knapsack_01_dp(
        sorted_parcels, capacity
    )
    timings["knapsack_dp_ms"] = (time.perf_counter() - t1) * 1000.0

    # 3. Dijkstra Shortest Paths Stage (only for depot + active delivery stops)
    t2 = time.perf_counter()
    active_stops = sorted({depot} | {p.destination for p in selected_parcels})
    dist_matrix: Dict[int, Dict[int, float]] = {}
    pred_matrix: Dict[int, Dict[int, Optional[int]]] = {}

    for node in active_stops:
        dists, preds = dijkstra_shortest_paths(graph, node)
        dist_matrix[node] = dists
        pred_matrix[node] = preds
    timings["dijkstra_ms"] = (time.perf_counter() - t2) * 1000.0

    # 4. Nearest-Neighbor TSP Stage
    t3 = time.perf_counter()
    tour, total_distance = nearest_neighbor_tsp(
        active_stops, depot, dist_matrix
    )
    timings["tsp_nn_ms"] = (time.perf_counter() - t3) * 1000.0

    timings["total_ms"] = sum(timings.values())

    if verbose:
        _print_detailed_report(
            graph=graph,
            sorted_parcels=sorted_parcels,
            selected_parcels=selected_parcels,
            dp_table=dp_table,
            capacity=capacity,
            max_value=max_value,
            active_stops=active_stops,
            dist_matrix=dist_matrix,
            pred_matrix=pred_matrix,
            tour=tour,
            total_distance=total_distance,
            timings=timings,
        )

    return {
        "max_value": max_value,
        "selected_parcels": selected_parcels,
        "tour": tour,
        "total_distance": total_distance,
        "timings": timings,
    }


def _print_detailed_report(
    graph: CityGraph,
    sorted_parcels: List[Parcel],
    selected_parcels: List[Parcel],
    dp_table: List[List[int]],
    capacity: int,
    max_value: int,
    active_stops: List[int],
    dist_matrix: Dict[int, Dict[int, float]],
    pred_matrix: Dict[int, Dict[int, Optional[int]]],
    tour: List[int],
    total_distance: float,
    timings: Dict[str, float],
) -> None:
    print("=" * 74)
    print("MINI-COURIER PLANNER — ALGORITHMIC EXECUTION REPORT")
    print("=" * 74)

    print("\n[PHASE 2A] PRIORITIZED PARCELS (MERGE SORT BY DEADLINE & VALUE):")
    print(
        f"{'ID':<8} {'Destination':<18} {'Weight':<8} {'Value':<8} {'Deadline (h)':<12}"
    )
    print("-" * 60)
    for p in sorted_parcels:
        dest_name = f"{graph.node_names[p.destination]} ({p.destination})"
        print(
            f"{p.parcel_id:<8} {dest_name:<18} {p.weight:<8} {p.value:<8} {p.deadline_hrs:<12.1f}"
        )

    print("\n[PHASE 2B] 0/1 KNAPSACK DP TABLE (Rows: Items 0..N | Cols: Cap 0..W):")
    header = "Item\\Cap | " + " ".join(f"{w:>3}" for w in range(capacity + 1))
    print(header)
    print("-" * len(header))
    for i, row in enumerate(dp_table):
        label = "0 (None)" if i == 0 else sorted_parcels[i - 1].parcel_id
        print(f"{label:<8} | " + " ".join(f"{val:>3}" for val in row))

    total_wt = sum(p.weight for p in selected_parcels)
    print("\n[PHASE 2C] OPTIMIZED PACKING PLAN:")
    print(f"Selected Parcels : {[p.parcel_id for p in selected_parcels]}")
    print(
        f"Total Weight     : {total_wt} / {capacity} kg ({(total_wt / capacity) * 100:.1f}% utilized)"
    )
    print(f"Total Value      : {max_value} units")

    print("\n[PHASE 3A] DIJKSTRA ALL-PAIRS SHORTEST DISTANCES (ACTIVE STOPS):")
    stop_hdr = "From\\To  | " + " ".join(f"{s:>6}" for s in active_stops)
    print(stop_hdr)
    print("-" * len(stop_hdr))
    for u in active_stops:
        row_str = " ".join(f"{dist_matrix[u][v]:>6.1f}" for v in active_stops)
        print(f"Node {u:<3} | {row_str}")

    print("\n[PHASE 3B] NEAREST-NEIGHBOR TSP DELIVERY SEQUENCE:")
    named_tour = " -> ".join(f"{graph.node_names[n]} ({n})" for n in tour)
    print(f"Stop Sequence    : {named_tour}")
    print(f"Total Route Dist : {total_distance:.2f} km")

    print("Road-Level Legs  :")
    for idx in range(len(tour) - 1):
        u, v = tour[idx], tour[idx + 1]
        sub_path = reconstruct_path(pred_matrix[u], u, v)
        sub_names = " -> ".join(graph.node_names[x] for x in sub_path)
        print(
            f"  Leg {idx + 1}: {graph.node_names[u]} to {graph.node_names[v]} "
            f"[{dist_matrix[u][v]:.1f} km] via ({sub_names})"
        )

    print("\n[RUNTIME METRICS] (ms):")
    for step, ms in timings.items():
        print(f"  {step:<18}: {ms:.4f} ms")


# ==============================================================================
# PHASE 4: SCALABILITY BENCHMARKING & PERFORMANCE VISUALIZATION
# ==============================================================================


def generate_synthetic_dataset(
    num_parcels: int, num_nodes: int, seed: int = 42
) -> Tuple[CityGraph, List[Parcel], int]:
    """Generates connected random graphs and parcel manifests for scaling tests."""
    rng = random.Random(seed)
    node_names = {0: "Depot"}
    for i in range(1, num_nodes):
        node_names[i] = f"Zone-{i}"

    graph = CityGraph(node_names)
    # Ensure connectivity via a spanning tree first
    for i in range(1, num_nodes):
        parent = rng.randint(0, i - 1)
        graph.add_road(parent, i, round(rng.uniform(2.0, 15.0), 1))

    # Add extra cross-roads
    extra_edges = num_nodes * 2
    for _ in range(extra_edges):
        u = rng.randint(0, num_nodes - 1)
        v = rng.randint(0, num_nodes - 1)
        if u != v:
            graph.add_road(u, v, round(rng.uniform(2.0, 20.0), 1))

    parcels = [
        Parcel(
            parcel_id=f"P{1000 + i}",
            destination=rng.randint(1, num_nodes - 1),
            weight=rng.randint(1, 10),
            value=rng.randint(20, 120),
            deadline_hrs=round(rng.uniform(1.0, 12.0), 1),
        )
        for i in range(num_parcels)
    ]
    vehicle_capacity = max(20, num_parcels // 2)
    return graph, parcels, vehicle_capacity


def run_scalability_benchmarks() -> None:
    """Evaluates runtime growth across small, medium, large, and XL datasets."""
    configs = [
        ("Small", 10, 6),
        ("Medium", 100, 25),
        ("Large", 500, 60),
        ("Extra-Large", 2000, 120),
    ]

    print("\n" + "=" * 74)
    print("PHASE 4: SCALABILITY & RUNTIME PERFORMANCE BENCHMARK")
    print("=" * 74)
    print(
        f"{'Dataset':<12} {'N':<6} {'V':<5} {'Cap':<6} {'Sort(ms)':<10} "
        f"{'DP(ms)':<10} {'Dijk(ms)':<10} {'TSP(ms)':<10} {'Total(ms)':<10}"
    )
    print("-" * 82)

    results = []
    for label, n_parcels, n_nodes in configs:
        g, p_list, cap = generate_synthetic_dataset(n_parcels, n_nodes)
        res = run_courier_planner(g, p_list, cap, depot=0, verbose=False)
        t = res["timings"]
        results.append((label, n_parcels, t))
        print(
            f"{label:<12} {n_parcels:<6} {n_nodes:<5} {cap:<6} "
            f"{t['merge_sort_ms']:<10.3f} {t['knapsack_dp_ms']:<10.3f} "
            f"{t['dijkstra_ms']:<10.3f} {t['tsp_nn_ms']:<10.3f} {t['total_ms']:<10.3f}"
        )

    print("\n[ASCII RUNTIME CHART — TOTAL EXECUTION TIME]:")
    max_total = max(r[2]["total_ms"] for r in results) or 1.0
    for label, n_parcels, t in results:
        bar_len = int((t["total_ms"] / max_total) * 40)
        bar = "#" * max(1, bar_len)
        print(
            f"{label:<12} (N={n_parcels:<4}) | {bar:<40} {t['total_ms']:.3f} ms"
        )

    # Optional: Save high-resolution PNG chart if matplotlib is installed
    try:
        import matplotlib.pyplot as plt

        labels = [f"{r[0]}\n(N={r[1]})" for r in results]
        sort_t = [r[2]["merge_sort_ms"] for r in results]
        dp_t = [r[2]["knapsack_dp_ms"] for r in results]
        dijk_t = [r[2]["dijkstra_ms"] for r in results]
        tsp_t = [r[2]["tsp_nn_ms"] for r in results]

        plt.figure(figsize=(9, 5))
        plt.plot(labels, sort_t, marker="o", label="Merge Sort O(n log n)")
        plt.plot(labels, dp_t, marker="s", label="0/1 Knapsack DP O(nW)")
        plt.plot(labels, dijk_t, marker="^", label="Dijkstra O((V+E) log V)")
        plt.plot(labels, tsp_t, marker="d", label="Nearest-Neighbor TSP O(k^2)")
        plt.title("Mini-Courier Planner: Algorithmic Runtime Comparison")
        plt.xlabel("Dataset Scale")
        plt.ylabel("Execution Time (ms)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig("runtime_comparison.png", dpi=150)
        print("\nSaved matplotlib chart to 'runtime_comparison.png'.")
    except ImportError:
        pass


# ==============================================================================
# MAIN EXECUTION (SAMPLE CASE + BENCHMARKS)
# ==============================================================================

if __name__ == "__main__":
    # Sample Gurugram Delivery Network
    locations = {
        0: "Depot",
        1: "Sector-14",
        2: "DLF-Phase3",
        3: "CyberHub",
        4: "Sohna-Road",
        5: "Golf-Course-Rd",
    }
    city = CityGraph(locations)
    roads = [
        (0, 1, 4.0),
        (0, 2, 8.0),
        (0, 4, 7.0),
        (1, 2, 3.0),
        (1, 3, 6.0),
        (2, 3, 2.0),
        (2, 5, 5.0),
        (3, 5, 4.0),
        (3, 4, 9.0),
        (4, 5, 6.0),
    ]
    for u, v, d in roads:
        city.add_road(u, v, d)

    sample_parcels = [
        Parcel("P101", destination=1, weight=4, value=50, deadline_hrs=2.0),
        Parcel("P102", destination=3, weight=6, value=80, deadline_hrs=1.0),
        Parcel("P103", destination=2, weight=3, value=45, deadline_hrs=4.0),
        Parcel("P104", destination=4, weight=5, value=70, deadline_hrs=3.0),
        Parcel("P105", destination=5, weight=7, value=90, deadline_hrs=5.0),
        Parcel("P106", destination=3, weight=2, value=35, deadline_hrs=2.0),
    ]

    run_courier_planner(city, sample_parcels, capacity=15, depot=0, verbose=True)
    run_scalability_benchmarks()