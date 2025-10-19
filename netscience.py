import networkx as nx # imports NetworkX for graph analysis
import matplotlib.pyplot as plt  # imports matplotlib for plotting graphs
import numpy as np  # imports numpy for math operations
from pathlib import Path # used for handling file paths


# ---------------------- Loading ----------------------
def load_netscience() -> nx.Graph:     #Load Datasets/netscience.gml and prepares the graph.

    gml_path = Path(__file__).parent / "Datasets" / "netscience.gml"  # sets path to the dataset
    if not gml_path.exists():   # checks if file exists
        raise FileNotFoundError(f"Couldn't find netscience.gml at: {gml_path}")   # shows an error if not found

    try:
        G = nx.read_gml(gml_path, label="label") # tries to read the file using the "label" field
    except Exception:
        G = nx.read_gml(gml_path)  # if that fails, reads the file normally

    if G.is_directed():    # checks if the graph is directed
        G = G.to_undirected()   # converts it to an undirected graph
    G.remove_edges_from(nx.selfloop_edges(G))  # removes self-loops (edges from a node to itself)
    return G     # returns the cleaned graph


# ---------------------- Helpers ----------------------
def giant_component(G: nx.Graph) -> nx.Graph:  #Finds and returns the largest connected component in the graph
    cc_nodes = max(nx.connected_components(G), key=len)  # finds the largest connected group of nodes
    return G.subgraph(cc_nodes).copy()  # creates a subgraph using those nodes


# ----------------------  Stats & centralities ----------------------
def core_report(G: nx.Graph):
    """Print answers for:
       - average degree
       - average path length (on GC)
       - diameter (on GC)
       - highest degree author
       - highest betweenness author
    """
    n = G.number_of_nodes()  # gets total number of nodes
    m = G.number_of_edges()   # gets total number of edges
    avg_degree = (2 * m) / n  # calculates average degree using formula (2 * edges / nodes)

    # work on the giant component for distances
    GC = giant_component(G)   # gets the largest connected component
    avg_path_len = nx.average_shortest_path_length(GC)  # calculates average shortest path length
    diam = nx.diameter(GC)   # calculates diameter (longest shortest path in GC)

    # centralities
    deg_dict = dict(G.degree())   # gets the degree (connections) of every node
    betw = nx.betweenness_centrality(G, normalized=True)  # calculates betweenness centrality for all nodes

    top_deg_node, top_deg_val = max(deg_dict.items(), key=lambda x: x[1])   # finds the node with highest degree
    top_betw_node, top_betw_val = max(betw.items(), key=lambda x: x[1])   # finds node with highest betweenness

    print(f"Nodes: {n}")  # prints number of nodes
    print(f"Edges: {m}")   # prints number of edges
    print(f"Average degree: {avg_degree:.3f}")   # prints average degree rounded to 3 decimals
    print(f"Average path length (giant component): {avg_path_len:.3f}")  # prints average path length
    print(f"Diameter (giant component): {diam}")  # prints the diameter
    print(f"Highest degree: {top_deg_node} (degree = {top_deg_val})")  # prints node with highest degree
    print(f"Highest betweenness: {top_betw_node} (betweenness = {top_betw_val:.6f})")  # prints node with highest betweenness

    return betw   # returns the betweenness dictionary for it to be later use


# ----------------------  Community algorithms ----------------------
def community_summary(G: nx.Graph):  #Runs multiple community detection algorithms and compares the results.

    results = {}  # creates a dictionary to store community counts

    # Greedy modularity communities
    try:
        from networkx.algorithms.community import greedy_modularity_communities  # its imports algorithm
        coms = list(greedy_modularity_communities(G))  # runs it on the graph
        results["greedy_modularity"] = len(coms)   # stores the number of communities found
    except Exception:
        results["greedy_modularity"] = None # makes it stores None if it fails

    # Label propagation (asynchronous)
    try:
        from networkx.algorithms.community import asyn_lpa_communities  # imports label propagation algorithm
        GC = giant_component(G)   # gets the giant component for better accuracy
        coms = list(asyn_lpa_communities(GC, seed=42))  # runs it on the giant component
        results["label_propagation"] = len(coms)   # stores number of communities found
    except Exception:
        results["label_propagation"] = None   # makes it stores None if it fails


    # print counts
    print("\nCommunity detection (number of communities):") # prints section header
    for k, v in results.items():  # loops through results
        print(f"  {k}: {v}")  # prints the method name and number of communities

    valid = {k: v for k, v in results.items() if isinstance(v, int)}  # this filters out None results
    if valid:                                                          # checks if any method worked
        fewest = min(valid, key=valid.get)                            # finds method with fewest communities
        most = max(valid, key=valid.get)                               # finds method with most communities
        print(f"Fewest communities: {fewest} ({valid[fewest]})")       # prints method with fewest
        print(f"Most communities: {most} ({valid[most]})")             # prints method with most
    else:
        print("No community method ran successfully.")                  # prints if all failed

    return results                                                       # returns results dictionary


# ---------------------- Betweenness distribution plot ----------------------
def plot_betweenness_scatter(betw: dict, out_png="netscience_betweenness_scatter.png"):
    """
    Create a scatter plot of betweenness values (sorted).
    Also show it on log–log axes to check for power-law behavior.
    """
    vals = np.array(sorted(betw.values(), reverse=True)) # sorts betweenness values from highest to lowest
    x = np.arange(1, len(vals) + 1)  # creates rank numbers (1 to n)

    # linear scale scatter
    plt.figure(figsize=(7, 5))  # sets figure size
    plt.scatter(x, vals, s=8, alpha=0.6)   # plots betweenness values
    plt.xlabel("Node rank (by betweenness)")   # x-axis label
    plt.ylabel("Betweenness")                  # y-axis label
    plt.title("Betweenness distribution (scatter)")   # chart title
    plt.tight_layout()                               # adjusts spacing
    plt.savefig(out_png, dpi=300)                # saves the figure as a PNG
    plt.show()                                          # displays the graph

    # log–log view (common for power-law check)
    plt.figure(figsize=(7, 5))                       # new graph
    plt.scatter(x, vals, s=8, alpha=0.6)              # plots same data
    plt.xscale("log")                                 # sets x-axis to log scale
    plt.yscale("log")                                 # sets y-axis to log scale
    plt.xlabel("Node rank (log)")                     # x-axis label for log
    plt.ylabel("Betweenness (log)")                    # y-axis label for log
    plt.title("Betweenness distribution (log–log)")     # chart title for log-log plot
    plt.tight_layout()                                  # it fixes layout
    plt.savefig("netscience_betweenness_loglog.png", dpi=300)   # saves log–log plot
    plt.show()                                                   # shows log–log plot

    xlog = np.log10(x[vals > 0])   # takes log10 of x (ignore zeros)
    ylog = np.log10(vals[vals > 0])  # takes log10 of betweenness
    if len(xlog) > 2:                 # checks that there are enough data points
        p = np.polyfit(xlog, ylog, 1)    # fits a straight line on log–log data
        yhat = np.polyval(p, xlog)             # predicts y-values using fitted line
        r2 = 1 - np.sum((ylog - yhat) ** 2) / np.sum((ylog - np.mean(ylog)) ** 2)  # calculates R² value
        print(f"Log–log linear fit: slope={p[0]:.3f}, R^2={r2:.3f}")   # prints slope and R² value


# ---------------------- Main ----------------------
def main():
    G = load_netscience()   # loads the netscience graph file

    betw = core_report(G)    # prints main stats and returns betweenness values

    community_summary(G)      # runs and prints community detection results

    plot_betweenness_scatter(betw)  # plots the betweenness distribution


if __name__ == "__main__":   # checks if this file is being run directly
    main()                    # runs the main function