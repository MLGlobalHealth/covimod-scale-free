import os, gc, sys, psutil, logging
import random
from itertools import product
import sciris as sc
import numpy as np
import pandas as pd
import igraph as ig
import networkx as nx
import scipy.stats as stats
import covasim as cv
from covasim.interventions import process_days, find_day




def beta_neg_binomial_3_rng_vectorized_truncated(mu, sigma, gamma, size, seed, y_max):
    np.random.seed(seed)
    nu = gamma + np.sqrt(sigma / mu)
    r = (mu * nu) / sigma
    a = 1 + 1 / sigma
    b = 1 / nu

    if len(r) != len(a) or len(r) != len(b) or len(r) != size:
        raise ValueError("Length of r, a, b are not the same or not equal to size")

    valid_values = np.full(size, False)
    result = np.zeros(size, dtype=int)
    
    while not np.all(valid_values):
        p = stats.beta.rvs(a, b, size=size)
        new_samples = stats.nbinom.rvs(n=r, p=p, size=size)

        # Find samples that need to be regenerated
        valid_samples = new_samples <= y_max
        result[valid_samples & ~valid_values] = new_samples[valid_samples & ~valid_values]
        valid_values[valid_samples] = True

    return result


def sample_degree_seq(params, N, seed, y_max):
    while True:
        # Generate degree sequence on fixed parameters

        if len(params) == 3:
            mu, sigma, gamma = params
            degree_seq = beta_neg_binomial_3_rng_vectorized_truncated(
                np.repeat(mu, N), 
                np.repeat(sigma, N), 
                np.repeat(gamma, N), 
                size=N, 
                seed=seed, 
                y_max=y_max
            )
        elif len(params) == 1:
            mu = params[0]
            degree_seq = np.random.poisson(mu, size=N)
        else:
            raise ValueError("params must be a list or array of 1 or 3 elements")

        if sum(degree_seq) % 2 != 0:
            degree_seq[1] += 1
        
        # https://python.igraph.org/en/stable/api/index.html#is_graphical
        if ig.is_graphical(out_deg=degree_seq, in_deg=None, loops=False, multiple=False):
            break
        else:
            seed += 1  # Change seed and try again

    return degree_seq




def sample_graph_nhh(degree_seq, method="fast_heur_simple"):
    # https://python.igraph.org/en/latest/api/igraph.GraphBase.html#Degree_Sequence
    G = ig.Graph.Degree_Sequence(degree_seq, method=method)
    G.es["type"] = ["nhh"] * G.ecount() # set all edges to nhh

    # Consistency check
    if not np.all(G.degree() == degree_seq):
        raise ValueError(f"Inconsistent number of edges in G: expected {sum(degree_seq)}, got {G.ecount()}")
    if method == "fast_heur_simple" and not ig.GraphBase.is_simple(G):
        raise ValueError("Graph G is not simple")

    return G


def edges_to_df(G, attr=None, beta=1.0):
    """
    Convert the edges of a NetworkX graph G into a DataFrame with columns ['p1', 'p2', 'beta'],
    and set dtypes: p1/p2 as int32, beta as float32.
    """
    if isinstance(G, nx.Graph):
        if attr is not None:
            edges = [(G.nodes[u][attr], G.nodes[v][attr]) for u, v in G.edges()]
        else:
            edges = list(G.edges())
    elif isinstance(G, ig.Graph):
        if attr is not None:
            edges = [(G.vs[u][attr], G.vs[v][attr]) for u, v in G.get_edgelist()]
        else:
            edges = G.get_edgelist()
    else:
        raise TypeError("Input must be a NetworkX or igraph Graph object")
    edges_dict = {'p1': [], 'p2': []}
    for u, v in edges:
        edges_dict['p1'].append(u)
        edges_dict['p2'].append(v)
    df = pd.DataFrame(edges_dict)
    df['p1'] = df['p1'].astype('int32')
    df['p2'] = df['p2'].astype('int32')
    df['beta'] = np.float32(beta)
    return df


def make_contact_df(params, uids, seed, y_max):
    if isinstance(uids, int):
        N = uids
        degree_seq = sample_degree_seq(params=params, N=N, seed=seed, y_max=y_max)
        G = sample_graph_nhh(degree_seq, method="configuration").simplify(multiple=True, combine_edges='random')
        # G = G.to_networkx()
        c_df = edges_to_df(G)
    elif isinstance(uids, (list, np.ndarray)):
        N = len(uids)
        degree_seq = sample_degree_seq(params=params, N=N, seed=seed, y_max=y_max)
        G = sample_graph_nhh(degree_seq, method="configuration").simplify(multiple=True, combine_edges='random')
        G.vs['uid'] = uids  # Assign covasim uids to vertices
        # G = G.to_networkx()
        c_df = edges_to_df(G, attr='uid')
    else:
        raise ValueError("uids must be an integer or a list/array of integers")
    return c_df




def find_households(df: pd.DataFrame, people_uid: np.array) -> list[list[int]]:

    G = nx.from_pandas_edgelist(df, 'p1', 'p2')

    nodes_array = np.array(list(G.nodes()), dtype=int)
    uids = np.array(people_uid, dtype=int)
    missing = np.setdiff1d(uids, nodes_array, assume_unique=False)
    if not len(missing)+ len(nodes_array) == len(uids):
        raise ValueError("Node count mismatch after adding missing nodes.")
    if missing.size:
        G.add_nodes_from(missing)

    households = [list(component) for component in nx.connected_components(G)]
    if len(households) <= 2:
        raise ValueError("There are too few households to form any household bubble.")
    return households

def _postprocess_df(new_df, contact_df) -> pd.DataFrame:
    new_df = pd.DataFrame(new_df, columns=['p1','p2'])
    new_df['p1'] = new_df['p1'].astype('int32')
    new_df['p2'] = new_df['p2'].astype('int32')
    new_df['beta'] = np.float32(0.5) 
    out = pd.concat([contact_df, new_df], ignore_index=True)
    return out


# ———————————————— 1 + 1 ————————————————
def make_bubble_1_plus_1(contact_df: pd.DataFrame, seed: int, people_uid: np.array) -> pd.DataFrame:

    households = find_households(contact_df, people_uid)
    singles = [h[0] for h in households if len(h) == 1]

    rng = random.Random(seed)
    rng.shuffle(singles)

    # 两两成对，若为奇数则最后一个忽略
    pairs = [(singles[i], singles[i+1]) for i in range(0, len(singles)-1, 2)]
    new_df = pd.DataFrame(pairs, columns=['p1','p2'])
    return _postprocess_df(new_df, contact_df)

# ———————————————— 1 + n ————————————————
def make_bubble_1_plus_n(contact_df: pd.DataFrame, seed: int, people_uid: np.array) -> pd.DataFrame:

    households = find_households(contact_df, people_uid)
    singles = [h[0] for h in households if len(h) == 1]

    rng = random.Random(seed)
    all_edges = []
    for s in singles:
        target = rng.choice(households)
        all_edges.extend((s, member) for member in target if member != s)

    new_df = pd.DataFrame(all_edges, columns=['p1','p2'])
    return _postprocess_df(new_df, contact_df)


# ———————————————— 50% 2-bubble ————————————————
def make_bubble_half_2_bubble(contact_df: pd.DataFrame, seed: int, people_uid: np.array) -> pd.DataFrame:

    households = find_households(contact_df, people_uid)
    H = len(households)

    rng = random.Random(seed)
    idx = list(range(H))
    rng.shuffle(idx)


    participate = idx[: int(0.5 * H)]
    if len(participate) % 2 == 1:
        participate = participate[:-1] 

    all_edges = []
    for i in range(0, len(participate), 2):
        h1 = households[participate[i]]
        h2 = households[participate[i+1]]


        all_edges.extend(product(h1, h2))

    new_df = pd.DataFrame(all_edges, columns=['p1','p2'])
    return _postprocess_df(new_df, contact_df)






class target_removal(cv.Intervention):

    def __init__(self, day=None, target_percent='1%', variant=None, threshold=None, *args, **kwargs):
        super().__init__(**kwargs) # NB: This line must be included
        self.day = sc.dcp(day)
        self.target_percent = sc.dcp(target_percent)
        self.variant = sc.dcp(variant)
        self.threshold = sc.dcp(threshold)
        self.plot_days = []
        return

    def initialize(self, sim):
        super().initialize() # NB: This line must also be included
        self.day   = process_days(sim, self.day) # Convert string or dateobject dates into an integer number of days
        self.n_remove_nodes = int(sim.n * float(self.target_percent.strip('%')) / 100)
        return

    def apply(self, sim):
        # Start the intervention
        for ind in find_day(self.day, sim.t, interv=self, sim=sim):
            self.plot_days.append(sim.t)
            # Find the targeted nodes here
            df = sim.people.contacts['c'].to_df()
            degree = pd.concat([df['p1'], df['p2']]).value_counts() 
            degree = degree.sort_values(ascending=False)
            # uids = np.random.choice(degree.index, size=self.n_remove_nodes, replace=False)
            uids = degree.index[:self.n_remove_nodes]
            # uids = degree[degree >= 100].index.to_numpy() 

            # mask = df['p1'].isin(uids) | df['p2'].isin(uids)
            # if 'beta' not in df.columns:
            #     raise ValueError("DataFrame does not have a 'beta' column")
            # df.loc[mask, 'beta'] = 0
            # sim.people.contacts['c'] = sim.people.contacts['c'].from_df(df)
            sim.people.schedule_quarantine(uids, start_date=sim.t, period=1000)
        return






class change_contact(cv.Intervention):

    def __init__(self, day=None, contact_df=None, layer=None, variant=None, threshold=None, *args, **kwargs):
        if layer is None:
            raise ValueError("The 'layer' parameter is required.")
        super().__init__(**kwargs) # NB: This line must be included
        self.day = sc.dcp(day)
        self.contact_df = sc.dcp(contact_df)
        self.layer = sc.dcp(layer)
        self.variant = sc.dcp(variant)
        self.threshold = sc.dcp(threshold)
        self.plot_days = []
        return

    def initialize(self, sim):
        super().initialize() # NB: This line must also be included
        self.day   = process_days(sim, self.day) # Convert string or dateobject dates into an integer number of days
        return

    def apply(self, sim):
        for ind in find_day(self.day, sim.t, interv=self, sim=sim):
            self.plot_days.append(sim.t)
            # resample community
            sim.people.contacts[self.layer].from_df(self.contact_df)
        return




def if_threshold_prevalence(self, sim):
    match self.variant:
        case 'original':
            thresh = 0.05
        case 'omicron':
            thresh = 0.1
        case 'H3N2':
            thresh = 0.05
        case _:
            raise ValueError(f"Unknown variant: {sim['variant']}")
    if not hasattr(self, 't_on'):
        self.t_on = np.nan
    # Proportion of infections meets threshold, activate
    cum_infections = sim.people.n_infections.sum()
    if cum_infections > thresh * len(sim.people.uid):
        if np.isnan(self.t_on):
            self.t_on = sim.t
            # print(f"Threshold prevalence intervention activated at t={self.t_on}, infections={cum_infections}")
    return [self.t_on]



def if_threshold_death(self, sim):
    thresh = self.threshold
    if not hasattr(self, 't_on'):
        self.t_on = np.nan
    # No. of deaths meets threshold, activate
    cum_deaths = sim.people.dead.sum()
    if cum_deaths > thresh:
        if np.isnan(self.t_on):
            self.t_on = sim.t
            # print(f"Threshold death intervention activated at t={self.t_on}, deaths={cum_deaths}")
    return [self.t_on]






def calculate_threshold_emp(G):
    if isinstance(G, nx.Graph):
        degree_seq = np.array([d for n, d in G.degree()])
    elif isinstance(G, np.ndarray):
        degree_seq = G
    else:
        raise ValueError("Input must be a NetworkX graph or a degree sequence array.")
    dist = np.bincount(degree_seq)/len(degree_seq)
    k_avg = np.sum(dist * np.arange(len(dist)))
    k_sqr_avg = np.sum(dist * np.arange(len(dist))**2)
    lambda_c = k_avg / (k_sqr_avg - k_avg)
    return lambda_c


def get_degree_seq(sim):
    all_layers = ['h', 's', 'w', 'c']
    dfs = [sim.people.contacts[layer].to_df()[['p1', 'p2']] for layer in all_layers]
    all_edges = pd.concat(dfs, ignore_index=True)

    degree_counts = pd.concat([all_edges['p1'], all_edges['p2']]).value_counts().sort_index()
    # print(degree_counts.describe())
    return degree_counts.values





def get_attack_rate(sim, tau, gamma, rho, N):

    dfs = []
    for layer in sim.people.contacts.keys():
        df = sim.people.contacts[layer].to_df()
        df['layer'] = layer
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    degree_counts = pd.concat([df['p1'], df['p2']]).value_counts().sort_index()
    Pk = degree_counts.value_counts().sort_index() / degree_counts.size
    Pk_dict = Pk.to_dict()

    # G = sim.people.contacts.to_graph()
    # PkEoN = pd.Series(EoN.get_Pk(G)).sort_index()
    
    import EoN
    att_rate = EoN.Attack_rate_cts_time(Pk_dict, tau=tau, gamma=gamma, rho=rho)*N

    # EoN.Attack_rate_cts_time_from_graph(G, tau=sim['beta'], gamma=1/6.5, rho=0.0085)*N
    return att_rate



def solve_final_size(R0, x0=0.5):
    """
    solve x = 1 - exp(-R0 * x)。
    """
    from scipy.optimize import fsolve
    if R0 <= 1.0:
        return 0.0

    func = lambda x: x - 1 + np.exp(-R0 * x)

    x_sol, = fsolve(func, x0)
    return x_sol





