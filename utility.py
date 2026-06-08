import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
import plotly.express as px
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import AgglomerativeClustering
import hdbscan
from sklearn.metrics import mean_absolute_error, mean_squared_error

def build_jaccard_matrix(game_data: pd.DataFrame) -> pd.DataFrame:
    
    # ── Filter columns FIRST and cast to int8, then groupby ──────────────────
    deck_cols = [c for c in game_data.columns if c.startswith("deck_")]
    meta_cols = ["draft_id", "build_index"]

    df_slim = game_data[meta_cols + deck_cols].copy()
    df_slim[deck_cols] = df_slim[deck_cols].astype(np.int8)

    df_latest = (
        df_slim.sort_values("build_index")
               .groupby("draft_id", as_index=False)
               .last()
    )

    # ── Keep only draft_id + deck_ columns ───────────────────────────────────
    df_decks = df_latest[["draft_id"] + deck_cols].set_index("draft_id")

    # ── Build Jaccard co-occurrence matrix via sparse matrix ─────────────────
    X_sparse = csr_matrix(df_decks.values.astype(np.float32))

    intersection = (X_sparse.T @ X_sparse).toarray()

    card_counts = np.array(df_decks.values.sum(axis=0), dtype=np.float32).flatten()
    union = card_counts[:, None] + card_counts[None, :] - intersection

    jaccard = np.where(union == 0, 0, intersection / union)

    card_names = [c.replace("deck_", "") for c in deck_cols]
    jaccard_df = pd.DataFrame(jaccard, index=card_names, columns=card_names)

    # ── Drop basic lands ──────────────────────────────────────────────────────
    basic_lands = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
    jaccard_df = jaccard_df.drop(index=basic_lands, columns=basic_lands, errors="ignore")

    return jaccard_df


def get_decklist(game_data: pd.DataFrame, draft_id: str) -> pd.Series:
    """
    Returns the decklist from the latest build of a given draft session.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log with draft_id, build_index, and deck_ columns.
    draft_id : str
        The draft session ID to look up.

    Returns
    -------
    pd.Series
        Card name → quantity, excluding cards with 0 copies.
    """
    deck_cols = [c for c in game_data.columns if c.startswith("deck_")]

    latest = (
        game_data[game_data["draft_id"] == draft_id]
        .sort_values("build_index")
        .iloc[-1]
        [deck_cols]
    )

    decklist = latest.rename(index=lambda x: x.replace("deck_", ""))
    return decklist[decklist > 0]


def card_winrates(game_data: pd.DataFrame, cards: list) -> None:
    """
    Prints average winrates for decks playing each card individually
    and all cards together.
    
    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log.
    cards : list
        List of card names to analyze.
    """
    for card in cards:
        col = f"deck_{card}"
        mask = game_data[col] > 0
        wr = game_data.loc[mask, "won"].mean()
        n = mask.sum()
        print(f"{card}: {wr:.3f} ({n} games)")

    # All cards together
    combined_mask = pd.Series(True, index=game_data.index)
    for card in cards:
        combined_mask &= game_data[f"deck_{card}"] > 0
    wr = game_data.loc[combined_mask, "won"].mean()
    n = combined_mask.sum()
    print(f"\nAll together: {wr:.3f} ({n} games)")


def find_key_cards(
    n: int = 20,
    *,
    game_data: pd.DataFrame,
    jaccard_df: pd.DataFrame,
    card: str,
    min_games: int = 100
) -> pd.DataFrame:
    """
    Returns the top N Jaccard neighbors of a card, ordered by win rate delta
    relative to the target card's baseline win rate.

    Parameters
    ----------
    n : int
        Number of top Jaccard neighbors to consider.
    game_data : pd.DataFrame
        Raw 17lands game log.
    jaccard_df : pd.DataFrame
        540x540 Jaccard similarity matrix.
    card : str
        Target card to analyze.
    min_games : int
        Minimum number of games for a result to be included.

    Returns
    -------
    pd.DataFrame
        All n neighbors sorted by delta descending.
        Columns: card, jaccard, baseline_wr, combined_wr, delta, reverse_delta, n_games.
    """
    # ── Baseline winrate of target card ──────────────────────────────────────
    target_col = f"deck_{card}"
    target_mask = game_data[target_col] > 0
    baseline_wr = game_data.loc[target_mask, "won"].mean()

    # ── Top N Jaccard neighbors ───────────────────────────────────────────────
    top_n = (
        jaccard_df[card]
        .sort_values(ascending=False)
        .iloc[1:n+1]
    )

    # ── Compute combined winrate for each neighbor ────────────────────────────
    results = []
    for neighbor, jaccard_score in top_n.items():
        neighbor_col = f"deck_{neighbor}"
        combined_mask = target_mask & (game_data[neighbor_col] > 0)
        n_games = combined_mask.sum()

        if n_games < min_games:
            continue

        combined_wr = game_data.loc[combined_mask, "won"].mean()
        delta = (combined_wr - baseline_wr) * 100

        # ── Reverse delta: how much card A improves neighbor i ────────────────
        neighbor_mask        = game_data[neighbor_col] > 0
        neighbor_baseline_wr = game_data.loc[neighbor_mask, "won"].mean()
        reverse_delta        = (combined_wr - neighbor_baseline_wr) * 100

        results.append({
            "card":          neighbor,
            "jaccard":       round(jaccard_score, 4),
            "baseline_wr":   round(baseline_wr, 3),
            "combined_wr":   round(combined_wr, 3),
            "delta":         round(delta, 3),
            "reverse_delta": round(reverse_delta, 3),
            "n_games":       n_games
        })

    return (
        pd.DataFrame(results)
        .sort_values("delta", ascending=False)
        .reset_index(drop=True)
    )


def compute_synergy_scores(
    game_data: pd.DataFrame,
    jaccard_df: pd.DataFrame,
    n: int = 20,
    min_games: int = 20
) -> pd.DataFrame:
    """
    Computes Jaccard-weighted synergy score and volatility for every card
    in the cube based on reversed win rate deltas.

    For each card A and its top N Jaccard neighbors, we measure how much
    card A improves or hurts each neighbor's win rate (reversed delta),
    then aggregate via Jaccard-weighted mean and weighted standard deviation.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log.
    jaccard_df : pd.DataFrame
        540x540 Jaccard similarity matrix.
    n : int
        Number of top Jaccard neighbors to consider per card.
    min_games : int
        Minimum combined games for a pairing to be included.

    Returns
    -------
    pd.DataFrame
        Columns: card, baseline_wr, synergy, volatility, n_pairs
        Sorted by synergy descending.
    """
    # ── Precompute baseline winrates for all cards ────────────────────────────
    baseline_wrs = {}
    for card in jaccard_df.index:
        col = f"deck_{card}"
        if col not in game_data.columns:
            continue
        mask = game_data[col] > 0
        if mask.sum() >= min_games:
            baseline_wrs[card] = game_data.loc[mask, "won"].mean()

    results = []

    for card_a in jaccard_df.index:
        if card_a not in baseline_wrs:
            continue

        # ── Top N Jaccard neighbors of card A ─────────────────────────────────
        top_n = (
            jaccard_df[card_a]
            .sort_values(ascending=False)
            .iloc[1:n+1]
        )

        weighted_deltas = []

        for neighbor, jaccard_score in top_n.items():
            if neighbor not in baseline_wrs:
                continue

            neighbor_col = f"deck_{neighbor}"
            card_a_col   = f"deck_{card_a}"

            neighbor_mask  = game_data[neighbor_col] > 0
            combined_mask  = neighbor_mask & (game_data[card_a_col] > 0)

            if combined_mask.sum() < min_games:
                continue

            neighbor_baseline = baseline_wrs[neighbor]
            combined_wr       = game_data.loc[combined_mask, "won"].mean()
            reversed_delta    = (combined_wr - neighbor_baseline) * 100

            weighted_deltas.append((jaccard_score, reversed_delta))

        if len(weighted_deltas) < 2:
            continue

        jaccard_weights = np.array([wd[0] for wd in weighted_deltas])
        deltas          = np.array([wd[1] for wd in weighted_deltas])
        total_weight    = jaccard_weights.sum()

        # ── Weighted mean (synergy) ───────────────────────────────────────────
        synergy = np.dot(jaccard_weights, deltas) / total_weight

        # ── Weighted standard deviation (volatility) ──────────────────────────
        variance   = np.dot(jaccard_weights, (deltas - synergy) ** 2) / total_weight
        volatility = np.sqrt(variance)

        results.append({
            "card":        card_a,
            "baseline_wr": round(baseline_wrs[card_a] * 100, 2),
            "synergy":     round(synergy, 3),
            "volatility":  round(volatility, 3),
            "n_pairs":     len(weighted_deltas)
        })

    return (
        pd.DataFrame(results)
        .sort_values("synergy", ascending=False)
        .reset_index(drop=True)
    )


def card_profile(synergy_scores: pd.DataFrame, card: str) -> pd.Series:
    row = synergy_scores[synergy_scores["card"] == card].iloc[0]
    synergy_pct    = (synergy_scores["synergy"]    < row["synergy"]).mean() * 100
    volatility_pct = (synergy_scores["volatility"] < row["volatility"]).mean() * 100
    return pd.Series({
        "synergy":         round(row["synergy"], 3),
        "synergy_pct":     round(synergy_pct, 1),
        "volatility":      round(row["volatility"], 3),
        "volatility_pct":  round(volatility_pct, 1)
    })


def plot_synergy_volatility(synergy_scores: pd.DataFrame) -> None:
    """
    Interactive scatterplot of synergy vs volatility for all cards.
    Hover over points to see card name and stats.

    Parameters
    ----------
    synergy_scores : pd.DataFrame
        Output of compute_synergy_scores.
    """
    fig = px.scatter(
        synergy_scores,
        x="synergy",
        y="volatility",
        hover_name="card",
        hover_data={
            "synergy":     ":.3f",
            "volatility":  ":.3f",
            "baseline_wr": ":.2f",
            "n_pairs":     True
        },
        title="Card Synergy vs Volatility",
        labels={
            "synergy":    "Synergy Score (% win rate impact on neighbors)",
            "volatility": "Volatility (weighted std dev)"
        },
        opacity=0.6,
        width=1000,
        height=700
    )

    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_hline(y=synergy_scores["volatility"].mean(), 
                  line_dash="dash", line_color="gray", opacity=0.5)

    fig.show()


def plot_synergy_errorbar(
    synergy_scores: pd.DataFrame,
    order_by: str = "mid"
) -> None:
    """
    Plots all cards on a single axis with volatility as error bars,
    representing each card's ceiling, floor, and synergy score.

    Parameters
    ----------
    synergy_scores : pd.DataFrame
        Output of compute_synergy_scores.
    order_by : str
        "ceiling" — sort by synergy + volatility
        "floor"   — sort by synergy - volatility
        "mid"     — sort by synergy score
    """
    df = synergy_scores.copy()
    df["ceiling"] = df["synergy"] + df["volatility"]
    df["floor"]   = df["synergy"] - df["volatility"]

    sort_col = {"ceiling": "ceiling", "floor": "floor", "mid": "synergy"}[order_by]
    df = df.sort_values(sort_col, ascending=True).reset_index(drop=True)

    fig = px.scatter(
        df,
        x=df.index,
        y="synergy",
        error_y="volatility",
        error_y_minus="volatility",
        hover_name="card",
        hover_data={
            "synergy":  ":.3f",
            "ceiling":  ":.3f",
            "floor":    ":.3f",
            "volatility": ":.3f"
        },
        title=f"Card Synergy with Volatility Range (ordered by {order_by})",
        labels={
            "x":       "Cards",
            "synergy": "Synergy Score"
        },
        opacity=0.6,
        width=1400,
        height=600
    )

    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_xaxes(showticklabels=False)

    fig.show()
def build_deck_matrix(game_data: pd.DataFrame) -> pd.DataFrame:
    basic_lands = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
    
    deck_cols = [
        c for c in game_data.columns
        if c.startswith("deck_") and c.replace("deck_", "") #not in basic_lands
    ]
    
    idx = game_data.groupby("draft_id", sort=False)["build_index"].idxmax()
    
    decks = (
        game_data.loc[idx, ["draft_id"] + deck_cols]
        .set_index("draft_id")
        .rename(columns=lambda c: c.replace("deck_", ""))
        .gt(0)
        .astype(np.uint8)
    )
    
    return decks
def cluster_decks_sample(
    game_data: pd.DataFrame,
    n_clusters: int = 12,
    sample_size: int = 10000,
    random_state: int = 42
) -> tuple[pd.Series, np.ndarray]:
    """
    Clusters a sample of decks via IDF weighting + agglomerative clustering
    with cosine metric. Returns cluster labels for the sample only.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log.
    n_clusters : int
        Number of clusters for agglomerative clustering.
    sample_size : int
        Number of decks to sample for clustering.
    random_state : int
        Random seed for sampling reproducibility.

    Returns
    -------
    labels : pd.Series
        Cluster labels indexed by draft_id for the sampled decks.
    centroids : np.ndarray
        Mean IDF-weighted vector per cluster, shape (n_clusters, n_cards).
        For future nearest-centroid assignment of remaining decks.
    """
    # ── Build deck matrix (basics included) ───────────────────────────────────
    decks = build_deck_matrix(game_data)

    # ── IDF weighting ─────────────────────────────────────────────────────────
    idf = TfidfTransformer(norm=None, smooth_idf=True, sublinear_tf=False)
    X_idf = idf.fit_transform(decks.values).toarray()

    # ── Sample 10k decks ──────────────────────────────────────────────────────
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(len(decks), size=sample_size, replace=False)
    X_sample = X_idf[sample_idx]
    sample_draft_ids = decks.index[sample_idx]

    # ── Agglomerative clustering with cosine metric ───────────────────────────
    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average"
    )
    labels = clusterer.fit_predict(X_sample)

    # ── Centroids for future assignment ───────────────────────────────────────
    centroids = np.array([
        X_sample[labels == k].mean(axis=0)
        for k in range(n_clusters)
    ])

    # ── Summary ───────────────────────────────────────────────────────────────
    result = pd.Series(labels, index=sample_draft_ids, name="cluster")
    sizes = result.value_counts().sort_index()
    print(f"Cluster sizes:\n{sizes.to_string()}")

    return result, centroids
def sample_cluster_decks(
    labels: pd.Series,
    game_data: pd.DataFrame,
    cluster: int,
    n: int = 5
) -> None:
    """
    Prints n sample decklists from a given cluster.

    Parameters
    ----------
    labels : pd.Series
        Cluster labels indexed by draft_id, output of cluster_decks_sample.
    game_data : pd.DataFrame
        Raw 17lands game log.
    cluster : int
        Cluster label to sample from.
    n : int
        Number of decklists to print.
    """
    draft_ids = labels[labels == cluster].index.tolist()
    sample_ids = np.random.default_rng(42).choice(draft_ids, size=min(n, len(draft_ids)), replace=False)
    
    for draft_id in sample_ids:
        print(f"\n── Draft ID: {draft_id} ──")
        print(get_decklist(game_data, draft_id).to_string())
        print()
def cluster_top_cards(
    labels: pd.Series,
    game_data: pd.DataFrame,
    n: int = 20
) -> pd.DataFrame:
    """
    Returns the top N most common cards per cluster by mean appearance rate.

    Parameters
    ----------
    labels : pd.Series
        Cluster labels indexed by draft_id.
    game_data : pd.DataFrame
        Raw 17lands game log.
    n : int
        Number of top cards to return per cluster.

    Returns
    -------
    pd.DataFrame
        Columns: cluster, card, mean_copies
        Sorted by cluster then mean_copies descending.
    """
    basic_lands = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
    deck_cols = [
        c for c in game_data.columns
        if c.startswith("deck_") and c.replace("deck_", "") not in basic_lands
    ]

    # ── Get latest build per draft_id ─────────────────────────────────────────
    idx = game_data.groupby("draft_id", sort=False)["build_index"].idxmax()
    decks = (
        game_data.loc[idx, ["draft_id"] + deck_cols]
        .set_index("draft_id")
        .rename(columns=lambda c: c.replace("deck_", ""))
    )

    # ── Align to labels index ─────────────────────────────────────────────────
    decks = decks.loc[labels.index]

    results = []
    for cluster_id in sorted(labels.unique()):
        cluster_decks = decks[labels == cluster_id]
        top = (
            cluster_decks.mean(axis=0)
            .sort_values(ascending=False)
            .head(n)
        )
        for card, mean_copies in top.items():
            results.append({
                "cluster":     cluster_id,
                "card":        card,
                "mean_copies": round(mean_copies, 3)
            })

    return pd.DataFrame(results)
def compute_cluster_winrates(
    labels: pd.Series,
    game_data: pd.DataFrame,
) -> pd.Series:
    """Compute once, reuse across all card_winrate_by_cluster calls."""
    return (
        game_data[game_data["draft_id"].isin(labels.index)]
        .assign(cluster=lambda df: df["draft_id"].map(labels))
        .groupby("cluster")["won"]
        .mean()
        .round(3)
        .rename("cluster_wr")
    )

def card_winrate_by_cluster(
    labels: pd.Series,
    game_data: pd.DataFrame,
    card: str,
    cluster_winrates: pd.Series,
    cluster_names: dict = None,
) -> pd.DataFrame:

    col = f"deck_{card}"

    mask = game_data["draft_id"].isin(labels.index) & (game_data[col] > 0)
    df = game_data.loc[mask, ["draft_id", "won"]].assign(
        cluster=lambda df: df["draft_id"].map(labels)
    )

    results = (
        df.groupby("cluster")["won"]
        .agg(win_rate="mean", n_games="count")
        .round({"win_rate": 3})
        .reset_index()
        .sort_values("cluster")
        .merge(cluster_winrates, on="cluster")
    )

    results["improvement"] = (results["win_rate"] - results["cluster_wr"]).round(3) * 100

    if cluster_names is not None:
        results["cluster"] = results["cluster"].map(cluster_names).fillna(results["cluster"])

    overall_wr = game_data[game_data[col] > 0]["won"].mean()
    print(f"Overall win rate for {card}: {overall_wr:.3f}")

    return results
def cluster_top_cards_wide(
    labels: pd.Series,
    game_data: pd.DataFrame,
    n: int = 20
) -> pd.DataFrame:
    """
    Returns top N cards per cluster as a wide dataframe.

    Parameters
    ----------
    labels : pd.Series
        Cluster labels indexed by draft_id.
    game_data : pd.DataFrame
        Binary deck matrix indexed by draft_id.
    n : int
        Number of top cards to return per cluster.

    Returns
    -------
    pd.DataFrame
        Shape (n, n_clusters), columns are cluster labels,
        index is rank (1 to n), values are "card (mean_copies)".
    """
    basic_lands = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
    deck_cols = [
        c for c in game_data.columns
        if c.startswith("deck_") and c.replace("deck_", "") not in basic_lands
    ]

    idx = game_data.groupby("draft_id", sort=False)["build_index"].idxmax()
    decks = (
        game_data.loc[idx, ["draft_id"] + deck_cols]
        .set_index("draft_id")
        .rename(columns=lambda c: c.replace("deck_", ""))
        .loc[labels.index]
    )

    result = {}
    for cluster_id in sorted(labels.unique()):
        cluster_decks = decks[labels == cluster_id]
        top = (
            cluster_decks.mean(axis=0)
            .sort_values(ascending=False)
            .head(n)
        )
        result[cluster_id] = [f"{card} ({val:.2f})" for card, val in top.items()]

    return pd.DataFrame(result, index=range(1, n + 1)).T
def clean_labels(labels: pd.Series, min_size: int = 300) -> pd.Series:
    """
    Relabels small clusters as "other" to remove noise from downstream
    analysis and visualization.

    Parameters
    ----------
    labels : pd.Series
        Cluster labels indexed by draft_id.
    min_size : int
        Minimum number of decks for a cluster to be considered valid.

    Returns
    -------
    pd.Series
        Cleaned cluster labels with small clusters relabeled as "other".
    """
    counts = labels.value_counts()
    valid = counts[counts >= min_size].index

    cleaned = labels.copy()
    cleaned[~cleaned.isin(valid)] = -1  # or "other"

    print(cleaned.value_counts().to_string())
    return cleaned
def cluster_decks_kmeans(
    game_data: pd.DataFrame,
    n_clusters: int = 20,
    random_state: int = 42
) -> tuple[pd.Series, np.ndarray, TfidfTransformer]:
    """
    Clusters all decks via IDF weighting + KMeans clustering.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log.
    n_clusters : int
        Number of clusters for KMeans.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    labels : pd.Series
        Cluster labels indexed by draft_id.
    centroids : np.ndarray
        KMeans centroids, shape (n_clusters, n_cards).
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize

    # ── Build deck matrix ─────────────────────────────────────────────────────
    decks = build_deck_matrix(game_data)

    # ── IDF weighting ─────────────────────────────────────────────────────────
    idf = TfidfTransformer(norm=None, smooth_idf=True, sublinear_tf=False)
    X_idf = idf.fit_transform(decks.values).toarray()

    # ── L2 normalize for cosine-like geometry ─────────────────────────────────
    X_normed = normalize(X_idf, norm="l2")

    # ── KMeans ────────────────────────────────────────────────────────────────
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto"
    )
    labels_arr = kmeans.fit_predict(X_normed)

    # ── Package outputs ───────────────────────────────────────────────────────
    labels = pd.Series(labels_arr, index=decks.index, name="cluster")
    centroids = kmeans.cluster_centers_

    print(f"Cluster sizes:\n{labels.value_counts().sort_index().to_string()}")

    return labels, centroids, idf
def cluster_decks_hdbscan(
    game_data: pd.DataFrame,
    min_cluster_size: int = 200,
    min_samples: int = 15,
) -> pd.Series:
    """
    Clusters all decks via IDF weighting + HDBSCAN.
    L2 normalizes before clustering to approximate cosine distance.
    Naturally handles unequal cluster sizes and labels outliers as -1.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log.
    min_cluster_size : int
        Minimum number of decks to form a cluster.
    min_samples : int
        Higher = more conservative, more noise points.

    Returns
    -------
    pd.Series
        Cluster labels indexed by draft_id. -1 = noise/outlier.
    """
    from sklearn.preprocessing import normalize

    # ── Build deck matrix ─────────────────────────────────────────────────────
    decks = build_deck_matrix(game_data)

    # ── IDF weighting ─────────────────────────────────────────────────────────
    idf = TfidfTransformer(norm=None, smooth_idf=True, sublinear_tf=False)
    X_idf = idf.fit_transform(decks.values).toarray()

    # ── L2 normalize to approximate cosine distance ───────────────────────────
    X_normed = normalize(X_idf, norm="l2")

    # ── HDBSCAN ───────────────────────────────────────────────────────────────
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom"
    )
    labels_arr = clusterer.fit_predict(X_normed)

    # ── Package outputs ───────────────────────────────────────────────────────
    labels = pd.Series(labels_arr, index=decks.index, name="cluster")

    n_clusters = (labels >= 0).nunique()
    n_noise = (labels == -1).sum()
    print(f"Clusters found: {n_clusters}")
    print(f"Noise points: {n_noise} ({n_noise/len(labels):.1%})")
    print(f"\nCluster sizes:\n{labels.value_counts().sort_index().to_string()}")

    return labels
def remap_clusters(labels, remapping):
    """
    Parameters
    ----------
    labels : pd.Series
        Index = draft_id, values = cluster label. Output of clean_labels().
    remapping : dict
        e.g. {3: 'academy', 11: 'academy', 0: 'boros', 4: 'boros'}
    
    Returns
    -------
    pd.Series
        Copy of labels with remapping applied.
    """
    return labels.replace(remapping)
def cluster_win_stats(
    game_data: pd.DataFrame,
    cluster_names: dict,
) -> pd.DataFrame:
    """
    Returns win statistics for each cluster.

    Parameters
    ----------
    game_data : pd.DataFrame
        Raw 17lands game log with cluster and wins columns.
    cluster_names : dict
        Maps cluster integer labels to archetype name strings.

    Returns
    -------
    pd.DataFrame
        One row per cluster with columns:
        archetype, avg_wins, win_variance, pct_7wins, pct_failures
    """
    # ── One row per draft_id ──────────────────────────────────────────────────
    drafts = (
        game_data[["draft_id", "cluster", "wins"]]
        .drop_duplicates("draft_id")
        .dropna(subset=["cluster"])
    )

    results = []
    for cluster_id, group in drafts.groupby("cluster"):
        results.append({
            "archetype":    cluster_names.get(cluster_id, cluster_id),
            "avg_wins":     round(group["wins"].mean(), 3),
            "win_variance": round(group["wins"].var(), 3),
            "pct_7wins":    round((group["wins"] == 7).mean() * 100, 2),
            "pct_failures": round((group["wins"] <= 2).mean() * 100, 2),
        })

    return (
        pd.DataFrame(results)
        .sort_values("avg_wins", ascending=False)
        .reset_index(drop=True)
    )
def predict_baseline(deck_vector, card_means):
    """
    Predicts total wins for a deck using per-card mean wins.

    Parameters
    ----------
    deck_vector : pd.Series
        Binary vector with card names as index.
        Retrieve from deck_matrix with: deck_matrix.loc[draft_id]
    card_means : pd.Series
        Per-card mean wins computed from training data.
        Compute with: (X_train.T @ y_train) / X_train.sum(axis=0)

    Returns
    -------
    float
        Predicted wins.
    """
    deck_size = deck_vector.sum()
    if deck_size == 0:
        return card_means.mean()
    return (deck_vector @ card_means) / deck_size
def assign_cluster(full_deck_vector, centroids, idf, cluster_remap):
    """
    Assigns a deck vector to its nearest remapped cluster centroid.

    Parameters
    ----------
    full_deck_vector : pd.Series
        Raw binary deck vector with all 545 card columns (including basics).
        Retrieve from the original deck_matrix with: deck_matrix.loc[draft_id]
    centroids : np.ndarray
        Raw KMeans centroids, shape (n_clusters, n_cards).
    idf : TfidfTransformer
        Fitted IDF transformer from cluster_decks_kmeans.
    cluster_remap : dict
        Mapping from raw cluster index to collapsed cluster label.

    Returns
    -------
    int
        Remapped cluster label.
    """
    x = idf.transform(full_deck_vector.values.reshape(1, -1)).toarray()
    x = normalize(x, norm="l2")
    dists = np.linalg.norm(centroids - x, axis=1)
    raw_label = int(np.argmin(dists))
    return cluster_remap[raw_label]



def predict_cluster_conditioned(deck_vector, cluster_card_means, fallback_card_means):
    """
    Predicts total wins using cluster-conditioned per-card mean wins.

    Parameters
    ----------
    deck_vector : pd.Series
        Raw binary deck vector with card names as index.
    cluster_card_means : pd.Series
        Per-card mean wins for the assigned cluster (training data only).
    fallback_card_means : pd.Series
        Global per-card mean wins, used if a card has no cluster-level data.

    Returns
    -------
    float
        Predicted wins.
    """
    deck_size = deck_vector.sum()
    if deck_size == 0:
        return fallback_card_means.mean()
    vals = []
    for card, played in deck_vector.items():
        if played == 1:
            if card in cluster_card_means and not np.isnan(cluster_card_means[card]):
                vals.append(cluster_card_means[card])
            else:
                vals.append(fallback_card_means.get(card, fallback_card_means.mean()))
    return np.mean(vals)
def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"{name}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print()

    return mae, rmse