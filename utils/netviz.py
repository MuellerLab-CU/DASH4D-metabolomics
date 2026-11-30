"""
netviz -- publication-style network figures from node/edge tables.

Built to work with any node/edge table rather than one specific dataset:
column names, colours, wording, sizing and legend content are all
parameters, and sizes default to values derived from the data.

Public API
----------
load_network        Build a ``networkx.Graph`` from node and edge tables.
layout_components   Component-aware node positioning.
plot_network        Draw the figure.

Quick start
-----------
>>> import netviz
>>> G = netviz.load_network("nodes.tsv", "edges.tsv",
...                         correlation_threshold=0.5)
>>> fig, (ax, ax_leg), pos = netviz.plot_network(
...     G, output_path="network.png")

Non-default column names and wording
------------------------------------
>>> G = netviz.load_network(
...     "nodes.csv", "edges.csv", sep=",",
...     node_id_col="feature_id", node_label_col="gene_symbol",
...     node_group_col="is_driver",
...     edge_source_col="from", edge_target_col="to",
...     edge_weight_col="rho")
>>> fig, axes, pos = netviz.plot_network(
...     G, group_title="Gene status",
...     group_labels=("Driver gene", "Other gene"),
...     weight_title="|rho|", direction_title="Direction")

Conventions used throughout
---------------------------
* "group" is the boolean node attribute marking core (hub) nodes. It drives
  the star marker and its legend entry; on its own (with no kME data) it
  also falls back to driving node fill colour, as a two-colour group.
* "kme" is the continuous node attribute (roughly 0-1) driving node fill
  colour on a gradient, when present. Takes priority over "group" for
  colour; "group" still drives the star marker either way.
* "weight" is the signed edge value; its magnitude drives edge width and its
  sign drives edge colour. When every edge shares one sign, the direction
  legend block is omitted and the weight-block title has any "|...|"
  absolute-value bars stripped automatically.
* Sizes passed as ``None`` are auto-derived from node count and figure area.
"""

from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap

# Sequential gradient for kME node colour: pale blue-grey (weak membership)
# to deep navy (strong membership). Registered once on import so it can be
# referenced by name ("netviz_kme") anywhere matplotlib accepts a colormap,
# including from outside this module.
_KME_CMAP = LinearSegmentedColormap.from_list(
    "netviz_kme", ["#EAF0F6", "#1F3A5F"])
try:
    mpl.colormaps.register(_KME_CMAP, name="netviz_kme")
except ValueError:
    pass  # already registered, e.g. on a module reload

#: Node identifier as it appears in the input tables.
NodeId = Hashable
#: Mapping of node id -> length-2 array of x/y coordinates.
PosDict = Dict[NodeId, np.ndarray]
#: A path to a delimited file, or an already-loaded DataFrame.
TableLike = Union[str, pd.DataFrame]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_network(
    nodes_path: TableLike,
    edges_path: TableLike,
    sep: str = "\t",
    correlation_threshold: Optional[float] = 0.5,
    node_id_col: str = "id",
    node_label_col: str = "metabolite_name",
    node_group_col: Optional[str] = "is_hub",
    node_kme_col: Optional[str] = "kme",
    edge_source_col: str = "source",
    edge_target_col: str = "target",
    edge_weight_col: str = "correlation",
    strip_label_pattern: Optional[str] = r"\*+$",
    drop_isolates: bool = True,
    extra_node_cols: Optional[Iterable[str]] = None,
) -> nx.Graph:
    """
    Build a graph from a node table and an edge table.

    Parameters
    ----------
    nodes_path : str or pandas.DataFrame
        Node table: a path to a delimited text file, or a DataFrame that is
        already loaded. One row per node.
    edges_path : str or pandas.DataFrame
        Edge table: a path to a delimited text file, or a DataFrame. One row
        per edge.
    sep : str, default "\\t"
        Field delimiter used when reading file paths. Ignored when a
        DataFrame is passed. Use "," for CSV.
    correlation_threshold : float or None, default 0.5
        Keep only edges whose absolute weight is at least this value. Pass 0
        or None to keep every edge. Filtering happens before isolate
        removal, so raising this can drop nodes entirely.
    node_id_col : str, default "id"
        Node table column holding unique node identifiers. These values are
        matched against ``edge_source_col`` and ``edge_target_col``.
    node_label_col : str, default "metabolite_name"
        Node table column holding the display text drawn next to each node.
        Stored as the ``label`` node attribute.
    node_group_col : str or None, default "is_hub"
        Node table column holding a boolean-like flag marking core (hub)
        metabolites. Accepts real booleans or strings such as
        "TRUE"/"true"/"yes"/"1". Core nodes are drawn with an additional
        star marker; this no longer drives node fill colour (see
        ``node_kme_col``). Pass None, or name a column that does not exist,
        to treat every node as non-core; the star and its legend entry are
        then omitted.
    node_kme_col : str or None, default "kme"
        Node table column holding the continuous eigengene-based
        connectivity (kME) value, expected on roughly a 0-1 scale. Drives
        node fill colour on a continuous gradient. Pass None, or name a
        column that does not exist, to fall back to the old two-colour
        ``node_group_col`` fill (core vs. non-core) instead of a gradient.
    edge_source_col : str, default "source"
        Edge table column holding the first endpoint of each edge.
    edge_target_col : str, default "target"
        Edge table column holding the second endpoint of each edge.
    edge_weight_col : str, default "correlation"
        Edge table column holding the signed edge weight. Magnitude drives
        edge width, sign drives edge colour. Stored as the ``weight`` edge
        attribute.
    strip_label_pattern : str or None, default r"\\*+$"
        Regular expression removed from the end of every label. The default
        trims trailing asterisks, a Metabolon annotation convention. Pass
        None to leave labels exactly as supplied.
    drop_isolates : bool, default True
        Remove nodes left with no edges once ``correlation_threshold`` has
        been applied. Set False to keep unconnected nodes visible.
    extra_node_cols : iterable of str, optional
        Additional node table columns to copy onto the graph as node
        attributes. Names absent from the table are skipped silently. Useful
        for carrying values you want to read back later, such as module
        membership scores.

    Returns
    -------
    networkx.Graph
        Undirected graph. Node attributes: ``label`` (str, cleaned display
        text), ``group`` (bool, core/hub flag) and ``kme`` (float, NaN if
        ``node_kme_col`` is None or the column is absent), plus one
        attribute per name in ``extra_node_cols``. Edge attribute:
        ``weight`` (float, signed). Self-loops and edges referencing
        unknown node ids are dropped.

    Raises
    ------
    KeyError
        If any named column is absent from its table. The message lists the
        columns that are actually available.

    Notes
    -----
    Node rows are added before edges, so an edge survives only when both of
    its endpoints appear in the node table.

    Examples
    --------
    >>> G = load_network("nodes.tsv", "edges.tsv", correlation_threshold=0.6)
    >>> G.nodes["X363"]["label"]
    'myo-inositol'
    """
    nodes_df = (nodes_path if isinstance(nodes_path, pd.DataFrame)
                else pd.read_csv(nodes_path, sep=sep))
    edges_df = (edges_path if isinstance(edges_path, pd.DataFrame)
                else pd.read_csv(edges_path, sep=sep))

    for col, argname in [(node_id_col, "node_id_col"),
                         (node_label_col, "node_label_col")]:
        if col not in nodes_df.columns:
            raise KeyError(
                f"{argname}='{col}' not in node table. Available: "
                f"{list(nodes_df.columns)}")
    for col, argname in [(edge_source_col, "edge_source_col"),
                         (edge_target_col, "edge_target_col"),
                         (edge_weight_col, "edge_weight_col")]:
        if col not in edges_df.columns:
            raise KeyError(
                f"{argname}='{col}' not in edge table. Available: "
                f"{list(edges_df.columns)}")

    edges_df = edges_df.copy()
    if correlation_threshold:
        edges_df = edges_df[
            edges_df[edge_weight_col].abs() >= correlation_threshold]

    labels = nodes_df[node_label_col].astype(str)
    if strip_label_pattern:
        labels = labels.str.replace(strip_label_pattern, "", regex=True)

    has_group = bool(node_group_col) and node_group_col in nodes_df.columns
    if has_group:
        grp = nodes_df[node_group_col]
        if grp.dtype == object:
            grp = grp.astype(str).str.strip().str.lower().isin(
                ["true", "t", "yes", "y", "1"])
        grp = grp.astype(bool)
    else:
        grp = pd.Series(False, index=nodes_df.index)

    has_kme = bool(node_kme_col) and node_kme_col in nodes_df.columns
    if has_kme:
        kme = pd.to_numeric(nodes_df[node_kme_col], errors="coerce").abs()
    else:
        kme = pd.Series(np.nan, index=nodes_df.index)

    G = nx.Graph()
    for i, row in nodes_df.iterrows():
        attrs: Dict[str, Any] = {"label": labels.loc[i],
                                 "group": bool(grp.loc[i]),
                                 "kme": float(kme.loc[i])}
        for c in (extra_node_cols or []):
            if c in nodes_df.columns:
                attrs[c] = row[c]
        G.add_node(row[node_id_col], **attrs)

    for _, row in edges_df.iterrows():
        s, t = row[edge_source_col], row[edge_target_col]
        if s in G and t in G and s != t:
            G.add_edge(s, t, weight=float(row[edge_weight_col]))

    if drop_isolates:
        G.remove_nodes_from(list(nx.isolates(G)))
    return G


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

def layout_components(
    G: nx.Graph,
    seed: int = 42,
    aspect: float = 1.5,
    layout_k: float = 2.2,
    component_spread: float = 0.75,
    pad_frac: float = 0.06,
) -> PosDict:
    """
    Position nodes with each connected component laid out separately.

    ``networkx.spring_layout`` treats a graph as one force system and has no
    notion of separate components, so it scatters them by whatever the
    simulation settles on: a 2-node pair can claim as much canvas as a
    30-node cluster. Here each component is laid out on its own, given an
    area that scales with its node count, and then packed into the panel.

    Parameters
    ----------
    G : networkx.Graph
        Graph to lay out. May contain any number of connected components.
        Empty and single-node graphs are handled as special cases.
    seed : int, default 42
        Random seed passed to ``spring_layout`` for every component. The
        same seed always reproduces the same arrangement; change it to
        reshuffle.
    aspect : float, default 1.5
        Width-to-height ratio of the target panel. Output x coordinates span
        ``[0, aspect]`` and y coordinates span ``[0, 1]``, so the
        arrangement fills a panel of this shape.
    layout_k : float, default 2.2
        Base spring constant. Divided by the square root of each component's
        node count before use, so small components do not sprawl relative to
        large ones. Larger values push nodes further apart within a
        component.
    component_spread : float, default 0.75
        Exponent controlling area allocation: a component's box side is
        ``n_nodes ** component_spread``. At 0.5 the box *area* is strictly
        proportional to node count, giving every node equal area. Values
        above 0.5 hand large components superlinear area so dense clusters
        spread out instead of staying knotted. Values below 0.5 favour the
        small components.
    pad_frac : float, default 0.06
        Fraction of each component's allocated box left empty as an inset
        margin, so neighbouring components do not visually merge.

    Returns
    -------
    dict
        Mapping of node id to a length-2 ``numpy.ndarray`` of x/y
        coordinates, with x spanning ``[0, aspect]`` and y spanning
        ``[0, 1]``. Pass this to ``plot_network(..., pos=...)`` to reuse the
        layout. An empty graph returns an empty dict.

    Notes
    -----
    Two packing strategies are used. When one component is at least twice
    the box side of every other, it gets a wide box and the rest are stacked
    in a narrow column beside it; generic shelf packing would put the small
    ones on the same shelf and waste the tall strip next to them. Otherwise
    components are shelf-packed left to right, wrapping when a row fills.

    Two-node components are compressed vertically rather than normalised to
    a full square, because two nodes define a line and stretching them
    corner to corner implies structure that is not there.

    Only the *ratio* of box sizes matters: the final renormalisation makes
    the result invariant to their absolute scale.
    """
    if G.number_of_nodes() == 0:
        return {}
    if G.number_of_nodes() == 1:
        return {list(G.nodes())[0]: np.array([aspect / 2.0, 0.5])}

    comps: List[set] = sorted(nx.connected_components(G), key=len, reverse=True)

    # each entry: [box_side, node_ids, local positions in the unit square]
    boxes: List[List[Any]] = []
    for c in comps:
        nodes_c = list(c)
        H = G.subgraph(c)
        if len(nodes_c) == 1:
            p = {nodes_c[0]: np.array([0.5, 0.5])}
        else:
            p = nx.spring_layout(
                H, k=layout_k / max(np.sqrt(len(nodes_c)), 1.0),
                iterations=400, seed=seed)
            P = np.array([p[n] for n in nodes_c], dtype=float)
            mn, mx = P.min(axis=0), P.max(axis=0)
            rng = np.where(mx - mn < 1e-9, 1.0, mx - mn)
            P = (P - mn) / rng
            if len(nodes_c) == 2:          # a pair is a line, not a square
                P = P * np.array([1.0, 0.35]) + np.array([0.0, 0.325])
            p = {n: P[i] for i, n in enumerate(nodes_c)}
        boxes.append([len(nodes_c) ** component_spread, nodes_c, p])

    # each entry: (box_x, box_y, box_w, box_h, node_ids, local positions)
    placements: List[Tuple[float, float, float, float, List[NodeId], dict]] = []
    giant_side, giant_nodes, giant_p = boxes[0]
    rest = boxes[1:]
    dominant = bool(rest) and giant_side >= 2.0 * max(b[0] for b in rest)

    if dominant:
        col_w = max(b[0] for b in rest)
        col_h = sum(b[0] for b in rest)
        giant_h = max(giant_side, col_h)
        # the 0.6 floor stops a tall column driving the giant's width to zero
        giant_w = giant_h * max(aspect - col_w / giant_h, 0.6)
        placements.append((0.0, 0.0, giant_w, giant_h, giant_nodes, giant_p))
        gap = (giant_h - col_h) / (len(rest) + 1) if giant_h > col_h else 0.0
        y = gap
        for side, nodes_c, p in rest:
            placements.append((giant_w, y, col_w, side, nodes_c, p))
            y += side + gap
    else:
        total_area = sum(b[0] ** 2 for b in boxes)
        target_w = np.sqrt(total_area * aspect) * 1.28
        x = y = shelf_h = 0.0
        for side, nodes_c, p in boxes:
            if x > 0 and x + side > target_w:
                x, y, shelf_h = 0.0, y + shelf_h, 0.0
            placements.append((x, y, side, side, nodes_c, p))
            x += side
            shelf_h = max(shelf_h, side)

    pos: PosDict = {}
    for bx, by, bw, bh, nodes_c, p in placements:
        iw, ih = bw * (1 - 2 * pad_frac), bh * (1 - 2 * pad_frac)
        for n in nodes_c:
            lx, ly = p[n]
            pos[n] = np.array([bx + bw * pad_frac + lx * iw,
                               by + bh * pad_frac + ly * ih])

    P = np.array([pos[n] for n in pos])
    mn, mx = P.min(axis=0), P.max(axis=0)
    rng = np.where(mx - mn < 1e-9, 1.0, mx - mn)
    P = (P - mn) / rng
    P[:, 0] *= aspect
    return {n: P[i] for i, n in enumerate(pos)}


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def plot_network(
    G: nx.Graph,
    output_path: Optional[str] = None,
    figsize: Tuple[float, float] = (6, 4),
    dpi: int = 300,
    seed: int = 42,
    # --- labelling ---
    label_mode: str = "all",
    label_fontsize: Optional[float] = None,
    label_gap: float = 4.0,
    max_label_chars: Optional[int] = None,
    # --- node styling ---
    node_size_scale: Optional[float] = None,
    node_size_base: float = 1.5,
    group_colors: Tuple[str, str] = ("#E64B35", "#4DBBD5"),
    node_edge_color: str = "black",
    node_edge_width: float = 0.3,
    kme_cmap: Union[str, "plt.matplotlib.colors.Colormap"] = "netviz_kme",
    kme_vmin: float = 0.0,
    kme_vmax: float = 1.0,
    kme_title: str = r"$\mathbf{k_{ME}}$",
    kme_ticks: Optional[Sequence[float]] = None,
    core_marker: str = "*",
    core_marker_size_scale: float = 2.6,
    core_marker_color: str = "white",
    core_marker_edge_color: str = "black",
    # --- edge styling ---
    edge_colors: Tuple[str, str] = ("#E64B35", "#4173B4"),
    edge_width_min: float = 0.45,
    edge_width_max: float = 2.4,
    edge_alpha: float = 0.55,
    # --- layout ---
    layout_k: float = 2.2,
    component_spread: float = 0.75,
    pos: Optional[PosDict] = None,
    repel_iterations: int = 1500,
    # --- legend ---
    show_legend: bool = True,
    group_title: str = "Metabolite status",
    group_labels: Tuple[str, str] = ("Core metabolite", "Non-core metabolite"),
    degree_title: str = "Degree",
    weight_title: str = "|correlation|",
    direction_title: str = "Correlation direction",
    direction_labels: Tuple[str, str] = ("Positive", "Negative"),
    degree_examples: Optional[Sequence[int]] = None,
    weight_examples: Optional[Sequence[float]] = None,
    degree_rows_per_col: int = 2,
    weight_rows_per_col: int = 2,
    legend_height_ratio: float = 0.20,
    title: Optional[str] = None,
    title_fontsize: Optional[float] = None,
) -> Tuple[Figure, Tuple[Axes, Optional[Axes]], PosDict]:
    """
    Draw a network with a grouped legend strip along the bottom.

    Node colour encodes the ``group`` attribute, node size encodes degree,
    edge colour encodes the sign of ``weight`` and edge width encodes its
    magnitude. Labels are repelled from one another and from every node
    marker, then joined to their node by a leader line.

    Parameters
    ----------
    G : networkx.Graph
        Graph to draw, as returned by :func:`load_network`. Expects the
        ``label`` and ``group`` node attributes and the ``weight`` edge
        attribute.
    output_path : str, optional
        If given, the figure is written to this path at ``dpi`` resolution
        and a confirmation line is printed. The figure object is returned
        either way, so you can save it yourself instead.
    figsize : tuple of float, default (6, 4)
        Figure size in inches as ``(width, height)``. With ``dpi`` this
        fixes the output pixel dimensions exactly.
    dpi : int, default 300
        Output resolution in dots per inch. Also used to convert node marker
        areas into pixel radii for label collision tests, so it must match
        the resolution the figure is saved at.
    seed : int, default 42
        Layout random seed. The same seed always reproduces the same node
        arrangement; change it to reshuffle. Ignored when ``pos`` is given.
    label_mode : {"all", "group", "none"}, default "all"
        Which nodes receive a text label. "all" labels every node, "group"
        labels only nodes whose ``group`` attribute is True, "none"
        suppresses labels entirely. Switch to "group" once the node count
        makes full labelling unreadable, roughly beyond 60-70 nodes.
    label_fontsize : float, optional
        Label size in points. None auto-scales from node count and figure
        area, clamped to 3-11 pt, so sparse networks get larger text than
        dense ones.
    label_gap : float, default 4.0
        Minimum clearance in pixels enforced between a label's bounding box
        and every node marker. Raise it if labels still crowd the nodes.
    max_label_chars : int, optional
        Truncate labels longer than this many characters, appending an
        ellipsis. None leaves labels at full length. Useful for dense
        networks with long feature names.
    node_size_scale : float, optional
        Multiplier converting degree into marker area, applied as
        ``node_size_scale * (node_size_base + degree)``. None auto-scales so
        total node area stays a sensible fraction of the panel whatever the
        node count.
    node_size_base : float, default 1.5
        Constant added to degree before scaling, so degree-zero and
        degree-one nodes stay visible rather than collapsing to a point.
    group_colors : tuple of str, default ("#E64B35", "#4DBBD5")
        Node fill colours as ``(group_true, group_false)``, used only as a
        fallback when no node carries a finite ``kme`` attribute. When kME
        data is present, ``kme_cmap`` drives fill colour instead and
        ``group`` drives the star marker only.
    node_edge_color : str, default "black"
        Outline colour for node markers.
    node_edge_width : float, default 0.3
        Outline width in points for node markers.
    kme_cmap : str or matplotlib.colors.Colormap, default "netviz_kme"
        Colormap driving node fill colour from the ``kme`` node attribute.
        The default is a light-to-navy sequential gradient (registered the
        first time this module is imported); pass any matplotlib colormap
        name or object to use a different one. Ignored when no node carries
        a finite ``kme`` value, in which case fill falls back to
        ``group_colors``.
    kme_vmin : float, default 0.0
        Data value mapped to the bottom of ``kme_cmap``.
    kme_vmax : float, default 1.0
        Data value mapped to the top of ``kme_cmap``. kME is expected on
        roughly a 0-1 scale, so the default matches it directly without
        rescaling to each graph's own observed range.
    kme_title : str, default r"$\\mathbf{k_{ME}}$" (bold, upright k with ME subscript)
        Heading above the kME gradient bar in the legend.
    kme_ticks : sequence of float, optional
        kME values marked with a tick and label under the gradient bar.
        None uses ``[kme_vmin, (kme_vmin + kme_vmax) / 2, kme_vmax]`` (e.g.
        0, 0.5, 1 at the defaults). Pass any values you want called out
        instead — for example ``[0, 0.7, 1]`` to mark a hub-membership
        threshold directly on the scale.
    core_marker : str, default "*"
        Matplotlib marker drawn on top of every core (``group`` True) node,
        in addition to its coloured circle, so hub status stays visible
        once colour is reassigned to kME.
    core_marker_size_scale : float, default 2.6
        Star marker area as a multiple of a degree-1 node's circle area at
        this graph's ``node_size_scale``, so the star scales sensibly
        alongside node size rather than needing its own tuning per figure.
    core_marker_color : str, default "white"
        Fill colour for the core-node star marker.
    core_marker_edge_color : str, default "black"
        Outline colour for the core-node star marker.
    edge_colors : tuple of str, default ("#E64B35", "#4173B4")
        Line colours as ``(positive_weight, negative_weight)``. Whichever
        sign is absent from the data is omitted from the legend.
    edge_width_min : float, default 0.45
        Line width in points given to the smallest absolute weight present.
    edge_width_max : float, default 2.4
        Line width in points given to the largest absolute weight present.
        Widths interpolate linearly between the bounds; when every weight is
        identical the midpoint is used throughout.
    edge_alpha : float, default 0.55
        Opacity of edge lines, 0 (invisible) to 1 (opaque). Lower values
        help when dense networks turn into a solid mat of lines.
    layout_k : float, default 2.2
        Spring constant forwarded to :func:`layout_components`. Larger
        values spread nodes further apart within each component. Ignored
        when ``pos`` is given.
    component_spread : float, default 0.75
        Area allocation exponent forwarded to :func:`layout_components`.
        Higher values give large clusters disproportionately more canvas.
        Ignored when ``pos`` is given.
    pos : dict, optional
        Precomputed node positions, as returned by this function or by
        :func:`layout_components`. Supplying it skips layout entirely, so
        you can reuse an arrangement you liked or keep several figures
        visually aligned. Overrides ``seed``, ``layout_k`` and
        ``component_spread``.
    repel_iterations : int, default 1500
        Maximum passes of the label repulsion solver. It exits early once no
        label moves, so this is an upper bound rather than a fixed cost.
        Raise it only if dense networks still show collisions.
    show_legend : bool, default True
        Draw the legend strip. When False no legend axes is created, the
        network uses the whole canvas, and the second element of the
        returned axes tuple is None.
    group_title : str, default "Metabolite status"
        Heading above the status block of the legend.
    group_labels : tuple of str, default ("Core metabolite", "Non-core metabolite")
        Legend wording as ``(group_true, group_false)``. When kME data is
        present, only ``group_labels[0]`` is used, next to the star marker
        (no swatch pair, since non-core simply means "no star"); the block
        is omitted if no node is core. Without kME data, this falls back to
        the original two-swatch behaviour, omitted when every node shares
        one group value.
    degree_title : str, default "Degree"
        Heading above the node-size block of the legend.
    weight_title : str, default "|correlation|"
        Heading above the edge-width block of the legend. When every edge
        in the graph shares one sign, any leading/trailing "|" absolute-
        value bars are stripped automatically (so the default becomes
        "correlation"), since magnitude and value coincide when there is
        only one sign.
    direction_title : str, default "Correlation direction"
        Heading above the edge-colour block of the legend. The whole block
        is omitted, not just the absent sign's swatch, when every edge in
        the graph shares one sign — a same-sign network carries no
        direction information worth a legend entry.
    direction_labels : tuple of str, default ("Positive", "Negative")
        Legend wording as ``(positive, negative)``. Unused when the
        direction block is omitted (see ``direction_title``).
    degree_examples : sequence of int, optional
        Degree values illustrated in the legend. None uses the minimum,
        midpoint and maximum degree present, so every swatch corresponds to
        a size that actually appears in the figure. Pass any array of ints
        for full control over which sizes are shown.
    weight_examples : sequence of float, optional
        Absolute weight values illustrated in the legend. None samples four
        values across the observed range, for the same reason. Pass any
        array of floats for full control over which magnitudes are shown.
    degree_rows_per_col : int, default 2
        Rows per column in the degree block. The column count follows as
        ``ceil(len(degree_examples) / degree_rows_per_col)``, so five
        examples at the default 2 rows give three columns.
    weight_rows_per_col : int, default 2
        Rows per column in the |weight| block, with the column count derived
        the same way.
    legend_height_ratio : float, default 0.20
        Height of the legend strip as a fraction of the network panel. Raise
        it if longer wording needs more room.
    title : str, optional
        Short title drawn in the top-left corner of the network panel, e.g.
        "Plasma module 3". It reserves only the space it occupies, and node
        labels are repelled from it, so it will not be overdrawn. None omits
        it entirely and reclaims the space.
    title_fontsize : float, optional
        Font size in points for ``title``. None uses ``label_fontsize *
        1.35`` (the previous fixed behaviour), so existing calls are
        unaffected; pass a value to size the panel title independently of
        node label size.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The completed figure, whether or not it was written to disk.
    axes : tuple of matplotlib.axes.Axes
        ``(ax_network, ax_legend)``. ``ax_legend`` is None when
        ``show_legend`` is False.
    pos : dict
        Node positions actually used, mapping node id to a length-2
        ``numpy.ndarray``. Feed this back via ``pos=`` to reproduce the
        exact arrangement.

    Raises
    ------
    ValueError
        If the graph has no nodes, which usually means
        ``correlation_threshold`` filtered out every edge.

    Notes
    -----
    Axis limits are frozen before labels are placed. The repulsion solver
    works in display coordinates, which is valid only while the data-to-
    display transform stays fixed; letting matplotlib autoscale afterwards
    silently invalidates every computed position.

    Labels carry a fully transparent bounding box. It is kept rather than
    removed because its padding is what the collision solver measures.

    The label solver is O(n^2) per pass, which is comfortable to a few
    hundred nodes and slow beyond that.

    Examples
    --------
    >>> fig, (ax, ax_leg), pos = plot_network(G, output_path="net.png")
    >>> fig2, _, _ = plot_network(G, pos=pos, title="Same layout")
    """
    if G.number_of_nodes() == 0:
        raise ValueError("Graph has no nodes (check correlation_threshold).")

    nodes: List[NodeId] = list(G.nodes())
    n_nodes = len(nodes)
    degrees: Dict[NodeId, int] = dict(G.degree())

    # ---- auto-scaled defaults ----
    area = figsize[0] * figsize[1]
    if label_fontsize is None:
        label_fontsize = float(np.clip(
            22.0 * np.sqrt(area / 24.0) / np.sqrt(max(n_nodes, 1)), 3.0, 11.0))
    if node_size_scale is None:
        mean_deg = float(np.mean(list(degrees.values()))) if n_nodes else 1.0
        node_size_scale = float(np.clip(
            420.0 * (area / 24.0) / (max(n_nodes, 1) * (node_size_base + mean_deg)),
            2.0, 260.0))

    kme_vals = np.array([G.nodes[n].get("kme", np.nan) for n in nodes], dtype=float)
    has_kme = np.isfinite(kme_vals).any()
    if has_kme:
        cmap_obj = plt.get_cmap(kme_cmap) if isinstance(kme_cmap, str) else kme_cmap
        kme_norm = plt.Normalize(vmin=kme_vmin, vmax=kme_vmax)
        fallback = group_colors[1]  # nodes with no kME value (e.g. NaN) fall back to this
        node_colors = [cmap_obj(kme_norm(v)) if np.isfinite(v) else fallback
                       for v in kme_vals]
    else:
        # no kME data anywhere: original two-colour group fill
        node_colors = [group_colors[0] if G.nodes[n].get("group") else group_colors[1]
                       for n in nodes]
    node_sizes = [node_size_scale * (node_size_base + degrees[n]) for n in nodes]
    is_core = [bool(G.nodes[n].get("group")) for n in nodes]

    has_edges = G.number_of_edges() > 0
    if has_edges:
        w = np.array([G[u][v]["weight"] for u, v in G.edges()], dtype=float)
        aw = np.abs(w)
        cmin, cmax = float(aw.min()), float(aw.max())
        span = cmax - cmin
        both_signs = bool((w > 0).any() and (w < 0).any())
        e_colors = [edge_colors[0] if x > 0 else edge_colors[1] for x in w]
        if span > 1e-12:
            e_widths = list(edge_width_min + (aw - cmin) / span
                            * (edge_width_max - edge_width_min))
        else:
            e_widths = [(edge_width_min + edge_width_max) / 2.0] * len(w)
    else:
        cmin = cmax = span = 0.0
        both_signs = False
        e_colors, e_widths, w = [], [], np.array([])

    # a same-sign network carries no direction information; drop the "|...|"
    # absolute-value framing on the weight title too, since magnitude and
    # signed value coincide when there is only one sign
    # weight_title's "|...|" bars should match whether the data actually has
    # two directions: strip any existing bars, then re-add exactly one pair
    # only when both signs are present. Fully generic to whatever text the
    # caller passed, not tied to any specific wording.
    _core_title = weight_title.strip("|")
    effective_weight_title = f"|{_core_title}|" if both_signs else _core_title

    # ---- figure skeleton ----
    fig = plt.figure(figsize=figsize, dpi=dpi)
    if show_legend:
        gs = fig.add_gridspec(2, 1, height_ratios=[1, legend_height_ratio],
                              hspace=0.03, left=0.005, right=0.995,
                              top=0.985, bottom=0.01)
        ax = fig.add_subplot(gs[0])
        ax_leg: Optional[Axes] = fig.add_subplot(gs[1])
        aspect_div = 1.0 + legend_height_ratio
    else:
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.985, bottom=0.01)
        ax_leg = None
        aspect_div = 1.0

    if pos is None:
        pos = layout_components(
            G, seed=seed, aspect=(figsize[0] / figsize[1]) / aspect_div,
            layout_k=layout_k, component_spread=component_spread)

    xs = np.array([pos[n][0] for n in nodes])
    ys = np.array([pos[n][1] for n in nodes])
    padx = max((xs.max() - xs.min()) * 0.10, 1e-3)
    pady = max((ys.max() - ys.min()) * 0.10, 1e-3)
    ax.set_xlim(xs.min() - padx, xs.max() + padx)
    ax.set_ylim(ys.min() - pady, ys.max() + pady)
    ax.set_autoscale_on(False)      # display-space label maths needs this fixed
    ax.set_axis_off()

    if has_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, width=e_widths,
                               edge_color=e_colors, alpha=edge_alpha)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, edgecolors=node_edge_color,
                           linewidths=node_edge_width, alpha=0.95)

    if any(is_core):
        core_nodes = [n for n in nodes if G.nodes[n].get("group")]
        core_xy = np.array([pos[n] for n in core_nodes])
        core_sizes = [node_size_scale * (node_size_base + degrees[n])
                     / core_marker_size_scale for n in core_nodes]
        ax.scatter(core_xy[:, 0], core_xy[:, 1], marker=core_marker,
                  s=core_sizes, facecolor=core_marker_color,
                  edgecolor=core_marker_edge_color, linewidths=0.4,
                  zorder=4)

    # Title first, so its box can act as an obstacle during label placement.
    title_artist = None
    if title:
        resolved_title_fs = (title_fontsize if title_fontsize is not None
                             else label_fontsize * 1.35)
        title_artist = ax.text(
            0.012, 0.985, title, transform=ax.transAxes,
            fontsize=resolved_title_fs, fontweight="bold",
            ha="left", va="top", zorder=6)

    if label_mode != "none":
        to_label = ([n for n in nodes if G.nodes[n].get("group")]
                    if label_mode == "group" else list(nodes))
        if to_label:
            _place_labels(fig, ax, G, pos, nodes, to_label, node_sizes, dpi,
                          label_fontsize, label_gap, repel_iterations,
                          max_label_chars, reserved_artists=[title_artist]
                          if title_artist is not None else None)

    if show_legend and ax_leg is not None:
        _draw_legend(ax_leg, G, degrees, node_size_scale, node_size_base,
                     group_colors, edge_colors, edge_width_min, edge_width_max,
                     cmin, cmax, span, w, label_fontsize,
                     group_title, group_labels, degree_title, effective_weight_title,
                     direction_title, direction_labels,
                     degree_examples, weight_examples,
                     degree_rows_per_col, weight_rows_per_col,
                     kme_vals=kme_vals, has_kme=has_kme,
                     kme_cmap=cmap_obj if has_kme else None,
                     kme_vmin=kme_vmin, kme_vmax=kme_vmax, kme_title=kme_title,
                     kme_ticks=kme_ticks,
                     core_marker=core_marker, core_marker_color=core_marker_color,
                     core_marker_edge_color=core_marker_edge_color)

    if output_path:
        fig.savefig(output_path, dpi=dpi, facecolor="white")
        print(f"saved -> {output_path}  ({figsize[0]}x{figsize[1]} in @ {dpi} "
              f"dpi = {int(figsize[0]*dpi)}x{int(figsize[1]*dpi)} px)")

    return fig, (ax, ax_leg), pos


def _place_labels(
    fig: Figure,
    ax: Axes,
    G: nx.Graph,
    pos: PosDict,
    nodes: List[NodeId],
    to_label: List[NodeId],
    node_sizes: List[float],
    dpi: int,
    fontsize: float,
    label_gap: float,
    iterations: int,
    max_chars: Optional[int],
    reserved_artists: Optional[List[Any]] = None,
) -> None:
    """
    Place labels so they overlap neither each other nor any node marker.

    Labels start just outside their node, radiating away from the network
    centroid. An iterative solver then separates overlapping pairs and
    pushes labels off node markers, working in display (pixel) coordinates
    where box sizes are exact. Any label still trapped after the solver gets
    a directed search over candidate positions on expanding rings. Leader
    lines are drawn last, from each node's edge to its label's edge.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure being drawn. Needed to obtain a renderer for text measurement.
    ax : matplotlib.axes.Axes
        Network axes. Its limits must already be frozen; the display-space
        arithmetic here is invalid if the transform changes afterwards.
    G : networkx.Graph
        Graph supplying the ``label`` node attribute.
    pos : dict
        Node positions in data coordinates.
    nodes : list
        All node ids, ordered to match ``node_sizes``. Every node acts as a
        collision obstacle even when it is not itself labelled.
    to_label : list
        Node ids that should receive a label; may be a subset of ``nodes``.
    node_sizes : list of float
        Marker areas in points squared, aligned with ``nodes``. Converted to
        pixel radii for clearance tests.
    dpi : int
        Figure resolution, used for the points-to-pixels conversion.
    fontsize : float
        Label size in points.
    label_gap : float
        Minimum clearance in pixels between a label box and any node marker.
    iterations : int
        Maximum solver passes; exits early once nothing moves.
    max_chars : int or None
        Truncate labels longer than this, appending an ellipsis. None leaves
        them at full length.
    reserved_artists : list of matplotlib.artist.Artist, optional
        Already-drawn artists, typically the panel title, whose bounding
        boxes labels must keep clear of. None means labels may use the whole
        panel.

    Returns
    -------
    None
        Labels and leader lines are added to ``ax`` in place.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    node_disp = np.array([ax.transData.transform(pos[n]) for n in nodes])
    node_rad = np.array([np.sqrt(s) / 2.0 * dpi / 72.0 for s in node_sizes])
    centroid = node_disp.mean(axis=0)
    index = {n: i for i, n in enumerate(nodes)}

    texts: Dict[NodeId, Any] = {}
    disp: Dict[NodeId, np.ndarray] = {}
    for n in to_label:
        p = np.array(ax.transData.transform(pos[n]), dtype=float)
        v = p - centroid
        nv = np.linalg.norm(v)
        v = v / nv if nv > 1e-9 else np.array([1.0, 0.0])
        start = p + v * (node_rad[index[n]] + 8.0)
        txt = str(G.nodes[n].get("label", n))
        if max_chars and len(txt) > max_chars:
            txt = txt[:max_chars - 1] + "\u2026"
        disp[n] = start
        texts[n] = ax.text(*ax.transData.inverted().transform(start), txt,
                           fontsize=fontsize, ha="center", va="center",
                           zorder=5,
                           # transparent, but its padding is what we measure
                           bbox=dict(boxstyle="round,pad=0.12",
                                     facecolor="none", alpha=0.0,
                                     edgecolor="none"))

    half_w: Dict[NodeId, float] = {}
    half_h: Dict[NodeId, float] = {}
    for n in to_label:
        bb = texts[n].get_window_extent(renderer=renderer)
        half_w[n] = bb.width / 2.0 + 0.8
        half_h[n] = bb.height / 2.0 + 0.8

    ab = ax.get_window_extent(renderer=renderer)
    keys = list(to_label)

    # Boxes that labels must avoid (the panel title, typically), in display
    # coords, each stored as (cx, cy, half_w, half_h) with a small margin.
    reserved: List[Tuple[float, float, float, float]] = []
    for art in (reserved_artists or []):
        rb = art.get_window_extent(renderer=renderer)
        reserved.append(((rb.x0 + rb.x1) / 2.0, (rb.y0 + rb.y1) / 2.0,
                         rb.width / 2.0 + 2.0, rb.height / 2.0 + 2.0))

    for _ in range(iterations):
        moved = False

        # label vs label
        for i in range(len(keys)):
            a = keys[i]
            for j in range(i + 1, len(keys)):
                b = keys[j]
                d = disp[a] - disp[b]
                ox = (half_w[a] + half_w[b]) - abs(d[0])
                oy = (half_h[a] + half_h[b]) - abs(d[1])
                if ox > 0 and oy > 0:
                    moved = True
                    if oy < ox:        # separate along the cheaper axis
                        s = 1.0 if d[1] >= 0 else -1.0
                        disp[a][1] += s * oy * 0.5
                        disp[b][1] -= s * oy * 0.5
                    else:
                        s = 1.0 if d[0] >= 0 else -1.0
                        disp[a][0] += s * ox * 0.5
                        disp[b][0] -= s * ox * 0.5

        # label vs nodes: resolve all collisions at once, damped.
        # Resolving only the worst one per pass makes the solver oscillate.
        for a in keys:
            dx = disp[a][0] - node_disp[:, 0]
            dy = disp[a][1] - node_disp[:, 1]
            ox = (half_w[a] + node_rad + label_gap) - np.abs(dx)
            oy = (half_h[a] + node_rad + label_gap) - np.abs(dy)
            hit = (ox > 0) & (oy > 0)
            if hit.any():
                moved = True
                push = np.zeros(2)
                for idx in np.where(hit)[0]:
                    if oy[idx] < ox[idx]:
                        push[1] += (1.0 if dy[idx] >= 0 else -1.0) * oy[idx]
                    else:
                        push[0] += (1.0 if dx[idx] >= 0 else -1.0) * ox[idx]
                disp[a] += push * 0.55
                # nudge outward, where the free space is
                out_v = disp[a] - centroid
                nv = np.linalg.norm(out_v)
                if nv > 1e-9:
                    disp[a] += out_v / nv * 0.9

        # push labels out of reserved boxes (e.g. the title)
        for a in keys:
            for rcx, rcy, rhw, rhh in reserved:
                dx = disp[a][0] - rcx
                dy = disp[a][1] - rcy
                ox = (half_w[a] + rhw) - abs(dx)
                oy = (half_h[a] + rhh) - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy < ox:
                        disp[a][1] += (1.0 if dy >= 0 else -1.0) * oy
                    else:
                        disp[a][0] += (1.0 if dx >= 0 else -1.0) * ox

        # keep every label inside the panel
        for n in keys:
            if disp[n][0] - half_w[n] < ab.x0:
                disp[n][0] = ab.x0 + half_w[n]; moved = True
            if disp[n][0] + half_w[n] > ab.x1:
                disp[n][0] = ab.x1 - half_w[n]; moved = True
            if disp[n][1] - half_h[n] < ab.y0:
                disp[n][1] = ab.y0 + half_h[n]; moved = True
            if disp[n][1] + half_h[n] > ab.y1:
                disp[n][1] = ab.y1 - half_h[n]; moved = True

        if not moved:
            break

    def collides(n: NodeId, c: np.ndarray) -> bool:
        """
        Report whether a label box centred at ``c`` hits anything.

        Parameters
        ----------
        n : hashable
            Node id whose label box dimensions are used.
        c : numpy.ndarray
            Candidate centre in display coordinates.

        Returns
        -------
        bool
            True if the box intersects any node marker, any already-placed
            label, a reserved box such as the title, or the panel frame.
        """
        dx = np.abs(c[0] - node_disp[:, 0])
        dy = np.abs(c[1] - node_disp[:, 1])
        if (((dx < half_w[n] + node_rad + label_gap) &
             (dy < half_h[n] + node_rad + label_gap)).any()):
            return True
        for rcx, rcy, rhw, rhh in reserved:
            if (abs(c[0] - rcx) < half_w[n] + rhw and
                    abs(c[1] - rcy) < half_h[n] + rhh):
                return True
        for m in keys:
            if m == n:
                continue
            d = c - disp[m]
            if (abs(d[0]) < half_w[n] + half_w[m] and
                    abs(d[1]) < half_h[n] + half_h[m]):
                return True
        return (c[0] - half_w[n] < ab.x0 or c[0] + half_w[n] > ab.x1 or
                c[1] - half_h[n] < ab.y0 or c[1] + half_h[n] > ab.y1)

    # labels trapped inside a dense core: search rings for a free slot
    reach = max(ab.width, ab.height) * 0.6
    for n in keys:
        if not collides(n, disp[n]):
            continue
        anchor = node_disp[index[n]]
        best = None
        for ring in np.arange(node_rad[index[n]] + 6.0, reach, 5.0):
            for ang in np.linspace(0, 2 * np.pi, 48, endpoint=False):
                c = anchor + np.array([np.cos(ang), np.sin(ang)]) * ring
                if not collides(n, c):
                    best = c
                    break
            if best is not None:
                break
        if best is not None:
            disp[n] = best

    inv = ax.transData.inverted()
    for n in keys:
        texts[n].set_position(tuple(inv.transform(disp[n])))

    # leader lines: node edge -> label box edge
    for n in keys:
        i = index[n]
        p, q = node_disp[i], disp[n]
        v = q - p
        L = np.linalg.norm(v)
        if L < 1e-9:
            continue
        u = v / L
        start = p + u * (node_rad[i] + 0.8)
        t = min(half_w[n] / abs(u[0]) if abs(u[0]) > 1e-9 else 1e9,
                half_h[n] / abs(u[1]) if abs(u[1]) > 1e-9 else 1e9)
        end = q - u * t
        if np.dot(end - start, u) <= 0:     # label sits on its node; no line
            continue
        x0, y0 = inv.transform(start)
        x1, y1 = inv.transform(end)
        ax.plot([x0, x1], [y0, y1], "-", color="#666666", lw=0.28,
                alpha=0.75, zorder=2)


def _draw_legend(
    ax_leg: Axes,
    G: nx.Graph,
    degrees: Dict[NodeId, int],
    node_size_scale: float,
    node_size_base: float,
    group_colors: Tuple[str, str],
    edge_colors: Tuple[str, str],
    ew_min: float,
    ew_max: float,
    cmin: float,
    cmax: float,
    span: float,
    weights: np.ndarray,
    fontsize: float,
    group_title: str,
    group_labels: Tuple[str, str],
    degree_title: str,
    weight_title: str,
    direction_title: str,
    direction_labels: Tuple[str, str],
    degree_examples: Optional[Sequence[int]],
    weight_examples: Optional[Sequence[float]],
    degree_rows_per_col: int = 2,
    weight_rows_per_col: int = 2,
    col_gap: float = 0.014,
    kme_vals: Optional[np.ndarray] = None,
    has_kme: bool = False,
    kme_cmap: Optional[Any] = None,
    kme_vmin: float = 0.0,
    kme_vmax: float = 1.0,
    kme_title: str = r"$\mathbf{k_{ME}}$",
    kme_ticks: Optional[Sequence[float]] = None,
    core_marker: str = "*",
    core_marker_color: str = "white",
    core_marker_edge_color: str = "black",
) -> None:
    """
    Draw the grouped legend strip.

    Four blocks run left to right: node colour, node size, edge width and
    edge colour. Blocks carrying no information for this graph are dropped,
    so a single-group graph shows no status block and an all-positive graph
    shows no negative swatch.

    Block x-positions are measured from the rendered text rather than
    hardcoded, so longer wording in another dataset cannot collide; if the
    blocks still will not fit, fonts are scaled down until they do.

    Parameters
    ----------
    ax_leg : matplotlib.axes.Axes
        Axes for the legend strip. Given unit limits and no frame.
    G : networkx.Graph
        Graph being described; read for group membership.
    degrees : dict
        Node id to degree, used to derive the size examples.
    node_size_scale : float
        Marker area multiplier from :func:`plot_network`, reused so legend
        circles sit on exactly the same scale as the plotted nodes.
    node_size_base : float
        Constant added to degree before scaling, matching the network panel.
    group_colors : tuple of str
        ``(group_true, group_false)`` fill colours.
    edge_colors : tuple of str
        ``(positive, negative)`` line colours.
    ew_min : float
        Line width in points for the smallest absolute weight.
    ew_max : float
        Line width in points for the largest absolute weight.
    cmin : float
        Smallest absolute edge weight in the graph.
    cmax : float
        Largest absolute edge weight in the graph.
    span : float
        ``cmax - cmin``. Zero when every weight is identical, in which case
        the width block is skipped.
    weights : numpy.ndarray
        Signed edge weights, used to decide which direction swatches apply.
    fontsize : float
        Base label size in points; subtitle and item sizes scale from it.
    group_title : str
        Heading for the node-colour block.
    group_labels : tuple of str
        Item wording as ``(group_true, group_false)``.
    degree_title : str
        Heading for the node-size block.
    weight_title : str
        Heading for the edge-width block.
    direction_title : str
        Heading for the edge-colour block.
    direction_labels : tuple of str
        Item wording as ``(positive, negative)``.
    degree_examples : sequence of int or None
        Degrees to illustrate. None uses minimum, midpoint and maximum.
    weight_examples : sequence of float or None
        Absolute weights to illustrate. None samples four across the range.
    degree_rows_per_col : int, default 2
        Rows per column in the degree block; columns are derived as
        ``ceil(n_items / degree_rows_per_col)``.
    weight_rows_per_col : int, default 2
        Rows per column in the |weight| block, derived the same way.
    col_gap : float, default 0.014
        Horizontal space between columns within a block, as a fraction of
        the legend strip width.
    kme_vals : numpy.ndarray, optional
        Node kME values aligned with ``G``'s node order. Used only to check
        for a finite range; the gradient bar itself always spans
        ``[kme_vmin, kme_vmax]``, not the observed data range, so the same
        0-1 axis is comparable across figures.
    has_kme : bool, default False
        Whether any node carries a finite kME value. When False, the status
        block falls back to the original two-colour group swatch instead of
        a star marker, and no gradient block is drawn.
    kme_cmap : matplotlib.colors.Colormap, optional
        Colormap for the gradient bar, matching whatever coloured the nodes
        in the network panel. Required when ``has_kme`` is True.
    kme_vmin : float, default 0.0
        Value at the bottom of the gradient bar.
    kme_vmax : float, default 1.0
        Value at the top of the gradient bar.
    kme_title : str, default r"$\\mathbf{k_{ME}}$" (bold, upright k with ME subscript)
        Heading above the gradient bar.
    kme_ticks : sequence of float, optional
        kME values to mark with a tick and label under the gradient bar.
        None uses the midpoint of ``kme_vmin``/``kme_vmax`` alongside the
        two ends.
    core_marker : str, default "*"
        Marker drawn in the status block's legend entry for core nodes,
        matching the network panel.
    core_marker_color : str, default "white"
        Fill colour for the legend's core-node marker sample.
    core_marker_edge_color : str, default "black"
        Outline colour for the legend's core-node marker sample.

    Returns
    -------
    None
        Content is drawn into ``ax_leg`` in place. Returns early without
        drawing if no block applies to this graph.
    """
    ax_leg.set_axis_off()
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    sub_fs = fontsize * 1.02
    item_fs = fontsize * 0.92
    y_title = 0.90
    rows3 = [0.62, 0.37, 0.12]      # used by the fixed 3-row degree fallback
    rows2 = [0.56, 0.22]            # used by the status/direction blocks

    def row_ys(nrows: int) -> List[float]:
        """
        Y positions for a block laid out with ``nrows`` rows.

        Parameters
        ----------
        nrows : int
            Number of rows to position.

        Returns
        -------
        list of float
            Row y-coordinates in the legend's 0-1 axis space, evenly spaced
            and matching the existing 2-row/3-row spacing used elsewhere in
            the legend so blocks line up visually.
        """
        if nrows <= 1:
            return [0.56]
        if nrows == 2:
            return rows2
        if nrows == 3:
            return rows3
        return list(np.linspace(0.66, 0.10, nrows))

    fig = ax_leg.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_w = ax_leg.get_window_extent(renderer=renderer).width

    def text_w(s: str, fs: float) -> float:
        """
        Measure rendered text width.

        Parameters
        ----------
        s : str
            Text to measure.
        fs : float
            Font size in points.

        Returns
        -------
        float
            Width as a fraction of the legend strip width.
        """
        t = ax_leg.text(0, -5, s, fontsize=fs)
        w = t.get_window_extent(renderer=renderer).width / max(ax_w, 1e-9)
        t.remove()
        return w

    # ---- assemble only the blocks that apply ----
    groups: List[Tuple[str, str, list, int]] = []

    has_true = any(G.nodes[n].get("group") for n in G.nodes())
    has_false = any(not G.nodes[n].get("group") for n in G.nodes())
    if has_kme:
        # kME already drives colour, so both status rows share one neutral
        # sample fill; star presence/absence is the only distinguishing cue,
        # matching what the network panel actually shows
        core_items = ([(True, group_labels[0])] if has_true else []) + \
                     ([(False, group_labels[1])] if has_false else [])
        if core_items:
            groups.append(("core_marker", group_title, core_items, 1))
    else:
        status_items = ([(group_colors[0], group_labels[0])] if has_true else []) + \
                       ([(group_colors[1], group_labels[1])] if has_false else [])
        if len(status_items) > 1:
            groups.append(("status", group_title, status_items, 1))

    if has_kme and kme_cmap is not None:
        resolved_kme_ticks = (list(kme_ticks) if kme_ticks is not None
                             else [kme_vmin, (kme_vmin + kme_vmax) / 2.0, kme_vmax])
        groups.append(("kme", kme_title, resolved_kme_ticks, 1))

    d = [degrees[n] for n in G.nodes()]
    if d and max(d) > min(d):
        if degree_examples is None:
            degree_examples = sorted({min(d), int(round((min(d) + max(d)) / 2)),
                                      max(d)})
        degree_examples = list(degree_examples)
        rpc = max(1, int(degree_rows_per_col))
        dnc = max(1, -(-len(degree_examples) // rpc))   # ceil(n / rows_per_col)
        groups.append(("degree", degree_title, degree_examples, dnc))

    if len(weights) and span > 1e-12:
        if weight_examples is None:
            weight_examples = [round(cmin + f * span, 2)
                               for f in (0.05, 0.35, 0.65, 0.95)]
        weight_examples = list(weight_examples)
        rpc = max(1, int(weight_rows_per_col))
        wnc = max(1, -(-len(weight_examples) // rpc))   # ceil(n / rows_per_col)
        groups.append(("weight", weight_title, weight_examples, wnc))

    if len(weights):
        dir_items = ([(edge_colors[0], direction_labels[0])]
                     if (weights > 0).any() else []) + \
                    ([(edge_colors[1], direction_labels[1])]
                     if (weights < 0).any() else [])
        # only meaningful with both signs present; a same-sign network has
        # nothing for a direction legend to distinguish
        if len(dir_items) > 1:
            groups.append(("direction", direction_title, dir_items, 1))

    if not groups:
        return

    # ---- measure, then distribute across the strip ----
    swatch_w, pad = 0.045, 0.012
    kme_bar_w = 0.075
    widths: List[float] = []
    for kind, ttl, items, ncols in groups:
        w_title = text_w(ttl, sub_fs)
        if kind == "status":
            w_items = max(text_w(lab, item_fs) for _, lab in items) + 0.032
        elif kind == "core_marker":
            w_items = max(text_w(lab, item_fs) for _, lab in items) + 0.032
        elif kind == "degree":
            col = max(text_w(str(v), item_fs) for v in items) + 0.050
            w_items = col * ncols + col_gap * (ncols - 1)
        elif kind == "weight":
            col = max(text_w(f"{v:.2f}", item_fs) for v in items) + swatch_w + pad
            w_items = col * ncols + col_gap * (ncols - 1)
        elif kind == "kme":
            end_label_w = max(text_w(f"{v:.2g}", item_fs) for v in items)
            # centred tick labels can overhang the bar by roughly half a
            # label's width at each end
            w_items = kme_bar_w + end_label_w
        else:
            w_items = max(text_w(lab, item_fs) for _, lab in items) + swatch_w + pad
        widths.append(max(w_title, w_items))

    total = sum(widths)
    gap = max((1.0 - total) / max(len(groups), 1), 0.01)
    if total + gap * len(groups) > 1.0:          # too wide: shrink to fit
        scale = 0.98 / (total + gap * len(groups))
        sub_fs *= scale
        item_fs *= scale
        widths = [w * scale for w in widths]
        total = sum(widths)
        gap = max((1.0 - total) / max(len(groups), 1), 0.005)

    x = gap * 0.4
    for (kind, ttl, items, ncols), gw in zip(groups, widths):
        ax_leg.text(x, y_title, ttl, fontsize=sub_fs, fontweight="bold",
                    ha="left", va="center")
        if kind == "status":
            for yy, (fc, lab) in zip(rows2, items):
                ax_leg.scatter(x + 0.012, yy, s=26, facecolor=fc,
                               edgecolor="black", linewidths=0.3, zorder=3)
                ax_leg.text(x + 0.032, yy, lab, fontsize=item_fs,
                            ha="left", va="center")
        elif kind == "core_marker":
            sample_fc = kme_cmap(0.55) if kme_cmap is not None else "#9CB3C9"
            for yy, (is_core, lab) in zip(rows2, items):
                ax_leg.scatter(x + 0.014, yy, s=30, facecolor=sample_fc,
                               edgecolor="black", linewidths=0.3, zorder=3)
                if is_core:
                    ax_leg.scatter(x + 0.014, yy, marker=core_marker, s=13,
                                   facecolor=core_marker_color,
                                   edgecolor=core_marker_edge_color,
                                   linewidths=0.3, zorder=4)
                ax_leg.text(x + 0.032, yy, lab, fontsize=item_fs,
                            ha="left", va="center")
        elif kind == "kme":
            yy = rows2[0]
            bar_x0 = x + 0.004
            bar_x1 = bar_x0 + kme_bar_w
            grad = np.linspace(0, 1, 256).reshape(1, -1)
            ax_leg.imshow(grad, extent=[bar_x0, bar_x1, yy - 0.045, yy + 0.045],
                         cmap=kme_cmap, aspect="auto", zorder=3)
            ax_leg.add_patch(mpatches.Rectangle(
                (bar_x0, yy - 0.045), bar_x1 - bar_x0, 0.09, fill=False,
                edgecolor="black", linewidth=0.4, zorder=4))
            span_kme = max(kme_vmax - kme_vmin, 1e-12)
            for tv in items:      # items is the resolved kme_ticks list
                frac = np.clip((tv - kme_vmin) / span_kme, 0, 1)
                tx = bar_x0 + frac * (bar_x1 - bar_x0)
                ax_leg.plot([tx, tx], [yy - 0.045, yy - 0.058],
                           color="black", lw=0.5, zorder=4)
                ax_leg.text(tx, yy - 0.066, f"{tv:.2g}", fontsize=item_fs * 0.92,
                           ha="center", va="top")
        elif kind == "degree":
            nrows = -(-len(items) // ncols)      # ceil(len / ncols)
            rows = row_ys(nrows)
            col_w = (gw - col_gap * (ncols - 1)) / ncols
            for idx, dv in enumerate(items):
                cx = x + (idx % ncols) * (col_w + col_gap)
                cy = rows[idx // ncols]
                ax_leg.scatter(cx + 0.020, cy,
                               s=node_size_scale * (node_size_base + dv),
                               facecolor="#CCCCCC", edgecolor="black",
                               linewidths=0.3, zorder=3)
                ax_leg.text(cx + 0.045, cy, f"{dv}", fontsize=item_fs,
                            ha="left", va="center")
        elif kind == "weight":
            nrows = -(-len(items) // ncols)      # ceil(len / ncols)
            rows = row_ys(nrows)
            col_w = (gw - col_gap * (ncols - 1)) / ncols
            for idx, rv in enumerate(items):
                cx = x + (idx % ncols) * (col_w + col_gap)
                cy = rows[idx // ncols]
                nrm = np.clip((rv - cmin) / span, 0, 1) if span > 1e-12 else 0.5
                ax_leg.plot([cx + 0.004, cx + swatch_w], [cy, cy],
                            color="#777777",
                            lw=ew_min + nrm * (ew_max - ew_min),
                            solid_capstyle="round", zorder=3)
                ax_leg.text(cx + swatch_w + 0.008, cy, f"{rv:.2f}",
                            fontsize=item_fs, ha="left", va="center")
        else:
            rows = rows2 if len(items) > 1 else [rows2[0]]
            for yy, (col, lab) in zip(rows, items):
                ax_leg.plot([x + 0.004, x + swatch_w], [yy, yy], color=col,
                            lw=1.6, solid_capstyle="round", zorder=3)
                ax_leg.text(x + swatch_w + 0.008, yy, lab, fontsize=item_fs,
                            ha="left", va="center")
        x += gw + gap


if __name__ == "__main__":
    G = load_network(
        "/mnt/user-data/uploads/plasma_module3_nodes_raw.tsv",
        "/mnt/user-data/uploads/plasma_module3_edges_raw.tsv",
        correlation_threshold=0.5,
    )
    print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    plot_network(G, output_path="/mnt/user-data/outputs/plasma_module3_network.png",
                 seed=42, title="Plasma module 3")
