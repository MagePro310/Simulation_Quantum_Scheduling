"""GNN fidelity predictor of Fulginiti et al. (arXiv:2609.09980, Sec. IV-A/B).

Reimplemented from the paper and its code (github.com/1nnocenzo/pred-distr-tool,
src/model/{encoding,gnn}.py, Apache-2.0; encoding from mqt.predictor's predictor-gnn).

Encoding: the circuit (barriers removed, unrolled at optimization level 0 to the
OpenQASM 3 standard gates) becomes its DAG; nodes are operations, edges data
dependencies. A node has 40 features: one-hot over the 27 OpenQASM 3 gates plus
measure (28), sin/cos of up to three parameters (6), then arity, number of controls,
number of parameters, a flag for the (device-agnostic) critical path, fan-in, fan-out.

Model: SAGEConv stack, each layer bidirectional (forward and reversed edges, averaged),
GraphNorm, LeakyReLU, dropout; the first `num_conv_wo_resnet` layers plain, then
`num_resnet_layers` residual; mean|max|sum readout; MLP head with LeakyReLU; one output
per device. Defaults are the paper's Optuna optimum (Table I, the code's
best_params.json): hidden 142, 3 + 1 layers, dropout 0, bidirectional, MLP
(512, 256, 128), readout mean-max-sum, lr 1e-3; DropEdge p = 0.3 as in the code.

A checkpoint is one torch file: {"params", "device_names", "state_dict"}; the output
index of a device is its position in device_names (backend names, e.g. "fake_belem").
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import RemoveBarriers
from torch import nn
from torch.nn import functional
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GraphNorm, SAGEConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import dropout_edge

OPENQASM3_GATES = [
    "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "p", "rx", "ry", "rz", "u",
    "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "cu", "swap", "ccx", "cswap", "if_else",
]
NODE_TYPES = [*OPENQASM3_GATES, "measure"]
NUM_FEATURES = len(NODE_TYPES) + 6 + 6  # 40

DEFAULT_PARAMS: dict[str, Any] = {
    "hidden_dim": 142,
    "num_conv_wo_resnet": 3,
    "num_resnet_layers": 1,
    "dropout": 0.0,
    "dropedge": 0.3,
    "bidirectional": True,
    "mlp": [512, 256, 128],
    "lr": 1e-3,
    "readout": "meanmaxsum",
}


def circuit_graph(circuit: QuantumCircuit) -> Data:
    """The circuit's feature-annotated DAG as a PyG graph (x: n x 40, edge_index: 2 x E).

    Per node: one-hot operation type, sin/cos of up to 3 parameters, then the qubit count,
    control qubits, parameter count, a critical-path flag, in-degree and out-degree.
    """
    circuit = PassManager(RemoveBarriers()).run(circuit)
    circuit = transpile(circuit, optimization_level=0, basis_gates=OPENQASM3_GATES)
    dag = circuit_to_dag(circuit)
    nodes = list(dag.op_nodes())
    index = {node: i for i, node in enumerate(nodes)}

    features = np.zeros((len(nodes), NUM_FEATURES), dtype=np.float32)
    for i, node in enumerate(nodes):
        _fill_node_features(features[i], node, dag)
    for node in _critical_path_nodes(dag):
        features[index[node], len(NODE_TYPES) + 6 + 3] = 1.0

    edges = [[index[s], index[d]] for s, d, _ in dag.edges() if s in index and d in index]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    return Data(x=torch.from_numpy(features), edge_index=edge_index)


_NODE_POSITION = {name: i for i, name in enumerate(NODE_TYPES)}


def _fill_node_features(row: np.ndarray, node: DAGOpNode, dag: DAGCircuit) -> None:
    """Write one node's features into its row (the critical-path flag is set separately)."""
    name = node.op.name
    if name not in _NODE_POSITION:
        raise ValueError(f"circuit_graph: unsupported operation '{name}'.")
    row[_NODE_POSITION[name]] = 1.0
    params = []
    for value in list(getattr(node.op, "params", []))[:3]:
        try:
            params.append(float(value))
        except (TypeError, ValueError):
            params.append(0.0)
    params += [0.0] * (3 - len(params))
    base = len(NODE_TYPES)
    for k, angle in enumerate(params):
        row[base + 2 * k] = np.sin(angle)
        row[base + 2 * k + 1] = np.cos(angle)
    base += 6
    row[base] = len(node.qargs)
    row[base + 1] = getattr(node.op, "num_ctrl_qubits", 0)
    row[base + 2] = len(getattr(node.op, "params", []))
    row[base + 4] = sum(isinstance(p, DAGOpNode) for p in dag.predecessors(node))
    row[base + 5] = sum(isinstance(s, DAGOpNode) for s in dag.successors(node))


def _critical_path_nodes(dag: DAGCircuit) -> list[DAGOpNode]:
    """Operation nodes on a longest path of the DAG."""
    order = list(dag.topological_op_nodes())
    if not order:
        return []
    depth_in = dict.fromkeys(order, 0)
    for node in order:
        preds = [p for p in dag.predecessors(node) if isinstance(p, DAGOpNode)]
        if preds:
            depth_in[node] = max(depth_in[p] + 1 for p in preds)
    depth_out = dict.fromkeys(order, 0)
    for node in reversed(order):
        succs = [s for s in dag.successors(node) if isinstance(s, DAGOpNode)]
        if succs:
            depth_out[node] = max(depth_out[s] + 1 for s in succs)
    longest = max(depth_in[n] + depth_out[n] for n in order)
    return [node for node in order if depth_in[node] + depth_out[node] == longest]


class FidelityGNNModel(nn.Module):
    """SAGE encoder + mean|max|sum readout + MLP head, one output per device."""

    def __init__(self, num_devices: int, params: dict[str, Any] | None = None):
        super().__init__()
        p = {**DEFAULT_PARAMS, **(params or {})}
        if p["readout"] != "meanmaxsum":
            raise ValueError("Only the paper's mean-max-sum readout is implemented.")
        hidden = int(p["hidden_dim"])
        layers = int(p["num_conv_wo_resnet"]) + int(p["num_resnet_layers"])
        self.params = p
        self.plain_layers = int(p["num_conv_wo_resnet"])
        self.bidirectional = bool(p["bidirectional"])
        self.dropedge = float(p["dropedge"])
        self.convs = nn.ModuleList([SAGEConv(NUM_FEATURES if i == 0 else hidden, hidden) for i in range(layers)])
        self.norms = nn.ModuleList([GraphNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(float(p["dropout"]))
        dims = [3 * hidden, *[int(u) for u in p["mlp"]]]
        self.fcs = nn.ModuleList([nn.Linear(a, b) for a, b in pairwise(dims)])
        self.out = nn.Linear(dims[-1], num_devices)

    def forward(self, data: Data) -> torch.Tensor:
        """Predicted fidelity of each circuit in the batch on each device."""
        x, edge_index = data.x, data.edge_index
        batch = data.batch if getattr(data, "batch", None) is not None else torch.zeros(x.size(0), dtype=torch.long)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            edges, _ = dropout_edge(edge_index, p=self.dropedge, training=self.training)
            h = conv(x, edges)
            if self.bidirectional:
                h = (h + conv(x, edges.flip(0))) / 2
            h = self.drop(functional.leaky_relu(norm(h, batch=batch)))
            x = h if i < self.plain_layers else x + h
        x = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), global_add_pool(x, batch)], dim=-1)
        for fc in self.fcs:
            x = functional.leaky_relu(fc(x))
        return self.out(x)


def save_checkpoint(path: str | Path, model: FidelityGNNModel, device_names: list[str]) -> None:
    """Save the model's weights, hyperparameters and device order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": model.params, "device_names": list(device_names), "state_dict": model.state_dict()}, path)


class FidelityPredictor:
    """A trained checkpoint: predicted fidelity of a circuit on each of its devices."""

    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"FidelityGNN: no trained model at '{path}'. Train one with "
                "`python experiments/train/fidelity_gnn.py`, or run with algorithm_params.FidelityGNN.predictor = 'exact'."
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.device_names: list[str] = list(checkpoint["device_names"])
        self.model = FidelityGNNModel(len(self.device_names), checkpoint["params"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, circuits: list[QuantumCircuit]) -> list[dict[str, float]]:
        """Predicted fidelity of each circuit, as {device name: fidelity}."""
        if not circuits:
            return []
        torch.manual_seed(0)
        with torch.no_grad():
            out = self.model(Batch.from_data_list([circuit_graph(c) for c in circuits]))
        return [dict(zip(self.device_names, row.tolist(), strict=True)) for row in out]
