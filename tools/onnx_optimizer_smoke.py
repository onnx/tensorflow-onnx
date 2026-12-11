# SPDX-License-Identifier: Apache-2.0

"""Check an installed onnx package against tf2onnx's optimizers without TensorFlow.

Runs tf2onnx's default optimizers on two small ONNX models (Identity pair,
Transpose pair) at the latest opset of the installed onnx, validates the
results with onnx.checker, and checks the Identity and Transpose counts.
Used by onnx_1_23_compat_ci.yml and onnx_release_candidate_ci.yml.
"""

import sys

import onnx
from onnx import TensorProto, checker, defs, helper

# TensorFlow is not installed in this lane: importing tf2onnx and its
# optimizer/graph path must not need it (#2532).
from tf2onnx.graph import GraphUtil

assert "tensorflow" not in sys.modules

latest_opset = defs.onnx_opset_version()

def make_model(nodes, name, output_shape):
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", latest_opset)],
    )

identity_model = make_model(
    [
        helper.make_node("Identity", ["x"], ["mid"], name="identity_1"),
        helper.make_node("Identity", ["mid"], ["y"], name="identity_2"),
    ],
    "tf2onnx-identity-smoke",
    [2, 3, 4],
)
optimized_identity = GraphUtil.optimize_model_proto(
    identity_model,
    catch_errors=False,
)
checker.check_model(optimized_identity)
identity_counts = GraphUtil.get_node_count_from_onnx_graph(
    optimized_identity.graph
)
assert identity_counts["Identity"] == 1, identity_counts

transpose_model = make_model(
    [
        helper.make_node(
            "Transpose", ["x"], ["mid"], perm=[0, 2, 1], name="transpose_1"
        ),
        helper.make_node(
            "Transpose", ["mid"], ["y"], perm=[0, 2, 1], name="transpose_2"
        ),
    ],
    "tf2onnx-transpose-smoke",
    [2, 3, 4],
)
optimized_transpose = GraphUtil.optimize_model_proto(
    transpose_model,
    catch_errors=False,
)
checker.check_model(optimized_transpose)
transpose_counts = GraphUtil.get_node_count_from_onnx_graph(
    optimized_transpose.graph
)
assert transpose_counts["Transpose"] == 0, transpose_counts

print(
    f"ONNX {onnx.__version__} tf2onnx optimizer smoke passed:",
    f"opset={latest_opset}",
    f"identity_nodes={identity_counts['Identity']}",
    f"transpose_nodes={transpose_counts['Transpose']}",
)
