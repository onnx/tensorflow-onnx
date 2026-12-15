# SPDX-License-Identifier: Apache-2.0


"""
tf2onnx.rewrite - rewrite tensorflow subgraph to onnx gemm op
"""

import numpy as np
from onnx import onnx_pb

from tf2onnx.graph_matcher import GraphMatcher, OpTypePattern

_GEMM_SUPPORTED_DTYPES = {onnx_pb.TensorProto.FLOAT, onnx_pb.TensorProto.DOUBLE}

# pylint: disable=missing-docstring

def rewrite_gemm(g, ops):
    if g.opset <= 6:
        return ops

    # pattern0: alpha*A*B + beta*C
    pattern0 = \
        OpTypePattern('Add|AddV2', name='add', inputs=[
            OpTypePattern('Mul', name='mul1', inputs=[
                OpTypePattern('Const', name='alpha'),
                OpTypePattern('MatMul', name='matmul')
            ]),
            OpTypePattern('Mul', name='mul2', inputs=[
                OpTypePattern('Const', name='beta'),
                OpTypePattern('*', name='C')
            ])
        ])

    # pattern1: alpha*A*B + C
    pattern1 = \
        OpTypePattern('Add|AddV2', name='add', inputs=[
            OpTypePattern('Mul', name='mul1', inputs=[
                OpTypePattern('MatMul', name='matmul'),
                OpTypePattern('Const', name='alpha')
            ]),
            OpTypePattern('*', name='C'),
        ])

    # pattern2: A*B + beta*C
    pattern2 = \
        OpTypePattern('Add|AddV2', name='add', inputs=[
            OpTypePattern('MatMul', name='matmul'),
            OpTypePattern('Mul', name='mul2', inputs=[
                OpTypePattern('Const', name='beta'),
                OpTypePattern('*', name='C')
            ])
        ])

    # pattern3: A*B + C
    pattern3 = \
        OpTypePattern('Add|AddV2', name='add', inputs=[
            OpTypePattern('MatMul', name='matmul'),
            OpTypePattern('*', name='C'),
        ])

    # pattern4: A*B + c
    pattern4 = \
        OpTypePattern('BiasAdd', name='add', inputs=[
            OpTypePattern('MatMul', name='matmul'),
            OpTypePattern('*', name='C'),
        ])

    pattern_list = [pattern0, pattern1, pattern2, pattern3, pattern4]

    for pattern in pattern_list:
        matcher = GraphMatcher(pattern, allow_reorder=True)
        match_results = list(matcher.match_ops(ops))
        if match_results:
            for match in match_results:
                matmul_node = match.get_op("matmul")

                # ONNX Gemm's type constraint T allows float16/float/double and
                # onnxruntime implements the float and double kernels, so fuse
                # both float32 and float64 (double) MatMul+Add patterns.
                if g.get_dtype(matmul_node.input[0]) not in _GEMM_SUPPORTED_DTYPES:
                    continue

                attr, is_valid = get_gemm_attr(match)
                if not is_valid:
                    continue

                add_node = match.get_op('add')
                a_edge_name = matmul_node.input[0]
                b_edge_name = matmul_node.input[1]
                c_edge_name = match.get_tensor("C")

                a_mul_b_shape = g.get_shape(matmul_node.output[0])
                c_shape = g.get_shape(c_edge_name)
                if c_shape is None: continue
                if a_mul_b_shape is None: continue
                if -1 in c_shape + a_mul_b_shape: continue
                if g.get_rank(a_edge_name) != 2 or g.get_rank(b_edge_name) != 2: continue
                # Gemm's C must broadcast to the (M, N) product without adding
                # dimensions to it.
                if len(c_shape) > len(a_mul_b_shape): continue
                if not _inner_dim_is_positive(g, a_edge_name, b_edge_name, attr): continue
                compatible = True
                for i in range(1, len(c_shape) + 1):
                    if c_shape[-i] not in [1, a_mul_b_shape[-i]]:
                        compatible = False
                if not compatible: continue

                gemm = g.make_node("Gemm", inputs=[a_edge_name, b_edge_name, c_edge_name],
                                   attr=attr,
                                   shapes=[g.get_shape(add_node.output[0])],
                                   dtypes=[g.get_dtype(add_node.output[0])], op_name_scope=matmul_node.name)

                ops.append(gemm)
                g.replace_all_inputs(add_node.output[0], gemm.output[0], ops=ops)
                to_delete = [add_node, matmul_node]
                g.safe_remove_nodes(to_delete)
    return ops


def get_gemm_attr(match):
    attr = {}
    for arg in ["alpha", "beta"]:
        arg_op = match.get_op(arg)
        if arg_op is not None:
            match_args = np.asarray(arg_op.get_tensor_value(as_list=False))
            # Gemm's alpha and beta are scalars, so a per-column scale such
            # as [[0.5, 0.25]] stays a Mul, and so does one with more than two
            # dimensions, such as [[[0.5]]], which adds a dimension to the result.
            if match_args.size != 1 or match_args.ndim > 2:
                return attr, False
            match_args = match_args.item()
            if not _is_exact_in_float32(match_args):
                return attr, False
            attr[arg] = match_args
    for arg in ["matmul"]:
        arg_op = match.get_op(arg)
        if arg_op is not None:
            match_args = arg_op.attr
            if isinstance(match_args, dict):
                keys = list(match_args.keys())
                if 'transpose_a' not in keys and 'transpose_b' not in keys:
                    return attr, False
                match_args_a = match_args['transpose_a'].i
                attr['transA'] = match_args_a
                match_args_b = match_args['transpose_b'].i
                attr['transB'] = match_args_b
    return attr, True


def _is_exact_in_float32(value):
    # Gemm's alpha and beta are float attributes, so a float64 coefficient
    # that float32 can't hold exactly (0.1, 1e40, 1e-50) would be rounded,
    # overflow or underflow. Keep it in a double Mul instead.
    with np.errstate(over="ignore"):
        return bool(np.isnan(value) or float(np.float32(value)) == value)


def _inner_dim_is_positive(g, a_edge_name, b_edge_name, attr):
    # onnxruntime's Gemm kernel requires K > 0, while MatMul + Add handles
    # K = 0, so fuse only when K is known to be positive.
    a_shape = g.get_shape(a_edge_name)
    b_shape = g.get_shape(b_edge_name)
    k_from_a = a_shape[0 if attr.get("transA") else 1] if a_shape else -1
    k_from_b = b_shape[1 if attr.get("transB") else 0] if b_shape else -1
    return max(k_from_a, k_from_b) > 0
