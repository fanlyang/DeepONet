#!/usr/bin/env python3
"""Tiny reference ONNX model, NOT the user's trained smoother."""
import sys
import onnx
from onnx import TensorProto, helper

if len(sys.argv) != 2:
    raise SystemExit("usage: make_model.py FILE.onnx")
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
two = helper.make_tensor("two", TensorProto.FLOAT, [1], [2.0])
graph = helper.make_graph([helper.make_node("Mul", ["x", "two"], ["y"])],
                          "multiply_by_two", [x], [y], [two])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save(model, sys.argv[1])
print("REFERENCE_ONNX_MODEL=PASS", sys.argv[1])
