from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description="Export and verify the trained C9-D smoother")
parser.add_argument("--checkpoint", type=Path, default=Path("models/C9D_L4.pt"))
parser.add_argument("--output", type=Path, default=Path("runs/models/C9_D_float32.onnx"))
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path")

import numpy as np
import torch
import onnx
import onnxruntime as ort

from train_linear_C9_L4 import LinearC9

torch.set_num_threads(1)
torch.manual_seed(42)

# --------------------------------------------------
# 1. Load original float64 checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    args.checkpoint,
    map_location="cpu",
    weights_only=True
)

state = checkpoint["state"]

width = checkpoint["width"]
K = state["branch.2.weight"].shape[0]

model64 = LinearC9(K, width).double()
model64.load_state_dict(state)
model64.eval()

# --------------------------------------------------
# 2. Construct float32 deployment model
# --------------------------------------------------

model32 = LinearC9(K, width).float()
model32.load_state_dict(state)
model32.eval()

# --------------------------------------------------
# 3. Prepare test inputs
# --------------------------------------------------

r64 = torch.randn(1, 36, 36, dtype=torch.float64)
T64 = torch.randn(1024, K, dtype=torch.float64)
S64 = torch.randn(9, 36, 36, dtype=torch.float64)

r32 = r64.float()
T32 = T64.float()
S32 = S64.float()

# --------------------------------------------------
# 4. Export ONNX model
# --------------------------------------------------

output = args.output

output.parent.mkdir(parents=True, exist_ok=True)

torch.onnx.export(
    model32,
    (r32, T32, S32),
    str(output),
    input_names=[
        "residual",
        "trunk",
        "stencil"
    ],
    output_names=["correction"],
    opset_version=17,
    dynamo=False,
    dynamic_axes={
        "residual": {0: "batch"},
        "correction": {0: "batch"}
    }
)

onnx.checker.check_model(
    onnx.load(str(output))
)

# --------------------------------------------------
# 5. ONNX Runtime inference
# --------------------------------------------------

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(output),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

with torch.no_grad():
    y64 = model64(r64, T64, S64).numpy()
    y32 = model32(r32, T32, S32).numpy()

y_onnx = session.run(
    ["correction"],
    {
        "residual": r32.numpy(),
        "trunk": T32.numpy(),
        "stencil": S32.numpy()
    }
)[0]

# --------------------------------------------------
# 6. Numerical verification
# --------------------------------------------------

def relative_error(reference, prediction):
    reference = reference.astype(np.float64)
    prediction = prediction.astype(np.float64)

    return (
        np.linalg.norm(reference - prediction)
        / max(np.linalg.norm(reference), 1e-30)
    )

precision_error = relative_error(y64, y32)
export_error = relative_error(y32, y_onnx)
total_error = relative_error(y64, y_onnx)

print("\n========== ONNX VERIFICATION ==========")
print("Branch width:", width)
print("Fourier dimension:", K)
print("Output shape:", y_onnx.shape)
print("Output dtype:", y_onnx.dtype)

print("Float64 vs Float32:", precision_error)
print("Float32 vs ONNX:   ", export_error)
print("Float64 vs ONNX:   ", total_error)

print("Model size (MB):", output.stat().st_size / 1e6)
print("Model saved:", output)

assert np.isfinite(y_onnx).all()
assert export_error < 1e-5
assert total_error < 1e-5

print("ONNX VERIFICATION: PASS")
