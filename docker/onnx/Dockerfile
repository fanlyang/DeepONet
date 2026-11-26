# Reuse verified codim-1 MPI deal.II without recompiling it.
ARG BASE_IMAGE=fanyoung/dealii-deeponet:surface-mg
FROM ${BASE_IMAGE}
USER root
ARG ORT_VERSION=1.23.2
COPY docker/onnx/install-ort.sh /opt/surface-onnx/install-ort.sh
RUN bash /opt/surface-onnx/install-ort.sh "${ORT_VERSION}"
COPY backend_smoke /opt/surface-onnx/backend_smoke
COPY include /opt/surface-onnx/include
RUN python3 -m pip install --no-cache-dir 'onnx==1.19.1' && \
    python3 /opt/surface-onnx/backend_smoke/make_model.py /opt/surface-onnx/backend_smoke/reference.onnx && \
    cmake -S /opt/surface-onnx/backend_smoke -B /opt/surface-onnx/build \
      -DENABLE_PYBIND=ON -DENABLE_ONNX=ON -DONNXRUNTIME_ROOT=/opt/onnxruntime && \
    cmake --build /opt/surface-onnx/build --parallel 2 && \
    /opt/surface-onnx/build/backend_smoke /opt/surface-onnx/backend_smoke/reference.onnx
ENV ONNXRUNTIME_ROOT=/opt/onnxruntime
ENV DEAL_II_DIR=/opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II
ENV LD_LIBRARY_PATH=/opt/onnxruntime/lib:/opt/dealii-9.7.1-surface-mg/lib:${LD_LIBRARY_PATH}
