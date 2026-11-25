ARG BASE_IMAGE=fanyoung/dealii-deeponet:latest
FROM ${BASE_IMAGE}
USER root
COPY docker/surface-mg /opt/surface-mg/repo
RUN bash /opt/surface-mg/repo/build-in-container.sh
ENV DEAL_II_DIR=/opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II
ENV LD_LIBRARY_PATH=/opt/dealii-9.7.1-surface-mg/lib:/opt/onnxruntime/lib:${LD_LIBRARY_PATH}
