#pragma once
// Reusable CPU ONNX Runtime evaluator for a 1024-DoF patch.
// Integration into MPI multigrid and checkpoint equivalence validation remain separate.
#include <onnxruntime_cxx_api.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace learned_mg {
class OnnxPatchSmoother {
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"learned_surface_mg"};
  Ort::SessionOptions options_;
  Ort::Session session_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::string input_name_,output_name_;
  std::vector<int64_t> shape_;
  double input_scale_,output_scale_;
public:
  OnnxPatchSmoother(const std::string& model_path,
                    std::vector<int64_t> input_shape={1,1,32,32},
                    double input_scale=1.0,double output_scale=1.0)
      : session_(env_, model_path.c_str(), options_), shape_(std::move(input_shape)),
        input_scale_(input_scale), output_scale_(output_scale) {
    if(session_.GetInputCount()!=1 || session_.GetOutputCount()!=1)
      throw std::runtime_error("Expected a single-input, single-output ONNX smoother");
    if(!std::isfinite(input_scale_) || !std::isfinite(output_scale_) || input_scale_==0)
      throw std::runtime_error("Invalid input/output normalization scales");
    auto in_name=session_.GetInputNameAllocated(0,allocator_);
    auto out_name=session_.GetOutputNameAllocated(0,allocator_);
    input_name_=in_name.get();
    output_name_=out_name.get();
    const auto t=session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    if(t.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("Expected float32 ONNX input");
    size_t count=1;
    for(auto d:shape_) {
      if(d<=0) throw std::runtime_error("Shape must be fully specified");
      count*=static_cast<size_t>(d);
    }
    if(count!=1024) throw std::runtime_error("Expected 1024 DoFs per patch");
  }
  std::vector<float> infer(const std::vector<float>& residual) {
    if(residual.size()!=1024) throw std::runtime_error("Patch must contain exactly 1024 entries");
    std::vector<float> input(residual.size());
    for(size_t i=0;i<residual.size();++i)
      input[i]=static_cast<float>(residual[i]/input_scale_);
    Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::Value tensor=Ort::Value::CreateTensor<float>(mem,input.data(),input.size(),shape_.data(),shape_.size());
    const char* in[]={input_name_.c_str()};
    const char* out[]={output_name_.c_str()};
    auto values=session_.Run(Ort::RunOptions{nullptr},in,&tensor,1,out,1);
    if(values.size()!=1 || !values[0].IsTensor() ||
       values[0].GetTensorTypeAndShapeInfo().GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
       values[0].GetTensorTypeAndShapeInfo().GetElementCount()!=1024)
      throw std::runtime_error("Expected 1024 float32 correction values");
    const float* p=values[0].GetTensorData<float>();
    std::vector<float> correction(1024);
    for(size_t i=0;i<1024;++i) correction[i]=static_cast<float>(p[i]*output_scale_);
    return correction;
  }
};
}
