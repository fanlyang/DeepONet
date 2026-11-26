#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef ENABLE_PYBIND
#include <pybind11/embed.h>
namespace py = pybind11;
#endif
#ifdef ENABLE_ONNX
#include <onnxruntime_cxx_api.h>
#endif
int main(int argc, char **argv) {
  try {
#ifdef ENABLE_PYBIND
    {
      py::scoped_interpreter python{};
      py::module_ torch = py::module_::import("torch");
      py::object a = torch.attr("tensor")(std::vector<float>{1.f,2.f,3.f});
      auto v = a.attr("mul")(2.f).attr("tolist")().cast<std::vector<float>>();
      if(v != std::vector<float>{2.f,4.f,6.f}) throw std::runtime_error("PyTorch tensor output mismatch");
      std::cout << "PYTORCH_INFERENCE=PASS [2,4,6] version="
                << py::str(torch.attr("__version__")).cast<std::string>() << '\n';
    }
#endif
#ifdef ENABLE_ONNX
    if(argc < 2) throw std::runtime_error("Provide path to reference.onnx");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "surface_inference");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, argv[1], options);
    std::array<float,3> x{1.f,2.f,3.f};
    std::array<int64_t,2> shape{1,3};
    Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::Value input=Ort::Value::CreateTensor<float>(mem,x.data(),x.size(),shape.data(),shape.size());
    const char* names_in[]={"x"};
    const char* names_out[]={"y"};
    auto outputs=session.Run(Ort::RunOptions{nullptr},names_in,&input,1,names_out,1);
    if(outputs.size()!=1 || !outputs[0].IsTensor()) throw std::runtime_error("ONNX tensor output missing");
    auto count=outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    auto* y=outputs[0].GetTensorMutableData<float>();
    if(count!=3 || std::abs(y[0]-2.f)>1e-5 || std::abs(y[1]-4.f)>1e-5 || std::abs(y[2]-6.f)>1e-5)
      throw std::runtime_error("ONNX tensor output mismatch");
    std::cout << "ONNX_CPP_INFERENCE=PASS [2,4,6] version=" << Ort::GetApi().GetVersionString() << '\n';
#endif
    std::cout << "BACKEND_SMOKE=PASS\n";
    return 0;
  } catch(const std::exception& e) {std::cerr << "BACKEND_SMOKE=FAIL " << e.what() << '\n';return 1;}
}
