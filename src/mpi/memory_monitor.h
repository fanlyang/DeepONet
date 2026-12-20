#pragma once
#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
namespace native_c9 {
inline double rss(const std::string& key) {
 std::ifstream in("/proc/self/status"); std::string line;
 while(std::getline(in,line)) if(line.rfind(key+":",0)==0) {std::istringstream s(line.substr(key.size()+1)); double k; if(s>>k) return k/1024.;}
 return -1.;
}
inline void memory(const std::string& stage) {std::cout<<"Memory stage: "<<stage<<"\nCurrent RSS MiB: "<<rss("VmRSS")<<"\nPeak RSS MiB: "<<rss("VmHWM")<<std::endl;}
}
