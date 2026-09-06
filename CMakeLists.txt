cmake_minimum_required(VERSION 3.16)

project(MySolver)

# Use C++17 (deal.II 9.7 supports it)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find deal.II installation
find_package(deal.II 9.7 REQUIRED
    HINTS ${deal.II_DIR}
)

# Initialize deal.II configuration
deal_ii_initialize_cached_variables()

# Create executable
add_executable(solver src/main.cpp)

# Link deal.II libraries and set compiler options
deal_ii_setup_target(solver)