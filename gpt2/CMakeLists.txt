add_library(crispy_gpt2)
target_sources(crispy_gpt2 PUBLIC FILE_SET CXX_MODULES FILES gpt2.cpp)
target_compile_options(crispy_gpt2 PRIVATE -Wall -Wextra -fopenmp-simd)
target_link_libraries(crispy_gpt2 PUBLIC crispy_loading crispy_ops)