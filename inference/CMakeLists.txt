add_library(crispy_inference)
target_sources(crispy_inference PUBLIC FILE_SET CXX_MODULES FILES inference.cpp)
target_compile_options(crispy_inference PRIVATE -Wall -Wextra)
target_link_libraries(crispy_inference PUBLIC crispy_gpt2 crispy_ops)
