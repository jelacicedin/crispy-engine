add_library(crispy_ops)
target_sources(crispy_ops PUBLIC FILE_SET CXX_MODULES FILES ops.cpp)
target_compile_options(crispy_ops PRIVATE -Wall -Wextra)
target_link_libraries(crispy_ops PUBLIC crispy_tensor)
