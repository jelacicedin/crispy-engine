add_executable(crispy_bench main.cpp)
target_link_libraries(crispy_bench PRIVATE crispy_inference)
target_compile_definitions(crispy_bench PRIVATE CRISPY_MODEL_DIR="${PROJECT_SOURCE_DIR}/models/gpt2")
target_compile_options(crispy_bench PRIVATE -Wall -Wextra)
