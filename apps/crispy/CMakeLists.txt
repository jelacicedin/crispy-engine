add_executable(crispy main.cpp)
target_link_libraries(crispy PRIVATE crispy_inference crispy_tokenization)
target_compile_definitions(crispy PRIVATE CRISPY_MODEL_DIR="${PROJECT_SOURCE_DIR}/models/gpt2")
target_compile_options(crispy PRIVATE -Wall -Wextra)
