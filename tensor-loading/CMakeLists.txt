include(FetchContent)
FetchContent_Declare(json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz)
FetchContent_MakeAvailable(json)

# The loader set up as a library such that gpt2 and the tests can reachit
add_library(crispy_loading)
target_sources(crispy_loading PUBLIC FILE_SET CXX_MODULES FILES loader.cpp json.cpp)
target_link_libraries(crispy_loading PUBLIC
        nlohmann_json::nlohmann_json crispy_common crispy_tensor)
target_compile_options(crispy_loading PRIVATE -Wall -Wextra)


# The smoke test
add_executable(safetensors_smoke main.cpp)
target_link_libraries(safetensors_smoke PRIVATE crispy_loading)
target_compile_options(safetensors_smoke PRIVATE -Wall -Wextra
        $<$<CONFIG:Debug>:-fsanitize=address,undefined>)
target_link_options(safetensors_smoke PRIVATE
        $<$<CONFIG:Debug>:-fsanitize=address,undefined>)
target_compile_definitions(safetensors_smoke PRIVATE
        CRISPY_DEFAULT_MODEL="${PROJECT_SOURCE_DIR}/models/gpt2/model.safetensors")

target_link_libraries(safetensors_smoke PRIVATE crispy_loading crispy_gpt2)